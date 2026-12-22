"""Scientific collaboration, contracts, memory, exploration, and workflow RPC handlers.

Kept separate from :mod:`tiki.bridge` to prevent monolithic growth while binding
cleanly onto :class:`tiki.bridge.AgentBridge` via :class:`ScientificBridgeMixin`.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import errors as err_mod
from . import focus as focus_mod


class ScientificBridgeMixin:
    """Mixin providing scientific collaboration, validation, memory, exploration, and workflow RPCs."""

    def _wait_for_feedback(self, request_id: str, timeout_s: float) -> tuple[Any, bool]:
        """Wait for ``request_id`` using a non-blocking ``QEventLoop`` (zero ``time.sleep``).

        NEVER interprets a timeout as approval.
        """
        from qtpy.QtCore import QEventLoop, QTimer

        from . import interaction as inter_mod

        req = self._feedback_store.get_request(request_id)
        if req.status in inter_mod.TERMINAL_STATUSES:
            return req, False

        ms = max(1, int(round(max(0.0, float(timeout_s)) * 1000.0)))
        loop = QEventLoop()
        state = {'timed_out': False}

        def _check_done() -> None:
            cur = self._feedback_store.get_request(request_id)
            if cur.status in inter_mod.TERMINAL_STATUSES and loop.isRunning():
                loop.quit()

        def _on_timeout() -> None:
            state['timed_out'] = True
            if loop.isRunning():
                loop.quit()

        self._feedback_store.add_listener(_check_done)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(_on_timeout)
        try:
            timer.start(ms)
            loop.exec_()
        finally:
            timer.stop()
            try:
                self._feedback_store._listeners.remove(_check_done)
            except ValueError:
                pass

        req = self._feedback_store.get_request(request_id)
        timed_out = state['timed_out'] and req.status not in inter_mod.TERMINAL_STATUSES
        return req, timed_out

    def _enforce_autonomy_gate(
        self,
        action_kind: str,
        description: str,
        *,
        approved_request_id: str | None = None,
    ) -> None:
        """Enforce scientific autonomy gating (separate from technical execution permissions)."""
        if not self._autonomy.requires_pre_approval(action_kind):
            return
        if approved_request_id:
            req = self._feedback_store.get_request(str(approved_request_id))
            if req.status == 'completed' and req.approved is True:
                return
            raise err_mod.TikiAgentError(
                err_mod.MANUAL_REVIEW_REQUIRED,
                f'Approval request {approved_request_id!r} is not approved (status={req.status!r}, approved={req.approved!r}).',
                expected='completed request with approved=True',
                actual={'status': req.status, 'approved': req.approved},
                corrective_actions=[
                    'Wait for the scientist to approve the request in TIKI, or request fresh approval via tiki_request_annotation().',
                ],
            )
        raise err_mod.TikiAgentError(
            err_mod.MANUAL_REVIEW_REQUIRED,
            f'Scientific autonomy mode {self._autonomy.mode!r} requires scientist approval before running {description}.',
            current_state={'autonomy_mode': self._autonomy.mode, 'permission_mode': self._permission_mode},
            expected='approved_request_id from a completed human approval, or collaborative/autonomous mode',
            actual=description,
            corrective_actions=[
                'Call tiki_request_annotation(request_type="clarify_assumption", prompt=...) to obtain scientist approval, then pass approved_request_id.',
                'Or ask the scientist to switch Plugins > Scientific Autonomy from Assistant to Collaborative or Autonomous.',
            ],
        )

    def _handle_request_annotation(
        self,
        request_type: str = 'points',
        prompt: str = '',
        window: str | int | None = None,
        layer: str | int | None = None,
        labels_layer: str | int | None = None,
        label_ids: list[int] | None = None,
        compare_layer: str | int | None = None,
        max_objects: int = 12,
        bbox: list[int] | None = None,
        axis_step: dict[str, int] | None = None,
        auto_arm: bool = True,
        categories: list[str] | None = None,
        choices: list[str] | None = None,
        analysis_step: str = '',
        wait: bool = False,
        timeout_s: float = 30.0,
        show_ui: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a structured human-in-the-loop request (annotations, object review, approvals)."""
        if str(request_type) == 'classify_objects' and (labels_layer is not None or label_ids is not None or layer is None):
            # Enrich with active-learning uncertain object selection automatically if a Labels layer is present
            from napari.layers import Labels

            from . import roi as roi_mod
            from .macros import MacroAPI

            try:
                viewer = MacroAPI(self.app).viewer(window)
                has_lbl = any(isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES for ly in viewer.layers)
                if has_lbl:
                    return self._handle_review_objects(
                        prompt=prompt,
                        labels_layer=labels_layer if labels_layer is not None else layer,
                        label_ids=label_ids,
                        compare_layer=compare_layer,
                        max_objects=max_objects,
                        auto_arm=auto_arm,
                        window=window,
                        categories=categories,
                        analysis_step=analysis_step,
                        wait=wait,
                        timeout_s=timeout_s,
                        show_ui=show_ui,
                    )
            except Exception:
                pass

        from . import hitl as hitl_mod
        from . import interaction as inter_mod
        from . import roi as roi_mod
        from .macros import MacroAPI

        if not str(prompt).strip():
            raise ValueError('prompt must be a non-empty string')

        viewer = None
        target_ly = None
        if self.app.windows.viewers:
            try:
                viewer = MacroAPI(self.app).viewer(window)
                if layer is not None:
                    for ly in viewer.layers:
                        if ly.name == layer:
                            target_ly = ly
                            break
                else:
                    target_ly = roi_mod.target_image(viewer)
            except Exception:
                viewer = self.app.windows.active
        ctx = inter_mod.capture_layer_context(viewer, target_ly)

        req_meta = dict(metadata or {})
        if bbox is not None:
            req_meta['focus_bbox'] = list(bbox)
        if axis_step is not None:
            req_meta['axis_step'] = dict(axis_step)

        req = inter_mod.FeedbackRequest(
            request_type=str(request_type),
            prompt=str(prompt).strip(),
            client=self.connected_client or 'Agent',
            analysis_step=str(analysis_step or ''),
            window_title=ctx['window_title'],
            layer_id=ctx['layer_id'],
            layer_name=ctx['layer_name'],
            layer_revision=ctx['layer_revision'],
            allowed_categories=list(categories) if categories else list(inter_mod.ANNOTATION_CATEGORIES),
            choices=list(choices) if choices else [],
            metadata=req_meta,
        )
        self._feedback_store.create_request(req)
        armed_info = None
        if show_ui and viewer is not None:
            if bbox is not None or axis_step is not None:
                try:
                    hitl_mod.highlight_objects(
                        self.app,
                        bbox=bbox,
                        axis_step=axis_step,
                        window=viewer.title,
                    )
                except Exception:
                    pass
            if auto_arm:
                try:
                    armed_info = hitl_mod.prepare_annotation_layer(self.app, req)
                except Exception:
                    armed_info = None
        if show_ui and hasattr(self.app, 'show_feedback_window'):
            self.app.show_feedback_window(request_id=req.request_id)

        timed_out = False
        if wait:
            req, timed_out = self._wait_for_feedback(req.request_id, timeout_s=timeout_s)

        out = req.to_dict()
        out['timed_out'] = timed_out
        if armed_info is not None:
            out['armed_tool'] = armed_info
        if timed_out:
            out['approved'] = False
            out['note'] = (
                'Wait timed out while request is still pending. Timeout is NEVER treated as approval; '
                f'poll later via tiki_get_feedback(request_id={req.request_id!r}).'
            )
        return out

    def _handle_review_objects(
        self,
        prompt: str,
        labels_layer: str | int | None = None,
        label_ids: list[int] | None = None,
        compare_layer: str | int | None = None,
        max_objects: int = 12,
        auto_arm: bool = True,
        window: str | int | None = None,
        categories: list[str] | None = None,
        analysis_step: str = '',
        wait: bool = False,
        timeout_s: float = 30.0,
        show_ui: bool = True,
    ) -> dict[str, Any]:
        from napari.layers import Labels

        from . import bridge as bridge_mod
        from . import hitl as hitl_mod
        from . import interaction as inter_mod
        from . import roi as roi_mod
        from .macros import MacroAPI

        viewer = MacroAPI(self.app).viewer(window)
        lbl_ly = None
        if labels_layer is None:
            lbl_ly = next(
                (ly for ly in reversed(list(viewer.layers)) if isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES),
                None,
            )
        elif isinstance(labels_layer, int):
            lbls = [ly for ly in viewer.layers if isinstance(ly, Labels) and ly.name not in roi_mod.PREVIEW_NAMES]
            lbl_ly = lbls[labels_layer]
        else:
            lbl_ly = next((ly for ly in viewer.layers if isinstance(ly, Labels) and ly.name == labels_layer), None)
        if lbl_ly is None:
            raise KeyError(f'No Labels layer found matching {labels_layer!r}')

        plane = bridge_mod._extract_layer_2d_plane(lbl_ly, viewer)
        selection_strategy = 'explicit'
        if label_ids:
            selected_ids = [int(x) for x in label_ids]
            obj_summaries = []
            for oid in selected_ids:
                ys, xs = np.nonzero(plane == oid)
                if ys.size == 0:
                    continue
                obj_summaries.append({
                    'label_id': oid,
                    'area_px': int(ys.size),
                    'centroid_yx': [float(ys.mean()), float(xs.mean())],
                    'bbox': [int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1],
                })
        else:
            # Active-learning prioritization of most informative / uncertain objects
            selection_strategy = 'active_learning_uncertain'
            ranked = hitl_mod.select_uncertain_objects(
                self.app,
                labels_layer=lbl_ly.name,
                compare_layer=compare_layer,
                window=viewer.title,
                max_objects=int(max_objects or 12),
            )
            obj_summaries = list(ranked.get('objects') or [])

        ctx = inter_mod.capture_layer_context(viewer, lbl_ly)
        req = inter_mod.FeedbackRequest(
            request_type='classify_objects',
            prompt=str(prompt).strip(),
            client=self.connected_client or 'Agent',
            analysis_step=str(analysis_step or ''),
            window_title=ctx['window_title'],
            layer_id=ctx['layer_id'],
            layer_name=ctx['layer_name'],
            layer_revision=ctx['layer_revision'],
            allowed_categories=list(categories) if categories else list(inter_mod.ANNOTATION_CATEGORIES),
            target_label_ids=[o['label_id'] for o in obj_summaries],
            metadata={'objects': obj_summaries, 'selection_strategy': selection_strategy},
        )
        self._feedback_store.create_request(req)
        armed_info = None
        if show_ui and auto_arm:
            try:
                armed_info = hitl_mod.prepare_annotation_layer(self.app, req)
            except Exception:
                armed_info = None
        if show_ui and hasattr(self.app, 'show_feedback_window'):
            self.app.show_feedback_window(request_id=req.request_id)
        timed_out = False
        if wait:
            req, timed_out = self._wait_for_feedback(req.request_id, timeout_s=timeout_s)
        out = req.to_dict()
        out['timed_out'] = timed_out
        out['selection_strategy'] = selection_strategy
        if armed_info is not None:
            out['armed_tool'] = armed_info
        if timed_out:
            out['approved'] = False
        return out

    def _handle_review_candidates(
        self,
        candidates: list[dict[str, Any]],
        prompt: str = 'Compare candidate results and select or rank the most biologically appropriate option.',
        window: str | int | None = None,
        source_layer: str | None = None,
        analysis_step: str = '',
        wait: bool = False,
        timeout_s: float = 30.0,
        show_ui: bool = True,
    ) -> dict[str, Any]:
        from . import bridge as bridge_mod
        from . import interaction as inter_mod
        from . import metadata as meta_mod
        from . import roi as roi_mod
        from .macros import MacroAPI

        if not candidates or len(candidates) < 2:
            raise ValueError('review_candidates requires at least 2 candidate specifications')
        viewer = MacroAPI(self.app).viewer(window)
        src_ly = None
        if source_layer:
            src_ly = next((ly for ly in viewer.layers if ly.name == source_layer), None)
        if src_ly is None:
            src_ly = roi_mod.target_image(viewer)
        if src_ly is None:
            raise RuntimeError('No source image layer available for candidate comparison')
        src_ident = meta_mod.ensure_identity(src_ly)

        raw_plane = bridge_mod._extract_layer_2d_plane(src_ly, viewer)
        cand_planes: list[np.ndarray] = []
        cand_records: list[dict[str, Any]] = []
        for idx, spec in enumerate(candidates, 1):
            lname = spec.get('layer') or spec.get('layer_name')
            cand_win = MacroAPI(self.app).viewer(spec.get('window', window))
            ly = next((x for x in cand_win.layers if x.name == lname), None)
            if ly is None:
                raise KeyError(f'Candidate #{idx} layer {lname!r} not found in {cand_win.title!r}')
            ident = meta_mod.ensure_identity(ly)
            plane = bridge_mod._extract_layer_2d_plane(ly, cand_win)
            cand_planes.append(plane)
            rec = inter_mod.CandidateRecord(
                candidate_index=idx,
                label=str(spec.get('label') or lname),
                window_title=cand_win.title,
                layer_name=ly.name,
                layer_id=ident['layer_id'],
                layer_revision=int(ident['revision']),
                source_layer_name=src_ly.name,
                source_layer_id=src_ident['layer_id'],
                source_revision=int(src_ident['revision']),
                parameters=dict(spec.get('parameters') or {}),
                provenance=dict(spec.get('provenance') or {}),
            )
            cand_records.append(rec.to_dict())

        summary = inter_mod.summarize_candidate_planes(cand_planes)
        for rec_d, st in zip(cand_records, summary.get('candidates') or []):
            rec_d['metrics'] = st

        req = inter_mod.FeedbackRequest(
            request_type='compare_candidates',
            prompt=str(prompt).strip(),
            client=self.connected_client or 'Agent',
            analysis_step=str(analysis_step or ''),
            window_title=viewer.title,
            layer_id=src_ident['layer_id'],
            layer_name=src_ly.name,
            layer_revision=int(src_ident['revision']),
            candidates=cand_records,
            metadata={'disagreement': summary.get('disagreement')},
        )
        self._feedback_store.create_request(req)

        if show_ui:
            from .review_ui import CandidateComparisonWindow

            win = CandidateComparisonWindow(
                self.app,
                self._feedback_store,
                req.request_id,
                raw_plane,
                cand_planes,
                cand_records,
            )
            self.app.keep_window(win)
            focus_mod.show_window(win, raise_window=True)

        timed_out = False
        if wait:
            req, timed_out = self._wait_for_feedback(req.request_id, timeout_s=timeout_s)
        out = req.to_dict()
        out['timed_out'] = timed_out
        out['disagreement'] = summary.get('disagreement')
        if timed_out:
            out['approved'] = False
        return out

    def _handle_get_feedback(
        self,
        request_id: str | None = None,
        status: str | None = None,
        category: str | None = None,
        layer_id: str | None = None,
        summarize_intensities: bool = False,
        export_path: str | None = None,
        export_format: str = 'geojson',
    ) -> dict[str, Any]:
        from . import hitl as hitl_mod
        from . import interaction as inter_mod

        if export_path:
            self._require_permission('api', f'export_annotations({export_path!r}, fmt={export_format!r})')
            exported = hitl_mod.export_annotations(
                self.app,
                export_path,
                fmt=export_format,
                request_id=str(request_id) if request_id is not None else None,
            )
        else:
            exported = None

        if request_id is not None:
            req = self._feedback_store.get_request(str(request_id))
            d = req.to_dict()
            d['staleness'] = inter_mod.check_staleness(
                self.app,
                layer_id=req.layer_id,
                layer_name=req.layer_name,
                recorded_revision=req.layer_revision,
                window_title=req.window_title,
            )
            d['annotations'] = self._feedback_store.list_annotations(app=self.app, request_id=req.request_id)
            if summarize_intensities and self.app.windows.viewers:
                try:
                    d['intensity_summary'] = hitl_mod.summarize_annotation_intensities(
                        self.app, request_id=req.request_id, window=req.window_title or None
                    )
                except Exception as exc:
                    d['intensity_summary_error'] = str(exc)
            if exported is not None:
                d['exported'] = exported
            return d

        summary = self._feedback_store.export_summary(app=self.app)
        if status is not None:
            summary['requests'] = [r for r in summary['requests'] if r.get('status') == status]
        if category is not None or layer_id is not None:
            summary['annotations'] = self._feedback_store.list_annotations(
                app=self.app, category=category, layer_id=layer_id
            )
        if summarize_intensities and self.app.windows.viewers:
            try:
                summary['intensity_summary'] = hitl_mod.summarize_annotation_intensities(self.app)
            except Exception as exc:
                summary['intensity_summary_error'] = str(exc)
        if exported is not None:
            summary['exported'] = exported
        return summary

    def _handle_validate_contract(
        self,
        contract: dict[str, Any] | str | None = None,
        action: str = 'validate',
        window: str | int | None = None,
        input_layer: str | int | None = None,
        output_layer: str | int | None = None,
    ) -> dict[str, Any]:
        from . import contracts as contracts_mod

        act = str(action or 'validate').lower()
        if act == 'templates':
            return {'templates': contracts_mod.BUILTIN_CONTRACTS}
        if contract is None:
            raise ValueError('contract specification (dict, YAML/JSON string, path, or template name) is required')
        report = contracts_mod.validate_session_contract(
            self.app,
            contract,
            window=window,
            input_layer=input_layer,
            output_layer=output_layer,
        )
        out = report.to_dict()
        out['markdown'] = report.to_markdown()
        return out

    def _handle_memory(
        self,
        action: str = 'summary',
        category: str | None = None,
        content: str | None = None,
        origin: str = 'agent_inferred',
        evidence: str = '',
        entry_id: str | None = None,
        layer_name: str | None = None,
        feedback_request_id: str | None = None,
        supersedes: str | None = None,
        data: dict[str, Any] | None = None,
        export_path: str | None = None,
    ) -> dict[str, Any]:
        from . import metadata as meta_mod

        act = str(action or 'summary').lower()
        if act == 'summary':
            return self._memory.compact_summary()
        if act == 'markdown':
            return {'markdown': self._memory.to_markdown()}
        if act == 'get':
            return {
                'session_id': self._memory.session_id,
                'entries': self._memory.list_entries(
                    category=category, origin=origin if origin != 'agent_inferred' else None
                ),
            }
        if act == 'export':
            return self._memory.export_json(path=export_path)
        if act == 'add':
            if not category or not content:
                raise ValueError('category and content are required for memory action="add"')
            layer_id = None
            layer_rev = None
            active = self.app.windows.active
            if active is not None and layer_name:
                for ly in active.layers:
                    if ly.name == layer_name:
                        ident = meta_mod.ensure_identity(ly)
                        layer_id = ident['layer_id']
                        layer_rev = int(ident['revision'])
                        break
            entry = self._memory.add(
                category=str(category),
                content=str(content),
                origin=str(origin),
                evidence=str(evidence or ''),
                author=self.connected_client or 'agent',
                layer_id=layer_id,
                layer_name=layer_name,
                layer_revision=layer_rev,
                data=data,
                feedback_request_id=feedback_request_id,
                supersedes=supersedes,
            )
            return {'added': True, 'entry': entry.to_dict()}
        if act == 'confirm':
            if not entry_id:
                raise ValueError('entry_id is required for memory action="confirm"')
            entry = self._memory.confirm_entry(
                str(entry_id),
                confirmed_by=self.connected_client or 'agent',
                feedback_request_id=feedback_request_id,
                new_category=category,
                note=str(evidence or ''),
            )
            return {'confirmed': True, 'entry': entry.to_dict()}
        raise ValueError(f'Unknown memory action {action!r}; expected summary, get, add, confirm, markdown, or export')

    def _handle_explore_parameters(
        self,
        operation: str = 'threshold_segmentation',
        strategy: str = 'grid',
        param_space: dict[str, Any] | None = None,
        explicit_candidates: list[dict[str, Any]] | None = None,
        window: str | int | None = None,
        image_layer: str | int | None = None,
        reference_layer: str | int | None = None,
        bbox: list[int] | None = None,
        val_bbox: list[int] | None = None,
        max_candidates: int = 12,
        max_runtime_s: float = 30.0,
        max_memory_mb: float | None = None,
        seed: int = 42,
        add_top_k_layers: int = 0,
        include_gallery: bool = True,
        approved_request_id: str | None = None,
    ) -> dict[str, Any]:
        from napari.layers import Labels

        from . import bridge as bridge_mod
        from . import explore as explore_mod
        from .macros import MacroAPI

        eff_cands = self._autonomy.check_candidates(int(max_candidates))
        eff_rt = self._autonomy.check_runtime(float(max_runtime_s))
        self._autonomy.check_gpu_budget()
        eff_mem = float(max_memory_mb) if max_memory_mb is not None else float(self._autonomy.budgets.max_ram_mb)

        api = MacroAPI(self.app)
        viewer = api.viewer(window)
        img_ly = api.layer(image_layer, window)
        plane = bridge_mod._extract_layer_2d_plane(img_ly, viewer)
        if plane.ndim == 3:
            plane = plane[..., :3].mean(axis=-1)

        ref_plane = None
        if reference_layer is not None:
            ref_ly = next(
                (ly for ly in viewer.layers if isinstance(ly, Labels) and ly.name == reference_layer),
                None,
            )
            if ref_ly is None:
                raise KeyError(f'Reference Labels layer {reference_layer!r} not found')
            ref_plane = bridge_mod._extract_layer_2d_plane(ref_ly, viewer)

        def _slice_box(arr2d: np.ndarray, box: list[int]) -> np.ndarray:
            h, w = arr2d.shape[:2]
            y0, x0, y1, x1 = (int(v) for v in box)
            y0, x0 = max(0, min(y0, h - 1)), max(0, min(x0, w - 1))
            y1, x1 = max(y0 + 1, min(y1, h)), max(x0 + 1, min(x1, w))
            return arr2d[y0:y1, x0:x1]

        opt_img = _slice_box(plane, bbox) if bbox else plane
        opt_ref = _slice_box(ref_plane, bbox) if (ref_plane is not None and bbox) else ref_plane
        v_img = _slice_box(plane, val_bbox) if val_bbox else None
        v_ref = _slice_box(ref_plane, val_bbox) if (ref_plane is not None and val_bbox) else None

        res = explore_mod.explore_parameters(
            opt_img,
            operation=operation,
            strategy=strategy,
            param_space=param_space,
            explicit_candidates=explicit_candidates,
            reference=opt_ref,
            val_image=v_img,
            val_reference=v_ref,
            max_candidates=eff_cands,
            max_runtime_s=eff_rt,
            max_memory_mb=eff_mem,
            seed=seed,
            keep_top_arrays=max(1, int(add_top_k_layers) or 4),
            build_gallery=include_gallery,
        )

        added_layers: list[str] = []
        if int(add_top_k_layers) > 0:
            self._require_permission('api', f'explore_parameters(add_top_k_layers={add_top_k_layers})')
            self._enforce_autonomy_gate(
                'consequential_action',
                f'explore_parameters(add_top_k_layers={add_top_k_layers})',
                approved_request_id=approved_request_id,
            )
            for cid, lbl_arr in res['top_arrays'][: int(add_top_k_layers)]:
                if bbox is not None:
                    full_lbl = np.zeros(plane.shape[:2], dtype=np.int32)
                    y0, x0, y1, x1 = (int(v) for v in bbox)
                    full_lbl[y0 : y0 + lbl_arr.shape[0], x0 : x0 + lbl_arr.shape[1]] = lbl_arr
                    arr_to_add = full_lbl
                else:
                    arr_to_add = lbl_arr
                ly = api.add_labels(arr_to_add, name=f'{img_ly.name} cand #{cid}', like=img_ly.name, window=viewer.title)
                added_layers.append(ly.name)

        gallery_b64 = None
        gallery_w = None
        gallery_h = None
        if include_gallery and res.get('gallery_rgb') is not None:
            png_bytes, gallery_w, gallery_h = bridge_mod._encode_png(
                res['gallery_rgb'], max_size=self._autonomy.budgets.max_snapshot_size
            )
            gallery_b64 = base64.b64encode(png_bytes).decode('ascii')

        return {
            'operation': res['operation'],
            'strategy': res['strategy'],
            'seed': res['seed'],
            'evaluated': res['evaluated'],
            'requested': res['requested'],
            'cancelled': res['cancelled'],
            'budget_stopped_reason': res['budget_stopped_reason'],
            'ground_truth_used': res['ground_truth_used'],
            'held_out_validation_used': res['held_out_validation_used'],
            'metric_kind': res['metric_kind'],
            'accuracy_disclaimer': res['accuracy_disclaimer'],
            'cache_stats': res['cache_stats'],
            'duration_ms': res['duration_ms'],
            'candidates': res['candidates'],
            'added_layers': added_layers,
            'gallery_base64': gallery_b64,
            'gallery_width': gallery_w,
            'gallery_height': gallery_h,
        }

    def _handle_workflow(
        self,
        action: str = 'manifest',
        code: str | None = None,
        path: str | None = None,
        branch_name: str | None = None,
        checkpoint_name: str | None = None,
        description: str = '',
        seeds: dict[str, int] | None = None,
        parameters: dict[str, Any] | None = None,
        apply: bool = False,
        run_replay: bool = False,
        preserve_windows: bool | None = None,
        input_dir: str | None = None,
        output_dir: str | None = None,
        pattern: str = '*',
        recursive: bool = False,
        auto_save: bool = False,
        approved_request_id: str | None = None,
        allow_manual_caveat: bool = False,
    ) -> dict[str, Any]:
        from . import errors as err_mod
        from . import reproducibility as repro_mod

        act = str(action or 'manifest').lower()
        if act == 'manifest':
            manifest = repro_mod.build_workflow_manifest(self.app, seeds=seeds, parameters=parameters)
            if path:
                self._require_permission('api', f'workflow.manifest(path={path!r})')
                p = Path(path).expanduser()
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
                manifest['saved_path'] = str(p)
            return manifest
        if act == 'distill':
            distilled = repro_mod.distill_clean_macro(self.app, preserve_windows=preserve_windows)
            if apply:
                self._require_permission('api', 'macro.distill(apply=True)')
                rec = self.app.show_macro_recorder()
                rec.set_code(distilled['code'])
                distilled['applied_to_recorder'] = True
            return distilled
        if act == 'draft_methods':
            return {'methods': repro_mod.generate_draft_methods(self.app, seeds=seeds)}
        if act == 'manual_interventions':
            return repro_mod.detect_manual_interventions(self.app)
        if act == 'export_python':
            if path:
                self._require_permission('api', f'workflow.export_python(path={path!r})')
            return repro_mod.export_executable_python(self.app, path=path, seeds=seeds)
        if act == 'export_bundle':
            if not path:
                raise ValueError('path (output folder) is required for action="export_bundle"')
            self._require_permission('exec' if run_replay else 'api', f'workflow.export_bundle(path={path!r})')
            return repro_mod.export_reproducibility_bundle(
                self.app,
                path,
                seeds=seeds,
                parameters=parameters,
                run_replay=bool(run_replay),
                checkpoint_name=checkpoint_name,
            )
        if act == 'replay':
            self._require_permission('exec', code or self._current_macro_text())
            return repro_mod.verify_workflow_replay(
                self.app, code=code, checkpoint_name=checkpoint_name, seeds=seeds
            )
        if act == 'batch_run':
            from . import batch as batch_mod

            if not input_dir:
                raise err_mod.TikiAgentValueError(
                    err_mod.INVALID_PARAMETER,
                    'input_dir is required for action="batch_run".',
                    expected='existing folder path',
                    actual=input_dir,
                )
            script = code if code is not None else self._current_macro_text()
            if not script.strip():
                raise ValueError('Macro is empty; nothing to batch-run.')
            unbound = repro_mod.find_unbound_names(script)
            if unbound:
                raise err_mod.TikiAgentError(
                    err_mod.INVALID_PARAMETER,
                    f'Cannot batch-run macro with unbound session variable(s): {unbound}.',
                    expected='self-contained Python macro with zero unbound variables',
                    actual=unbound,
                    corrective_actions=[
                        'Run tiki_macro(action="distill", apply=True) or inline all parameter literals before batch_run.',
                    ],
                )
            manual = repro_mod.detect_manual_interventions(self.app)
            if manual['has_manual_interventions'] and not allow_manual_caveat:
                raise err_mod.TikiAgentError(
                    err_mod.MANUAL_REVIEW_REQUIRED,
                    'Session contains non-replayable manual GUI edits; refusing to silently batch-run.',
                    current_state={'manual_interventions': manual},
                    corrective_actions=[
                        'Distill an automated macro or confirm with the scientist and pass allow_manual_caveat=True.',
                    ],
                )
            self._require_permission('exec', f'batch_run({input_dir})')
            self._enforce_autonomy_gate(
                'batch_run',
                f'batch_run(input_dir={input_dir!r}, pattern={pattern!r})',
                approved_request_id=approved_request_id,
            )
            ok_count, errs = batch_mod.batch_macro(
                self.app,
                input_dir,
                script,
                output_dir=output_dir,
                pattern=pattern,
                recursive=bool(recursive),
                auto_save=bool(auto_save),
                save_results_csv=True,
                close_after=True,
            )
            csv_out = (
                str(Path(output_dir).expanduser() / 'Results.csv')
                if output_dir and (Path(output_dir).expanduser() / 'Results.csv').is_file()
                else None
            )
            return {
                'ok': len(errs) == 0,
                'processed': int(ok_count),
                'errors': [{'path': str(p), 'error': str(e)} for p, e in errs],
                'output_dir': str(output_dir) if output_dir else None,
                'results_csv': csv_out,
                'results_rows': len(self.app.results.rows),
                'batch_safe': manual['batch_safe'],
            }
        if act == 'branches':
            return self._branches.list_branches()
        if act == 'create_branch':
            if not branch_name:
                raise ValueError('branch_name is required for action="create_branch"')
            cp_name = checkpoint_name or f'branch_{branch_name}'
            if self.app.windows.active is not None:
                self._handle_checkpoint(action='save', name=cp_name)
            br = self._branches.create_branch(
                branch_name,
                checkpoint_name=cp_name,
                description=description,
                macro_code=self._current_macro_text(),
                parameters=parameters,
            )
            return {'created': True, 'branch': br.to_dict()}
        if act == 'switch_branch':
            if not branch_name:
                raise ValueError('branch_name is required for action="switch_branch"')
            self._require_permission('api', f'workflow.switch_branch({branch_name!r})')
            br = self._branches.switch_branch(branch_name)
            if br.checkpoint_name and br.checkpoint_name in self._checkpoints:
                self._handle_checkpoint(action='restore', name=br.checkpoint_name)
            return {'switched': True, 'branch': br.to_dict()}
        raise ValueError(
            f'Unknown workflow action {action!r}; expected manifest, distill, draft_methods, '
            'manual_interventions, export_python, export_bundle, replay, batch_run, branches, create_branch, or switch_branch'
        )

    def _handle_autonomy(self, action: str = 'get', mode: str | None = None) -> dict[str, Any]:
        act = str(action or 'get').lower()
        if act == 'get':
            return {
                'permission_mode': self._permission_mode,
                **self._autonomy.to_dict(),
            }
        if act == 'set':
            if not mode:
                raise ValueError('mode is required for autonomy action="set"')
            self._require_permission('api', f'autonomy.set({mode!r})')
            if hasattr(self.app, 'set_agent_autonomy_mode'):
                self.app.set_agent_autonomy_mode(str(mode))
            else:
                self._autonomy.mode = str(mode)
            return {
                'permission_mode': self._permission_mode,
                **self._autonomy.to_dict(),
            }
        raise ValueError(f'Unknown autonomy action {action!r}; expected get or set')
