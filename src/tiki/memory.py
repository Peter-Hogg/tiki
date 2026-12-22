"""Persistent scientific working memory with strict epistemic provenance.

Maintains structured, queryable scientific state separately from the raw
execution ledger so subsequent agents and scientists can recover objectives,
confirmed metadata, assumptions, rejected approaches, manual corrections, and
open uncertainties without reading the entire session history.

Invariant: an ``agent_inferred`` hypothesis or claim can NEVER silently become
a ``human_confirmed`` fact.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import errors as err_mod

MEMORY_CATEGORIES: tuple[str, ...] = (
    'objective',
    'confirmed_metadata',
    'biological_context',
    'hypothesis',
    'accepted_assumption',
    'rejected_approach',
    'accepted_parameters',
    'manual_correction',
    'uncertainty',
    'pending_review',
)

MEMORY_ORIGINS: tuple[str, ...] = (
    'human_confirmed',
    'metadata_extracted',
    'agent_inferred',
    'system_measured',
)


def _utc_now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


DEFAULT_RETENTION_SESSIONS = 50


def memory_dir() -> Path:
    cfg = Path(os.environ.get('TIKI_CONFIG_DIR') or (Path.home() / '.config' / 'tiki'))
    return cfg / 'memory'


def prune_old_memory(
    directory: Path | None = None,
    *,
    keep: int = DEFAULT_RETENTION_SESSIONS,
    exclude: Path | None = None,
) -> list[Path]:
    """Delete oldest persisted working-memory session JSON files beyond ``keep``."""
    d = directory or memory_dir()
    if not d.exists():
        return []
    files = sorted(
        (p for p in d.glob('memory_*.json') if exclude is None or p.resolve() != exclude.resolve()),
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        reverse=True,
    )
    removed: list[Path] = []
    for stale in files[max(0, int(keep)):]:
        try:
            stale.unlink(missing_ok=True)
            removed.append(stale)
        except OSError:
            pass
    return removed


@dataclass
class MemoryEntry:
    """Single provenance-tracked scientific working memory record."""

    category: str
    content: str
    origin: str = 'agent_inferred'
    evidence: str = ''
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    author: str = 'agent'
    layer_id: str | None = None
    layer_name: str | None = None
    layer_revision: int | None = None
    data: dict[str, Any] = field(default_factory=dict)
    confirmed_by: str | None = None
    confirmed_at: str | None = None
    feedback_request_id: str | None = None
    supersedes: str | None = None
    active: bool = True
    timestamp: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        if self.category not in MEMORY_CATEGORIES:
            raise err_mod.TikiAgentError(
                err_mod.INVALID_PARAMETER,
                f'Invalid working memory category {self.category!r}',
                expected=list(MEMORY_CATEGORIES),
                actual=self.category,
                corrective_actions=[f'Choose one of: {", ".join(MEMORY_CATEGORIES)}'],
            )
        if self.origin not in MEMORY_ORIGINS:
            raise err_mod.TikiAgentError(
                err_mod.INVALID_PARAMETER,
                f'Invalid working memory origin {self.origin!r}',
                expected=list(MEMORY_ORIGINS),
                actual=self.origin,
                corrective_actions=[f'Choose one of: {", ".join(MEMORY_ORIGINS)}'],
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MemoryEntry:
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in allowed})


class AnalysisMemory:
    """Persistent, provenance-enforced scientific working memory for a TIKI session."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        path: str | Path | None = None,
        ledger: Any = None,
        feedback_store: Any = None,
    ):
        self.session_id = session_id or uuid.uuid4().hex
        self._ledger = ledger
        self._feedback_store = feedback_store
        if path is not None:
            self.path = Path(path)
        else:
            self.path = memory_dir() / f'memory_{self.session_id[:16]}.json'
        self._entries: list[MemoryEntry] = []
        self._listeners: list[Any] = []
        if self.path.exists():
            self._load()

    def add_listener(self, cb) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def _notify(self) -> None:
        for cb in list(self._listeners):
            try:
                cb()
            except Exception:
                pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                'schema_version': 1,
                'session_id': self.session_id,
                'updated_at': _utc_now(),
                'entries': [e.to_dict() for e in self._entries],
            }
            tmp = self.path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
            os.replace(tmp, self.path)
            prune_old_memory(self.path.parent, exclude=self.path)
        except OSError:
            pass

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding='utf-8'))
            if isinstance(raw, dict):
                self._entries = [
                    MemoryEntry.from_dict(item)
                    for item in raw.get('entries', [])
                    if isinstance(item, dict)
                ]
        except Exception:
            pass

    def _verify_human_evidence(self, feedback_request_id: str | None) -> bool:
        if not feedback_request_id or self._feedback_store is None:
            return False
        try:
            req = self._feedback_store.get_request(feedback_request_id)
            return req.status == 'completed' and req.approved is True
        except Exception:
            return False

    def add(
        self,
        *,
        category: str,
        content: str,
        origin: str = 'agent_inferred',
        evidence: str = '',
        author: str = 'agent',
        layer_id: str | None = None,
        layer_name: str | None = None,
        layer_revision: int | None = None,
        data: dict[str, Any] | None = None,
        feedback_request_id: str | None = None,
        supersedes: str | None = None,
    ) -> MemoryEntry:
        """Add an entry to working memory while enforcing epistemic boundaries."""
        if not str(content).strip():
            raise err_mod.TikiAgentError(
                err_mod.INVALID_PARAMETER,
                'Working memory entry content must be non-empty.',
            )

        # Epistemic guard: agents cannot forge human_confirmed facts without human evidence
        is_human_actor = str(author).strip().lower() == 'human'
        if origin == 'human_confirmed' and not is_human_actor:
            if not self._verify_human_evidence(feedback_request_id):
                raise err_mod.TikiAgentError(
                    err_mod.MANUAL_REVIEW_REQUIRED,
                    'An agent cannot record an entry with origin="human_confirmed" without explicit human confirmation.',
                    expected='origin="agent_inferred" (or a verified completed human feedback_request_id)',
                    actual=f'author={author!r}, origin={origin!r}',
                    corrective_actions=[
                        'Record the claim as origin="agent_inferred" (e.g. category="hypothesis").',
                        'Or request human confirmation via tiki_request_annotation() and pass its completed feedback_request_id.',
                    ],
                )

        if supersedes:
            for existing in self._entries:
                if existing.entry_id == supersedes:
                    existing.active = False

        entry = MemoryEntry(
            category=category,
            content=str(content).strip(),
            origin=origin,
            evidence=str(evidence or '').strip(),
            author=str(author or 'agent'),
            layer_id=layer_id,
            layer_name=layer_name,
            layer_revision=layer_revision,
            data=dict(data or {}),
            confirmed_by='human' if origin == 'human_confirmed' else None,
            confirmed_at=_utc_now() if origin == 'human_confirmed' else None,
            feedback_request_id=feedback_request_id,
            supersedes=supersedes,
        )
        self._entries.append(entry)
        self._save()
        if self._ledger is not None:
            self._ledger.record(
                actor=entry.author,
                source='working_memory',
                action=f'memory:add:{entry.category}',
                ok=True,
                mutated=False,
                params={'entry_id': entry.entry_id, 'origin': entry.origin, 'content': entry.content[:160]},
            )
        self._notify()
        return entry

    def confirm_entry(
        self,
        entry_id: str,
        *,
        confirmed_by: str = 'human',
        feedback_request_id: str | None = None,
        new_category: str | None = None,
        note: str = '',
    ) -> MemoryEntry:
        """Explicitly promote an inferred entry to ``human_confirmed``."""
        is_human = str(confirmed_by).strip().lower() == 'human'
        if not is_human and not self._verify_human_evidence(feedback_request_id):
            raise err_mod.TikiAgentError(
                err_mod.MANUAL_REVIEW_REQUIRED,
                'Only a human scientist (or completed human feedback request) can confirm an agent-inferred entry.',
                corrective_actions=['Use tiki_request_annotation() to obtain human confirmation first.'],
            )
        target = next((e for e in self._entries if e.entry_id == entry_id), None)
        if target is None:
            raise err_mod.TikiAgentError(
                err_mod.INVALID_PARAMETER,
                f'No working memory entry found with id {entry_id!r}.',
            )
        target.origin = 'human_confirmed'
        target.confirmed_by = 'human'
        target.confirmed_at = _utc_now()
        if feedback_request_id:
            target.feedback_request_id = feedback_request_id
        if new_category is not None:
            if new_category not in MEMORY_CATEGORIES:
                raise err_mod.TikiAgentError(err_mod.INVALID_PARAMETER, f'Invalid category {new_category!r}')
            target.category = new_category
        if note:
            target.evidence = (target.evidence + f' | Confirmed: {note}').strip(' |')
        self._save()
        if self._ledger is not None:
            self._ledger.record(
                actor='human',
                source='working_memory',
                action='memory:confirm',
                ok=True,
                mutated=False,
                params={'entry_id': entry_id, 'category': target.category},
            )
        self._notify()
        return target

    def list_entries(
        self,
        *,
        category: str | None = None,
        origin: str | None = None,
        active_only: bool = True,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for e in self._entries:
            if active_only and not e.active:
                continue
            if category and e.category != category:
                continue
            if origin and e.origin != origin:
                continue
            out.append(e.to_dict())
        return out

    def compact_summary(self) -> dict[str, Any]:
        """Return a token-efficient structured digest for rapid agent state recovery."""
        grouped: dict[str, list[dict[str, Any]]] = {cat: [] for cat in MEMORY_CATEGORIES}
        for e in self._entries:
            if not e.active:
                continue
            grouped[e.category].append({
                'entry_id': e.entry_id,
                'origin': e.origin,
                'content': e.content,
                'evidence': e.evidence,
                'layer_name': e.layer_name,
                'layer_revision': e.layer_revision,
            })
        pending_reviews = []
        if self._feedback_store is not None:
            for req in self._feedback_store.list_requests():
                if req.status in ('pending', 'in_progress'):
                    pending_reviews.append({
                        'request_id': req.request_id,
                        'request_type': req.request_type,
                        'prompt': req.prompt,
                        'status': req.status,
                    })
        return {
            'session_id': self.session_id,
            'path': str(self.path),
            'active_entries': sum(1 for e in self._entries if e.active),
            'human_confirmed_count': sum(1 for e in self._entries if e.active and e.origin == 'human_confirmed'),
            'agent_inferred_count': sum(1 for e in self._entries if e.active and e.origin == 'agent_inferred'),
            'by_category': {k: v for k, v in grouped.items() if v},
            'pending_feedback_requests': pending_reviews,
        }

    def to_markdown(self) -> str:
        """Render a human-readable Markdown summary distinguishing confirmed facts from hypotheses."""
        lines = ['# TIKI Scientific Working Memory', '']
        any_entries = False
        for cat in MEMORY_CATEGORIES:
            items = [e for e in self._entries if e.active and e.category == cat]
            if not items:
                continue
            any_entries = True
            lines.append(f'## {cat.replace("_", " ").title()}')
            for e in items:
                ev = f' _(evidence: {e.evidence})_' if e.evidence else ''
                lines.append(f'- **[{e.origin}]** {e.content}{ev} (`{e.entry_id}`)')
            lines.append('')
        if not any_entries:
            lines.append('_No scientific working memory entries recorded yet._')
        return '\n'.join(lines).strip()

    def export_json(self, path: str | Path | None = None) -> dict[str, Any]:
        payload = {
            'schema_version': 1,
            'session_id': self.session_id,
            'exported_at': _utc_now(),
            'summary': self.compact_summary(),
            'entries': [e.to_dict() for e in self._entries],
        }
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        return payload
