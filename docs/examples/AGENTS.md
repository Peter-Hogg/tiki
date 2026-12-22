# AGENTS.md — Optional TIKI Scientific Microscopy Agent Integration

Drop this file into a microscopy analysis workspace (or merge its rules into your
project's `AGENTS.md`) when driving TIKI via the `tiki-mcp` server.

## Core Scientific Workflow

1. **Inspect first:** Call `tiki_state()` before modifying anything. Check axes
   (`T`, `Z`, `C`, `Y`, `X`, `?`), physical scale/units, channel names, dtype,
   saturation, and autonomy/budget settings.
2. **Load domain skills on demand:** Read `tiki://skills` and fetch only the
   relevant `tiki://skills/<slug>` resource (e.g. `nuclear-cellular-segmentation`,
   `fluorescence-microscopy`, `colocalization`, `calcium-imaging`) rather than
   guessing domain conventions.
3. **Do not ask unnecessary questions for routine commands:** Execute clear,
   unambiguous requests (e.g. "apply Gaussian sigma=1.5", "show Z slice 10")
   directly. Ask the scientist when biological objectives, unknown axes, missing
   calibration, channel identity, or consequential analysis assumptions are
   ambiguous.
4. **Preserve raw data and branch cleanly:** Never overwrite raw layers. Save a
   `raw` checkpoint with `tiki_checkpoint` before branching.
5. **Sample efficiently & inspect visually:** Use `tiki_snapshot(mode="sample")`
   on large or multidimensional datasets to inspect both unbiased random tiles
   and targeted challenging regions, then request full-res crops with `tile_id`.
6. **Collaborate visually:** Use `tiki_request_annotation` (including `request_type="classify_objects"`) and `tiki_review_candidates` when human biological judgment is needed. Never treat a timeout or deferral as approval.
7. **Validate scientific contracts & working memory:** Record objectives,
   assumptions, rejected methods, and accepted parameters via `tiki_memory`.
   Never promote an agent hypothesis to a user-confirmed fact without explicit
   confirmation. Validate invariants with `tiki_validate_contract`.
8. **Verify reproducibility:** Clean the macro (`tiki_macro(action="replace")`),
   verify fresh replay (`tiki_macro(action="replay")`), and export a
   workflow manifest or draft methods (`tiki_macro(action="manifest" | "draft_methods")`) when finishing an analysis.
