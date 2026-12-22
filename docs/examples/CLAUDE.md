# CLAUDE.md — Optional TIKI Scientific Microscopy Integration

Use these guidelines when operating a live TIKI session through the `tiki-mcp`
MCP server from Claude Code or Claude Desktop.

## Quick Protocol

- Start every microscopy task with `tiki_state()` and check `tiki_memory(action="summary")`
  to recover existing objectives, metadata, and prior decisions.
- Fetch domain-specific instructions on demand via MCP resources:
  - `tiki://protocol` — default 11-step scientific protocol
  - `tiki://skills` — list of 12 microscopy domain skills
  - `tiki://skills/<slug>` — read only the skill(s) relevant to the current modality
- Prefer `tiki_action` (least-privilege MacroAPI) over `tiki_exec` when standard
  operations suffice.
- When parameters or segmentation approaches are uncertain, run
  `tiki_explore_parameters` on representative regions and present top options
  to the scientist with `tiki_review_candidates`.
- Always check `tiki_validate_contract` before reporting quantitative results
  and run `tiki_macro(action="replay")` to confirm fresh reproducibility.
- Never silently materialize lazy Dask/Zarr/memmap datasets or equate proxy
  metrics (such as inter-algorithm agreement) with ground-truth biological accuracy.
