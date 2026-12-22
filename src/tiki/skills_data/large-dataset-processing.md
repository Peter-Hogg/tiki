---
title: Large Dataset Processing
summary: Out-of-core and lazy Dask/Zarr/memmap best practices, bounded sampling, ROI prototyping, and memory-budget discipline.
tags: large-data, dask, zarr, memmap, lazy, memory, performance
---

# Large Dataset Processing

## 1. Respect lazy and out-of-core arrays
- Check shape, dtype, estimated size, and lazy status in `tiki_state()` before calling any operation.
- **Never** materialize an entire lazy Dask, Zarr, HDF5, or large memmap stack with `np.asarray(data)` or full-volume copies when inspecting or prototyping.
- Use `tiki_snapshot(mode="sample", ...)` with explicit `max_pixels` / `max_memory_mb` limits to inspect representative tiles and slices safely.

## 2. Prototype on crops before scaling
- Prototype segmentation and parameter sweeps (`tiki_explore_parameters`) on 2–4 representative spatial crops or selected slices (covering both easy and difficult regions) rather than the full multi-GB volume.
- Save partial layer checkpoints (`tiki_checkpoint(action="save", layers=[...])`) and respect the configured RAM/disk-spill and runtime budgets.

## 3. Scale out safely
- Before running a macro across an entire folder (`batch_macro`) or full 4D stack, request explicit scientist sign-off (`tiki_request_annotation(request_type="batch_approval", ...)`) showing the verified parameters, runtime estimate, and representative visual verification crops.
