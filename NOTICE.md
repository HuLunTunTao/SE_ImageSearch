# Notice

This repository preserves the Git history of the upstream project:

- Project: `pjankiewicz/visual-search`
- URL: <https://github.com/pjankiewicz/visual-search>
- License: MIT, retained in `LICENSE`

The current SWE image-search component is a derived implementation for the
course project. It keeps the Rust + ONNX/Tract direction, but replaces the
original in-memory HNSW web service with a configuration-driven benchmark and
future worker foundation for PostgreSQL + pgvector integration.

MobileCLIP model weights are not part of this repository. The Apple
MobileCLIP-S1 checkpoint used during PoC is governed by Apple's model license
and is restricted to research and academic development.
