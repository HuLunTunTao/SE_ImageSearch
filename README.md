# SWE Image Search

Rust image-search component for the SWE course project.

This repository intentionally preserves the upstream `pjankiewicz/visual-search`
commit history to credit the original Rust visual-search work. See
[`NOTICE.md`](./NOTICE.md).

## Current Scope

- Loads configuration from YAML, following the same naming style as `SE_Backend`.
- Runs an isolated image-similarity benchmark over Stanford Online Products.
- Supports:
  - `mobileclip-s1`
  - `mobilenetv2`
- Uses Rust + Tract to run ONNX models.
- Stores normalized `f32` vectors in memory only for benchmark evaluation.

The next phase will replace the benchmark-only path with PostgreSQL task tables,
COS image download, and pgvector persistence.

## Configuration

Copy the example and edit paths:

```bash
cp config/config.example.yaml config/config.development.yaml
```

Important fields intentionally mirror backend config names:

- `database.url`
- `image.maxBytes`
- `image.allowedMimes`
- `image.storage.provider`
- `image.storage.cos.*`
- `logger.level`

Model and benchmark fields:

- `model.profile`: `mobileclip-s1` or `mobilenetv2`
- `model.modelPath`: local ONNX path
- `benchmark.datasetRoot`: Stanford Online Products root containing `Ebay_test.txt`
- `benchmark.maxClasses`: number of product classes to evaluate

## Run

```bash
cargo run --release -- --config config/config.development.yaml
```

The MobileCLIP-S1 model weights are not committed. During PoC the image encoder
ONNX was exported from Apple's official checkpoint and used only for research
and academic development.
