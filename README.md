# SWE Image Search

Rust image-search component for the SWE course project.

This repository intentionally preserves the upstream `pjankiewicz/visual-search`
commit history to credit the original Rust visual-search work. See
[`NOTICE.md`](./NOTICE.md).

## Current Scope

- Loads configuration from YAML, following the same naming style as `SE_Backend`.
- Loads the ONNX image encoder at startup through a small worker-style CLI.
- Runs an isolated image-similarity benchmark over Stanford Online Products.
- Generates a normalized embedding summary for a single local image.
- Processes local JSON embedding tasks from a file-system queue.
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

## Commands

```bash
cargo run --release -- health
```

Loads YAML and the configured model, then prints basic readiness fields.

```bash
cargo run --release -- health-db
```

Loads YAML and the configured model, then checks `database.url`.

```bash
cargo run --release -- embed-image --image /path/to/image.jpg
```

Loads YAML and the configured model, embeds one local image, and prints:

- embedding dimension
- L2 norm after normalization
- the first 8 vector values
- embedding latency

```bash
cargo run --release -- enqueue-local --image /path/to/image.jpg
```

Creates a local JSON task under `worker.taskDir/pending/`.

```bash
cargo run --release -- worker
```

Runs a long-lived local worker. It loads the model once, then polls:

- `worker.taskDir/pending/*.json`
- successful results to `worker.taskDir/done/<taskId>.json`
- failures to `worker.taskDir/failed/<taskId>.json`

For one-shot local verification:

```bash
cargo run --release -- worker --once
```

Successful task results include `dimensions`, `norm`, `embeddingMs`, and the
full normalized `embedding` vector.

```bash
cargo run --release -- worker-db
```

Runs the PostgreSQL-backed worker used by the backend. It claims
`ImageSearchTask` rows with `FOR UPDATE SKIP LOCKED`, downloads the image URL,
generates a 512-dimensional normalized vector, and writes either
`ItemImageEmbedding` or query-task `embedding` results.

```bash
cargo run --release -- benchmark
```

Runs the Stanford Online Products benchmark. If no subcommand is provided,
`benchmark` is used for backward compatibility:

```bash
cargo run --release -- --config config/config.development.yaml
```

The MobileCLIP-S1 model weights are not committed. During PoC the image encoder
ONNX was exported from Apple's official checkpoint and used only for research
and academic development.
