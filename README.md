# SWE 识图搜索组件

本仓库是 SWE 校园二手交易课程项目的 Rust 识图搜索组件。它负责加载 ONNX
图像编码模型，从 PostgreSQL 任务队列领取任务，为商品首图或用户搜索图片生成
512 维归一化向量，并配合 pgvector 完成相似商品搜索。

当前实现已经部署到项目 Ubuntu 服务器，采用单 Worker、单模型实例、单推理槽，
适配 2 vCPU / 2 GiB 的课程演示环境。

## 上游项目与许可证

本仓库基于 Paweł Jankiewicz 的
[`pjankiewicz/visual-search`](https://github.com/pjankiewicz/visual-search)
继续开发，并完整保留了上游 Git 提交历史。

- 上游作者：Paweł Jankiewicz
- 上游仓库：<https://github.com/pjankiewicz/visual-search>
- 上游许可证：MIT
- 许可证文件：[`LICENSE`](./LICENSE)
- 衍生项目说明：[`NOTICE.md`](./NOTICE.md)

感谢原作者公开 Rust 视觉搜索实现。本项目保留原作者版权声明和 MIT
许可证；私有仓库属性不改变上游代码的许可证要求。

## 当前架构

```text
微信小程序
  -> SE_Backend：校验用户、图片归属和一次性 ALTCHA proof
  -> PostgreSQL ImageSearchTask
  -> SE_ImageSearch Rust Worker：下载 Image.url，生成 embedding
  -> ItemImageEmbedding / query task embedding
  -> SE_Backend 使用 pgvector cosine 距离返回 on_sale 商品
```

当前约束：

- 只为商品首图建立索引。
- 使用 MobileCLIP-S1 image encoder，输出 512 维归一化向量。
- 使用 pgvector 精确检索，当前数据量不启用 HNSW。
- Worker 使用 `FOR UPDATE SKIP LOCKED` 和任务租约领取任务。
- Worker 优先领取 `query` 任务，避免批量建索引阻塞同步识图搜索。
- 瞬时网络或数据库错误按退避时间重试，永久错误直接标记失败。
- 处理 `index_item` 前会检查任务图片是否仍为商品当前首图，旧任务直接跳过。
- 单进程、单模型、单执行槽，避免与后端争抢服务器资源。
- 模型文件、数据集、图片、生产配置和数据库密码均不进入 Git。

服务器实测：

- 15 个现有在售商品首图已完成回填。
- 单图推理约 410-480 ms。
- 常驻 Worker RSS 约 180 MiB。
- systemd 限制为 `CPUQuota=100%`、`MemoryMax=500M`、`MemorySwapMax=0`。

## 目录

```text
config/                 YAML 配置示例
docs/                   设计说明
scripts/                benchmark 辅助脚本
src/main.rs             CLI 命令分发入口
src/cli.rs              命令行参数解析
src/config.rs           YAML 配置结构与加载
src/model.rs            ONNX 模型加载、预处理与推理
src/worker.rs           Worker 公共能力、本地 Worker 与 benchmark 编排
src/db_worker.rs        PostgreSQL 任务领取、重试与状态更新
src/local_queue.rs      本地 JSON 任务队列
src/benchmark.rs        Stanford Online Products 评测逻辑
LICENSE                 上游 MIT 许可证
NOTICE.md               上游致谢与模型许可说明
```

## 配置

复制开发配置示例：

```bash
cp config/config.example.yaml config/config.development.yaml
```

主要字段：

- `database.url`：PostgreSQL 连接串。
- `model.profile`：当前生产使用 `mobileclip-s1`。
- `model.imageEncoderPath` 或 `model.modelPath`：本地 ONNX 模型路径。
- `model.expectedSha256`：模型文件 SHA-256，用于区分模型版本。
- `image.maxBytes`：允许下载处理的最大图片大小。
- `worker.taskDir`：本地队列目录。
- `worker.pollFallbackMilliseconds`：数据库或本地队列轮询间隔。
- `worker.inferenceConcurrency`：当前应保持为 `1`。
- `worker.leaseSeconds`：任务领取后的租约时长。
- `worker.maxAttempts`：包含首次执行在内的最大尝试次数。
- `worker.retryBackoffSeconds`：建索引任务失败后的退避秒数序列。
- `worker.queryRetryBackoffSeconds`：查询任务失败后的短退避秒数序列。

不要提交 `config/config.production.yaml` 或任何真实密码。

## 常用命令

运行本地静态检查：

```bash
cargo fmt --check
cargo check
cargo clippy -- -D warnings
```

检查模型与数据库连接：

```bash
cargo run --release -- --config config/config.development.yaml health-db
```

为单张本地图片生成向量摘要：

```bash
cargo run --release -- --config config/config.development.yaml \
  embed-image --image /path/to/image.jpg
```

运行 PostgreSQL Worker：

```bash
cargo run --release -- --config config/config.production.yaml worker-db
```

单次领取任务，便于调试：

```bash
cargo run --release -- --config config/config.development.yaml \
  worker-db --once
```

本地 JSON 队列仍保留用于隔离调试：

```bash
cargo run --release -- enqueue-local --image /path/to/image.jpg
cargo run --release -- worker --once
```

运行 Stanford Online Products 基准：

```bash
scripts/run-benchmark.sh
```

## 数据库任务

Worker 处理两种 `ImageSearchTask.taskType`：

- `index_item`：为商品首图生成向量，并 upsert 到 `ItemImageEmbedding`。
- `query`：为用户搜索图片生成向量，并写回 `ImageSearchTask.embedding`。

任务状态包括 `pending`、`running`、`done`、`failed`。查询任务比建索引任务优先；
可重试错误会保持 `running` 并通过未来的 `leaseUntil` 延迟重试，达到最大尝试
次数或遇到永久错误后才标记 `failed`。过期的商品首图任务会标记 `done` 并跳过，
不会覆盖当前首图向量。单个任务失败时 Worker 会继续运行，不会退出常驻进程。

## 生产部署现状

当前课程项目服务器使用以下路径：

```text
/opt/SWE_project/image-search/current
/opt/SWE_project/image-search/models/mobileclip-s1-image-encoder.onnx
/opt/SWE_project/image-search/config/config.production.yaml
/etc/systemd/system/swe-image-search.service
```

服务检查：

```bash
systemctl status swe-image-search.service
/opt/SWE_project/image-search/current/target/release/swe-image-search \
  --config /opt/SWE_project/image-search/config/config.production.yaml health-db
```

## 模型与数据集说明

- MobileCLIP-S1 模型权重不属于本仓库，也不会提交到 Git。
- 当前模型仅用于课程、研究和学术开发演示；使用者应自行遵守 Apple
  MobileCLIP 模型许可证。
- Stanford Online Products 数据集仅用于本地 benchmark，不属于本仓库。
- 本组件不上传或发布用户图片数据。

## 项目定位

这是课程项目组件，不是商业级通用视觉搜索平台。当前设计优先保证可解释、
可部署和资源可控；多图索引、HNSW、多 Worker、任务监控面板和模型版本自动迁移
可在数据规模增长后再实现。
