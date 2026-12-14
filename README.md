<div align="center">
  <img src="./docs/images/icon-256.png" alt="禾易遗 Icon" height="88" />
  &nbsp;&nbsp;&nbsp;
  <img src="./docs/images/logo-banner.png" alt="中国农业大学 禾易遗 Logo" height="88" />
  <h1>禾易遗 · SE ImageSearch</h1>
  <p><strong>中国农业大学校园二手交易平台的本地识图服务（《软件工程》课程设计）</strong></p>
  <p>用 MobileCLIP-S1 在本地提取图片特征，通过 pgvector 查找相似商品。</p>
  <p>
    <a href="#核心亮点">功能概览</a> ·
    <a href="#实测效果与端到端演示">实测效果</a> ·
    <a href="#架构与任务队列设计">架构设计</a> ·
    <a href="#配置与部署">配置与部署</a> ·
    <a href="#常用命令">常用命令</a> ·
    <a href="#相关仓库">相关仓库</a>
  </p>
</div>

---

## 项目简介

**SE ImageSearch** 是「禾易遗」的 Rust 识图服务。业务后端（`SE_Backend`）把商品首图和用户上传的查询图交给 PostgreSQL 任务队列。Worker 用 `tract-onnx` 运行 Apple MobileCLIP-S1 图像编码器（ONNX），将每张图片转成经过 L2 归一化的 512 维向量。后端再用 `pgvector` 按余弦距离查找相似商品，并在相似度明显下降时截断结果。

课程服务器有 2 vCPU 和 2 GiB 内存。服务器只运行一个 Worker，加载一份模型，每次处理一张图。实测单图推理约需 **410–480 ms**，常驻内存约为 **180–210 MiB**。

---

## 核心亮点

| 特性 | 设计实现 |
| --- | --- |
| **本地推理** | Worker 使用 Rust 2024 和 `tract-onnx`，无需安装 C++ ONNX Runtime，也无需将图片发送给第三方视觉 API。 |
| **图像预处理** | MobileCLIP-S1 先将短边缩放到 256 像素，再从中心裁剪出 256×256 的图像，把像素值归一化到 `[0, 1]`。模型输出 512 维单位向量。另保留 `MobileNetV2`（224×224）配置用于对比。 |
| **任务优先级** | Worker 通过 `FOR UPDATE SKIP LOCKED` 从 PostgreSQL 的 `ImageSearchTask` 表领取任务，优先处理用户查询（`query`），再处理批量索引（`index_item`）。无需另设消息队列。 |
| **重试与首图检查** | `leaseUntil` 记录任务租约的到期时间。网络或数据库短暂出错时，Worker 逐步延长重试间隔。遇到永久性错误则标记为 `failed`。写入向量前会再次检查商品首图，首图已更换就跳过这次写入。 |
| **资源限制** | Worker 以单进程常驻，不监听公网端口。为给业务后端和数据库留出资源，systemd 设置了 `CPUQuota=100%`、`MemoryMax=500M` 和 `MemorySwapMax=0`。 |

---

## 实测效果与端到端演示

### 1. MobileCLIP-S1 512 维实拍相似度矩阵

两组测试都使用校园二手商品实拍图。查询图和候选图是分别拍摄的，候选图左下角标出了余弦相似度。

<div align="center">
  <img src="./docs/demo/similarity-books.jpg" alt="教材类识图相似度矩阵" width="94%" />
  <br />
  <strong>教材类实测（MobileCLIP-S1 · 512 维）</strong><br />
  <sub>两组教材查询中，排在第一位的都是同一本书从其他角度拍摄的照片。《数据结构教程》的相似度约为 0.92–0.95，部分超过 0.95，《计算机网络（第 8 版）》约为 0.91–0.93。封面相似的其他教材得分较低。</sub>
</div>

<br />

<div align="center">
  <img src="./docs/demo/similarity-goods.jpg" alt="日用与运动类识图相似度矩阵" width="94%" />
  <br />
  <strong>日用与运动类实测（MobileCLIP-S1 · 512 维）</strong><br />
  <sub>搜自行车、三轮车和餐椅时，排在前面的多是同类物品。搜水壶和台灯时，靠后的结果里也有外形相似的咖啡机或其他灯具。后端用断崖检测（Cliff Detection）在得分明显下降处截断结果。</sub>
</div>

### 2. Stanford Online Products 基准与服务器实测对比

<div align="center">
  <img src="./docs/demo/benchmark-summary.png" alt="MobileCLIP-S1 与 MobileNetV2 基准评测对比" width="90%" />
  <br />
  <strong>Ubuntu 课程服务器实测（Stanford Online Products 1000 类子集）</strong><br />
  <sub>MobileCLIP-S1 的 Recall@5 为 77.7%，Recall@1 为 64.1%，高于 MobileNetV2 的 67.5% 和 55.0%。代价是推理更慢，内存用量也更高。两者的 p50 分别为 415.26 ms 和 52.64 ms，峰值内存分别为 210 MiB 和 66 MiB，均低于 systemd 的 500 MiB 限额。MobileCLIP-S1 的 p95 为 452.28 ms。</sub>
</div>

### 3. 学生端以图搜图演示

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./docs/demo/image-search-book.gif" alt="学生端教材以图搜图实机演示" width="250" />
      <br />
      <strong>教材拍照找同款</strong><br />
      <sub>通过 ALTCHA 验证后，学生端把照片直传到 COS。Rust Worker 处理图片后，搜索结果中出现了在售的《计算机操作系统》。</sub>
    </td>
    <td align="center" width="50%">
      <img src="./docs/demo/image-search-kettle.gif" alt="学生端水壶以图搜图实机演示" width="250" />
      <br />
      <strong>宿舍水壶找相似电器</strong><br />
      <sub>同款电热水壶排在第一，后面还列出了其他相似电器。</sub>
    </td>
  </tr>
</table>

---

## 架构与任务队列设计

### 1. 商品索引和图片查询流程

```mermaid
sequenceDiagram
    autonumber
    participant Client as 学生端 (SE_Frontend)
    participant BE as 后端 (SE_Backend)
    participant COS as 腾讯云 COS
    participant DB as PostgreSQL (队列 + pgvector)
    participant Worker as SE_ImageSearch (Rust Worker)

    rect rgb(240, 248, 244)
        Note over BE,Worker: 异步建索引：仅索引商品首图
        BE->>DB: 商品发布/改封面 -> 插入 ImageSearchTask (index_item, pending)
        Worker->>DB: FOR UPDATE SKIP LOCKED 领取任务并加 leaseUntil 租约
        Worker->>COS: 下载商品首图 (校验 maxBytes)
        Worker->>Worker: 256x256 中心裁剪 + tract-onnx MobileCLIP-S1 推理 (512 维归一化)
        Worker->>DB: 校验仍为当前首图 -> Upsert ItemImageEmbedding -> 标记 done
    end

    rect rgb(238, 245, 255)
        Note over Client,Worker: 在线实时识图：query 任务严格高优先级
        Client->>COS: 直传待搜索图片并完成 /image/confirm 获取 image_id
        Client->>BE: POST /api/v1/user/items/image-search (image_id + ALTCHA proof_token)
        BE->>BE: 校验用户权限、图片归属并消费一次性 ALTCHA proof
        BE->>DB: 插入 ImageSearchTask (query, pending)
        Worker->>DB: 优先领取 query 任务 (抢占 index_item)
        Worker->>COS: 下载查询图片
        Worker->>Worker: 本地推理生成 512 维查询向量
        Worker->>DB: 写回 ImageSearchTask.embedding 并标记 done
        BE->>DB: 同步轮询拿到向量 -> pgvector 余弦检索 on_sale 商品 + 断崖检测过滤
        BE-->>Client: 返回最相似的校园在售商品 Top-K
    end
```

### 2. 任务状态机与容错约束

```mermaid
stateDiagram-v2
    [*] --> pending: 后端入队 (query / index_item)
    pending --> running: Worker 领取并设置 leaseUntil
    running --> done: 推理成功写回向量 / 过期首图任务自动跳过
    running --> running: 可重试瞬时错误 (按退避序列延后 leaseUntil)
    running --> failed: 达到 maxAttempts 或永久性错误 (如无效图片)
    done --> [*]
    failed --> [*]
```

Worker 处理任务时遵循以下规则。
- 只为商品首图建立索引。按目前的商品数量，`pgvector` 精确检索已够用，无需采用 HNSW 近似检索。
- 查询任务（`query`）与建索引任务（`index_item`）配置独立的退避时间序列（`queryRetryBackoffSeconds` / `retryBackoffSeconds`）。
- 如果某个任务失败，Worker 会记录错误，继续轮询其他任务。
- 模型权重、数据集、图片、生产配置和数据库凭据均不提交到 Git。

### 3. 代码模块结构

```text
src/
  main.rs              # CLI 子命令分发入口
  cli.rs               # 命令行参数解析
  config.rs            # YAML 配置结构与校验
  model.rs             # tract-onnx 模型加载、图像预处理与 512 维归一化推理
  worker.rs            # Worker 生命周期、本地队列与 benchmark 编排
  db_worker.rs         # PostgreSQL SKIP LOCKED 任务领取、租约、退避与状态回写
  local_queue.rs       # 本地 JSON 任务队列（无 DB 隔离调试）
  benchmark.rs         # Stanford Online Products 数据集召回评测
```

---

## 配置与部署

### 本地配置

```bash
cp config/config.example.yaml config/config.development.yaml
```

主要配置项：
- `database.url`：PostgreSQL 连接串
- `model.profile`：模型配置，生产默认 `mobileclip-s1`（可选 `mobilenetv2`）
- `model.imageEncoderPath` / `model.modelPath`：本地 ONNX 模型文件路径
- `model.expectedSha256`：模型 SHA-256 校验值，用于绑定与区分向量版本
- `image.maxBytes`：允许下载解码的最大图片体积
- `worker.inferenceConcurrency`：推理并发数，单核/课程服务器建议保持 `1`
- `worker.pollFallbackMilliseconds` / `leaseSeconds` / `maxAttempts` / `retryBackoffSeconds` / `queryRetryBackoffSeconds`：轮询与重试策略

> 请勿提交 `config/config.production.yaml` 或任何真实数据库密码。

### 生产部署参考（Ubuntu + systemd）

```text
/opt/SWE_project/image-search/current
/opt/SWE_project/image-search/models/mobileclip-s1-image-encoder.onnx
/opt/SWE_project/image-search/config/config.production.yaml
/etc/systemd/system/swe-image-search.service
```

运行检查：

```bash
systemctl status swe-image-search.service
/opt/SWE_project/image-search/current/target/release/swe-image-search \
  --config /opt/SWE_project/image-search/config/config.production.yaml health-db
```

---

## 常用命令

```bash
# 静态检查与格式化
cargo fmt --check
cargo check
cargo clippy -- -D warnings

# 检查模型文件与 PostgreSQL 连通性
cargo run --release -- --config config/config.development.yaml health-db

# 为单张本地图片生成 512 维向量摘要
cargo run --release -- --config config/config.development.yaml \
  embed-image --image /path/to/image.jpg

# 常驻运行 PostgreSQL Worker / 单次领取调试
cargo run --release -- --config config/config.production.yaml worker-db
cargo run --release -- --config config/config.development.yaml worker-db --once

# 本地 JSON 队列隔离调试（不依赖数据库）
cargo run --release -- enqueue-local --image /path/to/image.jpg
cargo run --release -- worker --once

# Stanford Online Products 召回基准评测
scripts/run-benchmark.sh
```

---

## 上游项目与许可证

本仓库基于 Paweł Jankiewicz 的 [`pjankiewicz/visual-search`](https://github.com/pjankiewicz/visual-search) 继续开发，并完整保留了上游 Git 提交历史。

- 上游作者：Paweł Jankiewicz
- 上游仓库：https://github.com/pjankiewicz/visual-search
- 上游许可证：MIT（详见 [`LICENSE`](./LICENSE) 与衍生项目说明 [`NOTICE.md`](./NOTICE.md)）

感谢 Paweł Jankiewicz 开源 Rust 视觉搜索代码。本项目按 MIT 许可证保留了原有版权声明。

### 模型与数据说明

- MobileCLIP-S1 模型权重不属于本仓库，不提交至 Git；仅用于课程、研究与学术开发演示，使用者需遵守 Apple MobileCLIP 模型许可证。
- Stanford Online Products 数据集仅用于本地评测，不属于本仓库；本组件不向外上传或发布任何用户图片数据。

---

## 相关仓库

| 仓库 | 定位 | 核心技术栈 |
| --- | --- | --- |
| **[SE_ImageSearch](https://github.com/HuLunTunTao/SE_ImageSearch)**（当前仓库） | 本地 Rust 识图搜索 Worker | Rust · `tract-onnx` · MobileCLIP-S1 · pgvector |
| **[SE_Backend](https://github.com/HuLunTunTao/SE_Backend)** | 后端核心 API、AI Agent 与向量检索 | Bun · Elysia · Prisma · PostgreSQL / pgvector · Vercel AI SDK |
| **[SE_Frontend](https://github.com/HuLunTunTao/SE_Frontend)** | 学生端小程序 / H5 | Uni-app 3 · Vue 3 · TypeScript · SCSS |
| **[SE_Admin](https://github.com/HuLunTunTao/SE_Admin)** | 独立 Web 管理后台与 AI 审计台 | React 19 · TypeScript · Vite 8 · Tailwind CSS 4 · TanStack Query |
| *[altcha-pow-client-for-uniapp-mp-weixin](https://github.com/HuLunTunTao/altcha-pow-client-for-uniapp-mp-weixin)* | 微信小程序原生 ALTCHA PoW 求解组件 | Uni-app · WebAssembly · PBKDF2 / SHA-256 |
| *[go_email_service](https://github.com/HuLunTunTao/go_email_service)* | 校园邮箱验证码邮件发送微服务 | Go · Gin · SMTP |
