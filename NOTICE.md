# Notice / 衍生项目说明

本仓库完整保留以下上游项目的 Git 提交历史：

- 项目：`pjankiewicz/visual-search`
- 作者：Paweł Jankiewicz
- 地址：<https://github.com/pjankiewicz/visual-search>
- 许可证：MIT，原许可证保留在 [`LICENSE`](./LICENSE)

当前 SWE 识图搜索组件是面向课程项目的衍生实现。它沿用 Rust、ONNX 和 Tract
技术方向，并将原项目改造为配置驱动的 PostgreSQL 任务 Worker、pgvector 商品
向量索引、本地调试队列和 Stanford Online Products benchmark 工具。

MobileCLIP 模型权重不属于本仓库。课程项目使用的 Apple MobileCLIP-S1 checkpoint
受 Apple 模型许可证约束，仅用于研究和学术开发。
