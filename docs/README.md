# 文档索引

本目录按用途组织 Ariadne 的文档。英文文档以 `.en.md` 结尾。

## 快速开始

- [README](../README.md)：项目定位、安装、快速开始与入口
- [ALM 同步 HTTP 服务](ALM.md)：Add / Search / Health 契约、两层架构与部署
- [MCP 服务详解](MCP.md)：11 个工具、传输模式、环境变量与 Agent 接入
- [架构与项目结构](architecture.md)：目录树与模块职责

## 理论与实验

- [1118 检索原理](theory/1118PAR检索理论文档.md)：PAR 怎么工作、现在能做到什么、边界在哪（开发者向）
- [0828 前置数据管理与后处理](theory/0828前置数据管理与后处理.md)：LLM DBA 图谱构建
- [0908 e2e 实验文档](theory/0908e2e实验文档.md)：端到端实验记录
- [评测复现说明](../eval/README.md)：数据、实验命令、归档产物与复现口径

## 论文

- [PAR 论文中文完整版](paper/PAR-paper-zh.md)：v0.5.8（2027-01-01，Zenodo 归档），理论、实验与边界
- [PAR 论文 v0.5.8 PDF](paper/PAR-paper_v0.5.8_20270101.pdf)：最新归档 PDF；历史 PDF 见 `docs/paper/`
- [LaTeX 源文件](paper/latex/main.tex)：论文排版源码
- DOI：[预印本 10.5281/zenodo.25869450](https://doi.org/10.5281/zenodo.25869450) · [代码/数据 10.5281/zenodo.25869500](https://doi.org/10.5281/zenodo.25869500)（concept DOI 10.5281/zenodo.24372784 / 10.5281/zenodo.24372786）

## 部署与运维

- [容器部署与公网暴露](../README.md#docker-部署)：compose、embedding 模式、回环绑定与 SSH 隧道
- [ALM 回补修复记录](ALM_BACKFILL_FIX_20261018.md)
- [ALM 空间注册表锁重构计划](ALM_REGISTRY_LOCK_PLAN_20261020.md)
- 数据卷清理方案：已移至私有目录 `alm/almplan/`（不入库；含生产主机与卷名等运行信息）

## 项目时间线

- [TIMELINE.md](TIMELINE.md)
- [TIMELINE.en.md](TIMELINE.en.md)

## 参与贡献

- [CONTRIBUTING](../CONTRIBUTING.md)
- [SECURITY](../SECURITY.md)
- [CODE_OF_CONDUCT](../CODE_OF_CONDUCT.md)
- [CHANGELOG](../CHANGELOG.md)
- [CITATION](../CITATION.cff)

## 示例

- [examples/quickstart_alm.py](../examples/quickstart_alm.py)
- [examples/quickstart_mcp.py](../examples/quickstart_mcp.py)
