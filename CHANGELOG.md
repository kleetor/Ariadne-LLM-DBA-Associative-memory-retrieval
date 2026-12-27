# Changelog

本文件格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

## [0.1.9] - 2026-12-27

### Changed

- 默认部署配置改为 API embedding：`.env.example` 默认 `EMBEDDING_LOCAL=false`，本地 embedding 改为注释可选并注明依赖/模型缓存前提。
- 凭据文件损坏或不可读时改为 fail-closed 拒绝启动，不再自动恢复公开默认账号。

### Fixed

- 检索与参数：跨跳 visited 仅在实际进入前沿后更新；空/非法目的按无目的通道处理；参数拒绝 NaN/Inf/OverflowError 并校验分组归属；损坏参数文件更新拒绝覆盖；学段时间锚点按同族展开；分位点空候选保护；rerank 重试配额只扣一次并补退避。
- 抽取与持久化：边连接失败保留节点步；非 dict 操作隔离；原文兜底失败回退缓冲并通知落盘；调度器退出循环排空；删边仅同步同类型反向边；evidence/source_ref 成对更新与回滚恢复；checkpoint 导出全量自包含向量快照、恢复写回 YAML、保存前刷新外部改动；向量对账与整表重置并发复检。
- MCP 与面板：向量对账 mtime 与切图/写路径统一互斥；目的推断移出运行期/图锁；请求体流式限长；面板 CRUD 与切图统一锁、节点字段类型校验；双向边导出大小写、去重与轮询/指标口径对齐；删双向边同步同类型反向边；过滤重建保留状态映射；链路运行序号隔离；日志导出流式化；`auth_user` 转义。
- 部署与集成：compose Dockerfile 路径修正；跨平台（POSIX/Windows）进程树清理与 SIGTERM 处理；面板代理与探活跟随配置 host；插件布尔配置真值解析；DSH env 引号与 `.env` 块转义；quickstart `start.ps1` 解析与含空格参数引用。

### Security

- 凭据损坏不再回落默认口令；面板登录接口请求体流式限长、登录限流原子占位、PBKDF2 移出事件循环；`auth_user` 输出转义。

## [0.1.8] - 2026-11-24

> 0.1.7 已在 PyPI yank，请使用 0.1.8。

### Added

- AstrBot 插件 `integrations/astrbot_plugin_ariadne/`：在 AstrBot 内托管 MCP / 3D 面板，提供状态视图、配置表单与 MCP 接入片段；独立发布仓库为 `kleetor/astrbot_plugin_ariadne`。
- DSH 插件 `integrations/dsh-plugin-ariadne/`：DeepSeek Harness 的安装、配置与状态 CLI。
- 面板 API 支持 `ARIADNE_MCP_TOKEN` Bearer 鉴权；AstrBot 视图通过 bridge 代理访问面板，不依赖端口映射或域名。
- 抽取器新增「重要性闸门」与 `no_memory` 判定：低价值日常琐事不写入记忆，也不再触发原文兜底落库。

### Changed

- 面板与网站图标统一为同一 SVG 风格，颜色改用 website 主题绿（浅色 `#0d9488`、暗色 `#2dd4bf`），并同步 website、AstrBot 插件与 viz 面板。
- AstrBot 插件说明与 README 改为以服务作用为主，补充官网链接、版本与升级方式。

### Fixed

- 一次性记忆携带「刚 / 刚才 / 今天」等相对时间词，可能在后续查询中被误召回的问题。
- 面板在 AstrBot sandbox iframe 内没有 Cookie / localStorage 时直接请求 API 返回 401 的问题。

## [0.1.6] - 2026-11-07

### Fixed

- README 架构图改用 jsDelivr 镜像（`cdn.jsdelivr.net`）：`raw.githubusercontent.com` 在部分网络下无法解析，GitHub 与 PyPI 项目页都会显示裂图。

## [0.1.5] - 2026-11-07

### Added

- `ARIADNE_BIND_HOST`：面板与 MCP 的宿主端口绑定地址，默认 `127.0.0.1`（仅回环）。
- 容器健康检查：compose 级 MCP / 面板探活与镜像级 `HEALTHCHECK`；`stop_grace_period: 20s`。
- `ALM_MAX_BODY_BYTES`：`/add`、`/search` 的请求体上限，默认 8 MB，超限返回 413。
- `Server/connect.py -L`：SSH 本地端口转发，便于访问只绑回环的面板 / MCP。
- 源层说话人：`source_store` 从对话标注 `[昵称]（QQ 号）原话` 解析并逐轮落盘 `speaker` / `speaker_id`（`extract_speaker_info`），供溯源巡检按人核对；正文照旧脱敏，`speaker_id` 作为结构字段保留。
- 中英双语架构图（`assets/diagrams/architecture{,.en}.{svg,png}`），替换 README 中原有的纯文本架构图。

### Changed

- README 的目标叙事从「知识库与记忆系统的对照」收窄为「拟人化的个人记忆」，明确面向单用户聊天与情感陪伴。
- MCP `dba_add_conversation` 的工具描述补充流水格式约定（每行 `[昵称]（QQ 号）原话`），禁止追加旁白或时间说明。
- npm 包 `ariadne-memory` 的包页说明改为项目简介 + GitHub 链接，不再只是「thin launcher」。
- 面板与 MCP 的宿主端口默认不再暴露公网（明文 HTTP + 密码 / Basic 鉴权），远程访问改走 SSH 隧道或前置 TLS 代理。
- MCP SSE 默认端口改为 `8766`（与面板 `8765` 错开），并在退出时保留 8 秒宽限以 flush 调度器缓冲。
- MCP / 面板容器日志启用轮转（20 MB × 5），避免长期驻留撑满磁盘。

### Fixed

- `deploy/docker-compose.yml` 端口映射两侧统一使用同一变量：自定义端口不再出现「容器 Up 但外部打不通」。
- MCP 工具调用失败返回 `isError: true`，正文只含 `error_id`，堆栈仅进服务端日志。
- 修改密码后此前签发的会话 Cookie 立即失效（`session_epoch`），旧 3 段格式 Cookie 自动作废。
- ALM 增加容器内请求体上限，不再依赖前置 nginx 的 `client_max_body_size`。
- 笔记节点（`channel=note`）不再参与边连接：连边 prompt 增加禁令，`GraphBuilder._create_edge` 补代码层护栏，`_find_duplicate` 跳过笔记，避免被合并进 person / thing。
- 节点不再写入 `speaker` / `speaker_id`：说话人是原文层属性（谁说了这句话），节点级没有唯一说话人。

## [0.1.4] - 2026-10-31

### Added

- MCP 知识层：`dba_add_note` 写入项目笔记、`dba_query_knowledge` 按关键词精筛；笔记作为普通节点（`metadata.channel="note"`）参与向量召回与倒排索引，不引入第二套存储。
- `kwindex.py`：无第三方依赖的关键词倒排索引（ASCII 词元 + 中文二元组，`title/tags/text` 权重 3/2/1）。
- `ARIADNE_MCP_RERANK=1`：知识层可独立开启 rerank，不读取也不回落 `ALM_RERANK`。
- 文档分层：`docs/ALM.md`、`docs/MCP.md`、`docs/architecture.md`、`docs/README.md` 与 `docs/theory/`。
- 快速开始示例：`examples/quickstart_alm.py`、`examples/quickstart_mcp.py`。
- 工程化配置：`.gitattributes`、`.editorconfig`、`.pre-commit-config.yaml`、coverage 配置。
- CI 打包冒烟测试：非 editable 安装后校验全部 console scripts。
- `CHANGELOG.md` 与 `CITATION.cff`。
- npm 薄壳 `ariadne-memory`（`packages/npm/`）与 `packaging/quickstart/` 一键脚本包。
- 本地生图脚本 `imagegen/generate.py`（仅素材生成，两个服务都不读取）。

### Changed

- 根目录瘦身：理论文档移入 `docs/theory/`，图片移入 `assets/`，Docker 文件移入 `deploy/`。
- README 中英双版拆分长章节，补充文档索引与示例入口。
- 安装命令统一使用 `constraints.txt` 约束传递依赖的安全下限。
- 发布流水线改为 tag 驱动：`v*` 同时发布 PyPI 与 npm（trusted publishing，无需长期 token）。

### Fixed

- `alm/space.py` 的 `mode.yaml` 与索引 stamp 改为原子写（临时文件 + `os.replace`），避免半截文件让空间归属判定被兜底覆盖、或触发整空间重新 embedding。

### Security

- 启用 Dependabot、漏洞告警与自动安全修复，并为 `main` 配置分支保护（CI 必过、1 次 review、线性历史）。
- `mcp` 最低版本提升至 `2.2.0`；直接依赖增加上界，避免无界升级。
- 新增 `constraints.txt`，将 `urllib3`、`pillow`、`aiohttp`、`setuptools` 等传递依赖锁定到已修复版本；由 Dependabot 组更新继续抬升安全下限。

### Removed

- 移除 `requirements.txt`（与 `pyproject.toml` 重复且已不一致）。

## [0.1.2] - 2026-10-20

### Added

- ALM 同步 HTTP 记忆服务：原文层（L1）+ 图谱层（L2）两层架构，支持按形态/空间路由、`auto` 模式与图谱回补。
- GitHub Actions CI：Ruff 检查 + pytest（Python 3.10 / 3.11 / 3.12）。
- 社区健康文件：`SECURITY.md`、`CODE_OF_CONDUCT.md`、Issue 模板与 PR 模板。

### Changed

- 版本改为从 `dba_pipeline.__version__` 动态读取，统一为 `0.1.2`。
- README 中英双版修复失效链接，并补充 `alm/`、`tests/`、`docs/` 结构说明。

### Removed

- 移除临时巡检脚本 `alm_inspect_tmp.sh`。

## [0.1.1] - 2026-08-25

### Changed

- 阶段性文档更新与缺陷修复。

## [0.1.0] - 2026-08-14

### Added

- 首个公开版本：LLM DBA 图谱构建、PAR 检索、StoryRank、3D 可视化面板与 MCP Server。

[Unreleased]: https://github.com/kleetor/Ariadne-LLM-DBA-Associative-memory-retrieval/compare/v0.1.4...HEAD
[0.1.4]: https://github.com/kleetor/Ariadne-LLM-DBA-Associative-memory-retrieval/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/kleetor/Ariadne-LLM-DBA-Associative-memory-retrieval/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/kleetor/Ariadne-LLM-DBA-Associative-memory-retrieval/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/kleetor/Ariadne-LLM-DBA-Associative-memory-retrieval/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/kleetor/Ariadne-LLM-DBA-Associative-memory-retrieval/releases/tag/v0.1.0
