# Third-party licenses / 依赖许可证盘点

2026-11-25 从安装出来的包元数据（`importlib.metadata`）核对。本仓库自己的许可证是 **MIT**（用户决定 2026-11-25：用 MIT，依赖里有 AGPL 的包才改用 AGPL-3.0；核对结果没有 AGPL 或 GPL 的 Python 依赖）。

## 运行时（`uv sync`）

| 包 | 版本（uv.lock） | 许可证 | 用途 |
|---|---|---|---|
| numpy | 2.4.6 | BSD-3-Clause（含 0BSD、MIT、Zlib、CC0-1.0 的部分） | 计算 |
| pandas | 3.1.1 | BSD-3-Clause | 读表、分组 |
| python-dateutil | 4.0.0 | BSD-3-Clause / Apache-2.0 | pandas 依赖 |
| tzdata | 2026.6 | Apache-2.0 | pandas 依赖 |
| opencv-python-headless | 5.1.0.95 | Apache-2.0；wheel 里带的 FFmpeg 是 LGPL-2.1 | 解码视频、画框 |

## 可选

| 包 | 版本 | 许可证 | 用途 |
|---|---|---|---|
| anthropic（`--extra llm`） | 2.13.0 | **Apache-2.0** | LLM 第一轮（Batches API） |
| 　其依赖 pydantic、pydantic-core、anyio、h11、jiter、annotated-types、docstring-parser、typing-inspection、truststore | — | MIT | |
| 　httpx2、httpcore2、idna | — | BSD-3-Clause | |
| 　sniffio | — | MIT 或 Apache-2.0 | |
| 　typing-extensions | — | PSF-2.0 | |
| 　opentelemetry-api | — | Apache-2.0 | |
| imageio-ffmpeg（`--extra ffmpeg`） | 0.8.1 | 包本身 BSD-2-Clause；**它下载 / 带的 ffmpeg 二进制是 GPL 构建** | 没有系统 ffmpeg 时用 |

## 外部程序（不随仓库分发）

| 程序 | 许可证 | 用途 |
|---|---|---|
| ffmpeg / ffprobe | LGPL-2.1+；启用 libx264 的构建是 **GPL-2.0+** | 编码片段（libx264）、拼图、数帧 |
| Google Chrome | 专有（免费） | 只在开发时跑检查页的浏览器测试 |

## 开发

| 包 | 许可证 |
|---|---|
| pytest、pluggy、iniconfig | MIT |
| Pygments | BSD-2-Clause |
| packaging | Apache-2.0 或 BSD-2-Clause |
| playwright（`--group browser`） | Apache-2.0 |
| greenlet | MIT 和 PSF-2.0 |

## 结论

运行时和可选的 Python 依赖都是宽松许可证（BSD / MIT / Apache / PSF），对本仓库选什么许可证没有限制。需要注意的只有 ffmpeg：用户自己装的带 libx264 的 ffmpeg 是 GPL，本仓库只是以子进程调用它、不分发它；如果将来要打包分发 ffmpeg 二进制（例如 `imageio-ffmpeg` 那样），要遵守 GPL。
