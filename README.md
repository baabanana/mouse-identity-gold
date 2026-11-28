# mouse-identity-gold

[English](README.en.md)

小鼠身份的**金标准标注工具**：在鼠和鼠接触、交叉、断轨（下面统称“事件”）的前后，由人确认每只鼠是谁，得到人工确认过的身份答案，再用它算跟踪器和身份层的正确率。

许可证 MIT（见 [`LICENSE`](LICENSE)），引用见 [`CITATION.cff`](CITATION.cff)。

> 公开的只有代码，数据不公开，见下文[「数据」](#数据)。

## 流程

```
记录目录（录像 + 视觉轨迹）
  └─ idgold segment    切段：轨迹段 + 事件（接触 / 断轨 / 出现 / 消失）
      └─ idgold questions  出题：长事件按 5 秒切片、按实际接触分组；每段只问“开头的字母到结尾分别是几号”
          └─ idgold render     渲染片段（640 px，开头字母、结尾数字，随机颜色；--no-labels：片段里不带字母、数字和颜色，只留细框和 START / END 条，全部由检查页来画）
              ├─ idgold sheets + idgold llm   （可选）LLM 第一轮作答 = 预填
              └─ idgold scenes / frames / page   检查页：框全程用开头字母的颜色，结尾数字用对应字母的颜色
                  ├─ idgold rfid       （可选）每题的 RFID 证据（rfid.js）；人判断不了的题（钻管子）按 RFID 定，来源 rfid
                  └─ idgold server     人工检查：对就回车，不对按 W；几个人可以同时分工标，进度按段存进文件
                      ├─ idgold coverage   从 0:00 起哪一段已经答完（全部题 / 只算重点段）
                      └─ idgold merge      合并成金标准答案（每段注明来源）
                          ├─ idgold metrics   跟踪器、身份层的正确率（按事件类型、区域分开；--from / --to 只算某个时间段）
                          ├─ idgold chain     用金标准答案和 RFID 锚点把轨迹段串成每只鼠的身份
                          │    └─ idgold chain-review  同一张卡同时出现在两处时，整理成带片段的复查页
                          └─ idgold blind     盲答抽样，估计残余错误率
```

金标准流程（内部设计记录 0002 §11，2026-11-09 决定）：**LLM 第一轮作答 + 人全部检查，不再做模型复核。** 只有人确认过的答案（来源 `human`）算金标准；指标默认只用它们。

## 安装

需要 [uv](https://docs.astral.sh/uv/)、Python 3.11+，渲染和拼图需要 `ffmpeg` / `ffprobe`（带 libx264）。

```bash
uv sync                       # 核心：numpy、pandas、opencv-python-headless
uv sync --extra llm           # 可选：LLM 第一轮（anthropic SDK）
uv sync --extra ffmpeg        # 可选：没有系统 ffmpeg 时用 imageio-ffmpeg 带的二进制（GPL 构建）
uv sync --group browser       # 开发：检查页的浏览器测试（用本机的 Google Chrome）
uv run idgold --help
```

## 新片段从头到尾

输入是一条记录的目录（格式见 [`docs/formats.md`](docs/formats.md)）：`record.json`、`manifest.csv`、`arena/regions.json`、小时目录里的 `frames.csv`、`visual_tracks.csv`、`video/`，可选 `tracks.csv`（身份层，指标用）和 `rfid.csv`（锚点用）。

```bash
# 1. 准备：切段 → 出题 → 渲染 → 场景 → 逐帧框 → 检查页（不调 API）
scripts/run_window.sh prepare --record /data/records/REC --hour 2026-11-03_21h --frames 18000 \
    --seed 11 --work work/rec --exclude-tags <登记错误的卡> [--grids] [--lock /path/to/heavy.lock]

# 2. （可选）LLM 第一轮：先估算费用（不联网），确认后再提交；API key 只从环境变量读
uv run idgold llm dry-run --task work/rec/sheets/task.json --out work/rec/llm/requests.jsonl
ANTHROPIC_API_KEY=... uv run idgold llm submit --task work/rec/sheets/task.json --run work/rec/llm --yes
uv run idgold llm collect --task work/rec/sheets/task.json --run work/rec/llm
uv run idgold page --render work/rec/render --questions work/rec/questions --frames work/rec/frames \
    --scenes work/rec/scenes --model work/rec/llm/model_answers.json --out work/rec/page_model

# 3. 人工检查（进度自动写进 state.json，并在 state.json.history/ 留历史版本）
uv run idgold server --page work/rec/page_model --state work/rec/state.json --port 8768
#    浏览器打开 http://127.0.0.1:8768/ ；从另一台电脑：ssh -L 8768:127.0.0.1:8768 <这台机器>

# 4. 合并 → 指标 → 串链
scripts/run_window.sh finish --record /data/records/REC --work work/rec --state work/rec/state.json
```

每一步也可以单独跑（`uv run idgold <命令> --help`）。每一步写自己的输出目录，目录已存在就拒绝，结果不会被覆盖。默认参数是内部 10 分钟金标准片段用的值：两框边缘相距 ≤ 8 px 算接触，同一对的接触间隔 ≤ 5 帧合并，同一轨迹的接触间隔 ≤ 15 帧合并，断轨 ≤ 90 帧且 ≤ 150 px 合成断轨事件，5 秒切片，标记显示 20 帧，片段首尾各定格 12 帧。

## 检查页

- 视频里每只鼠的框全程用开头字母的颜色。结尾图（和视频的结尾阶段）上每只鼠的大标签是当前答案给它的**字母**，旁边小字是号码（如“A 2号”）：和开头同一个字母、是同一只鼠就对；还没分给字母的框是灰色，只标号码。标签会避开别的框和标签。右边的号码按钮是中性色，号码已经分给别的字母时，按钮上有那个字母的小色块。选中一个字母后，也可以直接点结尾图里的框。盲答模式照旧只标号码。
- **回车** 确认并进入下一段；**W** 标错、先跳过；字母键选行再按数字改答案；**U** 看不清，**X** 结尾不在画面，**Q** 整段看不清，**Z** 或 **←** 上一段，**→** 下一段（不确认），**空格** 暂停，**R** 重播。
- 筛选：全部 / 还没确认的 / 重点段（模型拿不准、和跟踪器不同、吃饭区等）/ 标错的。读入旧复核结果时还有“复核有问题”“两轮后仍拿不准”。
- 换筛选时：当前段符合新筛选就留在原处；否则往后找第一段符合的；后面没有（比如已经在结尾）就从头找第一段符合、还没确认的。往后走到结尾时，结束页写明这个筛选下和全部段里各还剩几段没确认，按**回车**跳到这个筛选下第一段没确认的（这个筛选下一段不剩、别处还有时，改看“还没确认的”）。只有全部段都确认过才显示“看完了”。
- **总览**（顶栏“总览”按钮或 **V** 键，**Esc** 关闭）：每段一格，按状态上色：绿 = 已确认没改，蓝 = 已确认改过，黄 = 已确认但有字母答了看不清，红色斜纹 = 标错还没改完，深灰 = 没看（还没确认）；白框是当前段。上面是各状态的数量，下面是按标记（重点段、模型把握高 / 中 / 低、和跟踪结果不同、吃饭区……，只列这一页有的）的完成度，点一类只突出这一类的格子。点一格跳到那一段；当前筛选不显示那一段时照样打开，并提示可以改看“全部的段”。用的是页面里的当前进度（刚改的也算），只读、不保存。盲答模式只显示盲答的段和盲答进度，没有标记分类。命令行同样的内容：`idgold state overview <state.json> --page <页面目录> [--blind]`。
- 进度：用 `idgold server` 打开时每次改动都按段写进 `--state` 文件；直接打开静态页时存在浏览器里。“导出”可以下载进度文件。
- **几个人同时标（分工）**（[`docs/0002-multi-annotator.md`](docs/0002-multi-annotator.md)）：第一次打开时填名字（存在这个浏览器里，顶栏“改名”）；每段记下谁、什么时候标的，以前没有名字的显示“未记名（<日期> 前）”。页面只提交改过的段，别人的进度几秒内出现在顶栏和总览里，不会换掉你眼前这一段的答案。“下一段”、换筛选、结束页跳转会跳过别人正在看的段（总览里带紫点），两个页面不会自动落到同一段；手动打开的段照样打开，并提示谁也在看。同一段两人都改了、答案不同时，后存的人会看到两个答案并排，自己选“用我的”或“用对方的”，两个答案都记在 `state.json.log.jsonl` 里。位置和筛选只存在各自的浏览器里。没有登录：能访问这个端口的人都能改答案。
- **导入旧进度**：页面上的“导入”或命令行 `idgold state import <文件> --page <页面目录> --out <state.json>`，接受旧页面的浏览器快照（`check_state_*.json`）和旧的“导出结果”，记录 / 小时 / 种子不一致时拒绝。
- **人判断不了，按 RFID**（钻管子出去又回来）：页面目录里有 `rfid.js`（`idgold rfid --segments W/segments --questions W/questions/questions_key.json --js W/page/rfid.js`）时，每题显示前后的 RFID 读数和推出的答案，按钮“人判断不了，按 RFID（钻管子）”把它存成 `rfid` 判定（记名；不是人确认，指标默认不算，见 [`docs/metrics.md`](docs/metrics.md) 第 6 节）。`idgold rfid … --state state.json --ids Q…` 还会顺着人确认过的答案和没有接触的轨迹往前 / 往后找读数，并写明证据路径（[`docs/0003-rfid-verdict-and-coverage.md`](docs/0003-rfid-verdict-and-coverage.md)）。
- 哪一段已经答完：`idgold coverage --questions W/questions/questions_key.json --page W/page --state state.json`；指标只算某个时间段：`idgold metrics … --from 0:00 --to 1:00`。
- 盲答模式 `index.html?mode=blind`：不预填、不画彩色跟随框，用来估计残余错误率（`idgold blind`）。视频上只在开头窗口标字母、结尾窗口标号码（页面自己画，所以片段用 `--no-labels` 渲染时也一样），中间什么都不画。

## 指标

见 [`docs/metrics.md`](docs/metrics.md)。逐字母比较：

- **跟踪器**：字母所在的轨迹在结尾还在就是那个数字，否则“不在”。结果分正确、互换、断开、错接；金标准“看不清”单独计数、不进分母。断轨事件里跟踪器按定义都是断开，只报身份层。
- **身份层**（`tracks.csv` 的 `mouse_id`）：开头框和金标准对应的结尾框是否是同一张卡；一方 unknown 记为“未定”，宽口径不计、严口径算错。
- 按事件类型、区域（吃饭区、迷宫、躲避盒……）、组的大小分开报，都带 95% 置信区间。
- **串链**（`idgold chain`）：同一段题里字母和它的答案是同一只鼠；同一条轨迹在两段题之间没有接触时信任跟踪器；用 RFID 锚点给链定卡号，报锚点冲突、同一张卡同时出现在两处、逐帧比对身份层。
- **残余错误率**：预填可能带偏人的判断，所以要用盲答样本估计（`idgold blind sample` / `residual`，Clopper–Pearson 区间）。
- **时间段**：`idgold metrics … --from 0:00 --to 4:07` 只算完全落在这段里的题，输出写明时间段和段内各来源的题数；哪一段已经答完用 `idgold coverage`。
- **按 RFID 定的答案**（来源 `rfid`）：不是金标准，默认不算；`--sources human,rfid` 才算并标“暂定”，因为身份层本身就是用同样的 RFID 读数推出来的（[`docs/metrics.md`](docs/metrics.md) 第 6 节）。

## 测试和验证

```bash
scripts/test.sh                      # 全部测试：只用测试里现造的小数据，不联网、不调 API
scripts/verify_sample_release.sh <示例数据包> [--render]   # 用 1 分钟的示例数据包从头跑一遍并和期望结果比对
uv run python scripts/verify_archive.py --help   # 用内部归档重跑并逐项比对（需要归档，不在仓库里）
```

验证结果写在 [`docs/0001-plan.md`](docs/0001-plan.md) 的“结果”一节。

## 数据

1 分钟的示例数据包 `mouse-identity-gold-sample-v1`（内容见 [`docs/SAMPLE_DATACARD.md`](docs/SAMPLE_DATACARD.md)）目前**不公开**，通过海报页面联系作者可以申请：https://neuroalliance26.murinova.com 。行为数据通过演示 MCP 服务开放，不用登录：https://demo-api.murinova.com/trumouse/mcp 。

打包和校验的脚本留在仓库里：`scripts/make_sample_release.py` 生成示例包，`scripts/verify_release.py` 校验和安全解包，拿到示例包以后 `scripts/verify_sample_release.sh <示例数据包> [--render]` 从头跑一遍流程并和包里的期望结果比对。

## 不在流程里的

内部做过的模型复核（上色拼图让模型核对第一轮）、元信息、多次投票、文字特征（含“疑似互换帧”规则）都没有移植：金标准流程定为第一轮 + 人全部检查（设计记录 0002 §11）；复核不比人便宜，元信息、投票、文字特征都没有超过单次运行的波动，由跟踪器的框算出的数反映不了跟踪器自己的错（§12）。已经付费得到的旧复核结果可以用 `idgold page --legacy-review` 读入，只用来重现旧页面和旧的合并结果。

## 许可证

MIT，见 [`LICENSE`](LICENSE)。依赖都是宽松许可证（BSD / MIT / Apache / PSF），见 [`docs/third-party-licenses.md`](docs/third-party-licenses.md)；渲染用的 ffmpeg 由用户自己安装，带 libx264 的构建是 GPL，本仓库只以子进程调用它、不分发它。
