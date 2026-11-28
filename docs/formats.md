# 文件格式 / File formats

所有坐标都是相机画面像素（1024 × 1024），帧号是记录里的 `frame_id`，时间是 Unix 秒（UTC）。
JSON 格式沿用内部研发时的格式，所以旧的结果可以直接读。

## 输入：记录目录

一条记录一个目录（只读）。用到的文件：

```
<记录目录>/
  record.json              小鼠名单 mice[].card_id；时区
  manifest.csv             每个 30 秒分段一行：chunk_index, video, video_sha256, …
  arena/regions.json       区域：content.regions[] = {name, shape: rect|circle|polygon, rect|circle|points}
  <小时目录>/              例如 2026-11-03_21h（主机本地时间）
    frames.csv             frame_id, time, chunk_index, chunk_frame_index, …
    visual_tracks.csv      frame_id, track_id, cx, cy, w, h   （跟踪器的视觉轨迹，切段只用它）
    tracks.csv             frame_id, mouse_id, track_id, …     （身份层；可选，只有指标用）
    rfid.csv               time, tag, x, y, reader, parse_status   （读卡；可选，只有锚点用）
    video/raw_<段号>_<开始时刻>.mp4
```

`visual_tracks.csv` 和 `tracks.csv` 可以只是文件开头的一段（按帧号排序，只要覆盖所选窗口）。

## 工作目录

一个片段一个工作目录 `W/`，每步一个子目录，已存在就拒绝写。

### `W/segments/`（`idgold segment`）

- `segments.json`
  ```json
  {"session": "…", "hour": "…", "f0": 0, "f1": 0, "margin_px": 8.0,
   "segments": [{"id": "S0000", "track_id": 1, "f_start": 0, "f_end": 0, "n_frames": 0,
                 "start_kind": "boundary|birth|event", "end_kind": "boundary|death|event",
                 "from_event": "E0001"|null, "to_event": "E0002"|null}],
   "events": [{"id": "E0000", "kind": "contact|gap|appear|disappear", "first": 0, "last": 0,
               "members": {"<track_id>": [[first, last], …]}}]}
  ```
  `members` 只有接触事件有（每条轨迹在事件里的接触区间）；断轨 / 出现 / 消失事件的成员由 `segments` 的 `to_event` / `from_event` 给出。
- `tracks_window.csv`：`frame_id, track_id, cx, cy, w, h`（窗口内的视觉轨迹）。
- `frames_window.csv`：`frame_id, time`（窗口内的帧，按时间排序）。
- `identity_window.csv`：`frame_id, track_id, mouse_id`（有 `tracks.csv` 时才写）。
- `anchors.csv`：`tag, second, frame_id, track_id, segment, d, cluster_reads, total`。干净的 RFID 锚点：一秒内同一张卡的读数聚成一个质心，质心 100 px 内只有一条轨迹且距离 ≤ 70 px；`segment` 是锚点所在的轨迹段（在事件内部时为空）。
- `report.txt`、`summary.json`：段数、事件数、帧数核对、锚点覆盖。

### `W/questions/questions_key.json`（`idgold questions`）

```json
{"meta": {"session": "…", "hour": "…", "f0": 0, "f1": 0, "seed": 10},
 "questions": [{"id": "Q0001", "event": "E0003", "kind": "contact|gap", "slice": 0, "slices": 1,
                "lo": 0, "hi": 0, "group": [track_id, …],
                "in":  [{"label": "A", "track": 1, "from": 0, "to": 19, "colour": [B, G, R]}],
                "out": [{"label": "1", "track": 1, "from": 15, "to": 34, "colour": [B, G, R]}]}],
 "skipped": {"contact_no_start": 0, "contact_no_end": 0, "appear": 0, "disappear": 0}}
```

每段只问：开头的字母（`in`）到结尾分别是几号（`out`）。字母、数字、颜色都是随机的，互相没有对应关系。这个文件有轨迹号，**不给标注者和模型看**。

### `W/render/`（`idgold render`）

- `clips/Q0001.mp4` …：裁切到这组鼠的正方形区域，640 × 640，30 fps；开头 `START` 定格 12 帧，结尾 `END` 定格 12 帧。
- `data.js`：`window.GOLD = {"meta": {…}, "questions": [{"id", "clip": "clips/Q0001.mp4", "seconds", "in": [{"label", "colour": "#rrggbb"}], "out": […]}]};`（没有轨迹号）
- `metrics.json`：题数、各类数量、视频 sha256 核对；全部成功时另写一个 `done`。

### `W/scenes/scenes.json`（`idgold scenes`）

`{"Q0001": {"kind", "scene", "region", "near_food", "n_in", "n_out", "group", "seconds", ["gap_px", "gap_frames"]}}`。
`scene` 是 `food`（一半以上的框在吃饭区 40 px 内）或多数框所在的区域组（`hide`、`nest`、`maze`、`ramp`、`water_food`、`toy`、`other_region`、`open`）。

### `W/frames/`（`idgold frames`）

- `frames.js`：`window.GOLD_FRAMES = {"Q0001": {"in": [{"label", "t", "to"}], "out": [{"label", "t", "from"}], "f": [[t, x, y, w, h, t, x, y, w, h, …], …]}};`
  `f` 是片段里每一帧（不含定格）的框，坐标在片段的 640 px 裁切里；`t` 是这一段里轨迹的序号；`to` / `from` 是开头字母、结尾数字显示到 / 从第几帧。
- `boxes.json`：`{"Q0001": {"in": [{"label", "box": [x, y, w, h] | null}], "out": […]}}`，开头帧和结尾帧的框（静止图用）。

### `W/sheets/`（`idgold sheets`，可选）

`task.json`（最后写，没有它说明没做完）：`{"questions": [{"id", "letters", "numbers", "frames_shown", "clip_seconds", "sheets": ["Q0001_1.jpg", …]}]}`，加上 4 × 4 拼图。

### 模型答案 `model_answers.json`（`idgold llm collect` / `parse-raw`，可选）

`{"answers": {"Q0001": {"A": "1", "B": "gone"}}, "details": {"Q0001": {"confidence": "high|medium|low", "note": "…"}}}`。
答案是结尾数字、`gone`（不在）或 `unclear`（看不清）。

### `W/page/rfid.js`（`idgold rfid --js`，可选）

`window.GOLD_RFID = {"seconds": 20, "rule": "direct", "questions": {"Q0068": {"in": {"A": {"tag": "…", "dt": -5.3}}, "out": {"1": {"tag": "…", "dt": 3.6}}, "answer": {"A": "1"}}}};`
检查页显示的 RFID 证据：同一条轨迹、题结束前 / 开始后 N 秒内、中间没有接触的锚点（`segments/anchors.csv`），以及按它推出的答案。只列有读数的题。没有这个文件时页面不显示 RFID 按钮；盲答模式不读它。

### `W/page/`（`idgold page`）

`index.html`、`data.js`（`window.GOLD`，在 `render/data.js` 的基础上每段加 `model`、`flags`、`boxes`，读入旧复核结果时再加 `verify`、`proposal`）、`frames.js`、`clips/`（链接到片段目录）。

`flags`：`no_model`、`unclear`、`high|medium|low`（模型把握）、`tracker`（模型答案和跟踪器不同）、`food`；读入旧复核结果时还有 `verify_ok|verify_wrong|verify_unclear|no_verify`、`still_unsure`。

## 检查进度

### 进度文件（新）和旧的浏览器快照：同一个格式

```json
{"key": "gold_check_<session>_<hour>_seed<seed>", "savedAt": "2026-11-09T08:15:43.143Z",
 "state": {"index": 0, "filter": "all",
           "answers": {"Q0001": {"map": {"A": "1", "B": "2"}, "ms": 18622,
                                  "confirmed": true, "changed": false, "verdict": "right"}}}}
```

- `confirmed`：人按了回车（这一段的答案是人确认过的）；`verdict: "wrong"`：人按了 W（标错、还没改）。
- `changed`：确认时的答案和预填不同；`ms`：在这一段上花的时间（毫秒，几个人的时间累加）。
- 既没确认也没标错的记录不算答案（所有工具都只认确认过的和标错的）。

几个人同时标以后（2026-11-27，[`0002-multi-annotator.md`](0002-multi-annotator.md)）只加了字段，旧文件照样能读：

```json
{"key": "…", "savedAt": "…", "rev": 171, "namedSince": "2026-11-27T03:10:00.000Z",
 "state": {"index": 322, "filter": "important",
           "answers": {"Q0400": {"map": {"A": "2"}, "ms": 9000, "confirmed": true, "changed": true, "verdict": "right",
                                 "v": 1, "by": "小王", "at": "2026-11-27T03:12:41.120Z"},
                       "Q0401": {"map": {"A": "2"}, "ms": 3000, "confirmed": false, "v": 2, "by": "小李", "at": "…"}}}}
```

- `v`：这一段的版本号，服务器每存一次新答案 +1；没有这个字段的旧记录算 0。`by`：谁存的（页面上填的名字）。`at`：服务器存下的时间。`via: "import"`：`idgold state import --into` 导入的。
- `namedSince`：第一次按段保存的时间；没有 `by` 的旧记录在页面上显示“未记名（这一天 前）”。
- 确认过又改了答案、还没再确认的段，留一条 `confirmed: false`、没有 `verdict` 的记录（版本号只增不减）；它不算答案。
- `state.index`、`state.filter` 保留，但服务器不再更新、页面也不再读：位置和筛选存在各自的浏览器里。
- **按 RFID 定的答案**（[`0003-rfid-verdict-and-coverage.md`](0003-rfid-verdict-and-coverage.md)，2026-11-27）：`{"map": {"A": "1", "B": "unclear"}, "confirmed": false, "verdict": "rfid", "note": "…"}`。人判断不了（钻管子），`map` 是按 RFID 规则推出的答案（定不了的字母是 `unclear`），`note` 可选（最长 300 字）。它不是人确认，也不是标错；`summary` 多一个 `rfid` 计数、`overview` 多一个 `rfid` 状态（都只在有这类记录时出现）。
- 同目录的 `state.json.log.jsonl`（盲答：`state.blind.json.log.jsonl`）只追加，每行一件事：`saved`（新版本）、`same`（和文件里的答案相同）、`conflict`（这一段被拒，两个答案都记下）、`old-page-refused`（旧页面的整份快照被拒，它改的段都记下）。

### 导出结果（旧页面的“导出结果”按钮，新页面同样有）

`{"meta": {…}, "exportedAt": "…", "answers": {"Q0001": {"map", "model", "verify", "proposal", "verdict", "changed", "ms"}}}`。
只含已确认或标错的段。可以导入：`verdict == "right"` 的当作已确认。

## 金标准答案 `gold.json`（`idgold merge`）

```json
{"meta": {…}, "answers": {"Q0001": {"map": {"A": "1"}, "source": "human", "still_unsure": false}}}
```

`source`：`human`（人确认）、`human_marked_wrong_not_fixed`（人标错但没改，答案仍是预填）、`rfid`（人判断不了、按 RFID 定的，答案是记录里存的 `map`）、`model_verified`（旧复核后的模型答案）、`model_first_pass`（第一轮模型答案）、`none`。
**只有 `human` 是金标准**；指标默认只用 `human`。
