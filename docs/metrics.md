# 指标定义（metrics / chain / blind）

本文件定义 `idgold metrics`、`idgold chain`、`idgold blind` 算的每个数字。代码在 `idgold/metrics.py`、`idgold/chain.py`、`idgold/blind.py`、`idgold/stats.py`，测试用的都是合成数据。文件格式见 `docs/formats.md`，计划见 `docs/0001-plan.md` 第 6、7 节。

## 1. 基本概念

- **题（question）**：一个事件（接触 `contact` 或断轨 `gap`）里的一个 5 秒片段。开头的框是**字母**（`in` 条目：轨迹 `track`、帧范围 `from`–`to`），结尾的框是**数字**（`out` 条目）。
- **答案**：金标准 `gold.json` 里每个字母对应一个结尾数字、`gone`（这只鼠不在结尾这一组的框里）或 `unclear`（人也看不清）。
- **来源 `source`**：`human`（人确认）、`human_marked_wrong_not_fixed`、`rfid`（人判断不了、按 RFID 定的，见第 6 节）、`model_verified`、`model_first_pass`、`none`。**只有 `human` 是金标准**。`--sources` 加入别的来源时，所有输出都标“暂定”（见第 6 节）。
- 帧范围都是闭区间 `[from, to]`。

## 2. 跟踪器（视觉轨迹的连续性）

### 2.1 跟踪器自己的答案

对每个字母，找结尾数字里**轨迹号相同**的那个条目：

```
tracker_map(字母) = 那个数字的编号；找不到则 "gone"
```

例：题里字母 A 的轨迹是 61，结尾数字 `2` 的轨迹也是 61，所以跟踪器答案 A → `2`；字母 B 的轨迹 62 在结尾没有，B → `gone`。

### 2.2 逐字母结果

| 金标准 | 跟踪器 | 结果 |
|---|---|---|
| 数字 a | 同一个数字 a | `correct` 正确 |
| 数字 a | 另一个数字 b ≠ a | `swap` 互换 |
| 数字 a | `gone` | `broken` 断开（轨迹在事件里断了） |
| `gone` | 某个数字 | `false_continue` 错接（框留在了不该在的地方） |
| `gone` | `gone` | `correct` |
| `unclear` | 任意 | `unclear` 看不清，**单独计数，不进分母** |

```
字母正确率 = correct / (correct + swap + broken + false_continue)
整段全对率 = 所有非 unclear 字母都是 correct 的题数 / 至少有一个非 unclear 字母的题数
```

### 2.3 断轨题（kind = gap）

断轨题里开头条目和结尾条目是不同的轨迹（旧轨迹断了、新轨迹出现），所以跟踪器答案按定义永远是 `gone`，结果永远是“断开”（或“正确”，当金标准也是 `gone`）。这样的数字没有信息量，**跟踪器的指标只算接触类**；断轨题只报身份层。输出里 `tracker.by_kind.gap` 写 `not_applicable`，`letters.csv` 里 `tracker_outcome` 是 `n/a_gap`。

## 3. 身份层（每帧的 `mouse_id`）

输入 `identity_window.csv`（`frame_id, track_id, mouse_id`）。`mouse_id` 是卡号，认不出来是 `unknown`。卡号当字符串读（`0815`、`1E5` 这样的不能被读成数字）。`unknown`、空串、`nan`、`none`、`null` 都不是已知卡号。

### 3.1 一个条目的身份 s / e

条目 = (轨迹, `from`, `to`)。取这条轨迹在 `[from, to]` 内的所有身份行（没有行的帧忽略）。令 n = 行数，k = 其中已知卡号的行数：

1. n = 0：身份是 `missing`（缺）。
2. 否则若 **k > n / 2**（已知卡号严格占多数）：取已知卡号里最多的那个；两个卡号并列最多则是 `unknown`（并列）。
3. 否则：`unknown`——即使某个卡号是相对最多的，只要已知卡号加起来不到一半，就不采用。

所以“已知卡号优先于 unknown，但只在已知卡号占多数时”。例：8 帧 `T05` + 2 帧 `unknown` → `T05`；4 帧 `T05` + 6 帧 `unknown` → `unknown`；5 帧 `T05` + 5 帧 `unknown` → `unknown`（刚好一半不算多数）；5 帧 `T05` + 3 帧 `T06` + 5 帧 `unknown` → `T05`（unknown 单个最多，但已知卡号合起来占多数）；4 帧 `T05` + 4 帧 `T06` + 5 帧 `unknown` → `unknown`（两个卡号并列）。

字母的身份记 s，数字 n 的身份记 e(n)。

### 3.2 逐字母结果

| 金标准 | 条件 | 结果 |
|---|---|---|
| 数字 n | s、e(n) 都是已知卡号且相同 | `correct` 一致 |
| 数字 n | 都已知但不同 | `wrong` 不一致（身份跟错了鼠） |
| 数字 n | s 或 e(n) 是 unknown / missing | `unresolved` 未定 |
| `gone` | s 已知，且等于同一题里**任意一个**结尾数字的 e | `wrong`（标签跳到了另一只鼠身上） |
| `gone` | s 已知，且不等于任何结尾数字的已知 e | `correct` |
| `gone` | s 是 unknown / missing | `unresolved` |
| `unclear` | — | 不计分，单独计数 |

注意 `gone` 的“一致”是弱检验：结尾的身份都是 unknown 时它会自动通过。

```
宽口径 = correct / (correct + wrong)                      未定不进分母
严口径 = correct / (correct + wrong + unresolved)          未定算错
覆盖率 = (correct + wrong) / (correct + wrong + unresolved)
整段（严）= 所有非 unclear 字母都 correct 的题数 / 至少有一个非 unclear 字母的题数
整段（宽）= 在“至少有一个已判断字母”的题里，没有 wrong 字母的题数占比
```

`letters.csv` 的 `identity_note` 记录原因：`s_unknown`、`e_unknown`、`s_missing`、`label_jumped_to_out=2` 等。

## 4. 分组和区间

- 分组：按事件类型（contact / gap）、按场景（`scenes.json` 的 `scene`，如 `food`（吃饭区）、`maze`、`hide`、`nest`、`open` …）、按组大小（题里的字母数：1 / 2 / 3 / 4+）、按来源（只在包含多个来源时）。跟踪器的分组表只含接触类。
- 每个比例都带 n 和 95% **Clopper–Pearson 精确区间**（`idgold/stats.py`，不依赖 scipy）。x 个成功、n 次：

```
下界 = Beta^{-1}(α/2;   x,     n - x + 1)    x = 0 时下界 = 0
上界 = Beta^{-1}(1-α/2; x + 1, n - x)        x = n 时上界 = 1      （α = 0.05）
```

  x = 0 时上界 = 1 − (α/2)^(1/n)，n = 100 约 3.62%（“三之律”近似 3/n = 3%）；x = 5、n = 100 时区间 [1.64%, 11.28%]。区间只量化“题/字母数有限”的抽样不确定性，不含“金标准本身有错”的误差（那一项见第 8 节）。
- 同一题里的字母、同一轨迹的相邻字母并不独立，区间对字母级比例偏窄；整题级的比例更稳妥。

## 5. 命令和输出

```
idgold metrics --questions questions_key.json --gold gold.json [--scenes scenes.json] \
               [--identity identity_window.csv] [--sources human] [--from 0:00] [--to 1:00] --out DIR
```

- `--from` / `--to`：从窗口开头算起的秒数，或 m:ss。只算题窗口（`lo`–`hi`）完全落在这段里的题；时间用 `frames_window.csv`（默认在 `--questions` 旁边的 `../segments/` 里，`--frames` 可指定；没有就按 30 fps）。`metrics.json` 的 `meta.time_range` 和 `metrics.md` 开头写明时间段、段内题数和各来源的题数。
- 哪一段已经答完：`idgold coverage --questions … --page … --state …`。“答完” = 人确认或 `rfid`；两种口径（全部题、只算重点段），列出从 0:00 起连续答完到哪里、被哪一题挡住，以及最长的几段。

- `metrics.json`：全部数字（`tracker`、`identity`、`inputs`、`meta`）。
- `metrics.md`：中文表格。
- `letters.csv`：每个字母一行：`qid, kind, scene, letter, gold, tracker, tracker_outcome, s, e, identity_outcome, source, group_size, identity_note, provisional`。
- 输出目录必须不存在（结果不覆盖）。`inputs` 里记录被来源过滤掉的题数、没有答案的题数、缺字母和取值不合法的答案。

## 6. 暂定结果

`--sources` 里含 `human` 以外的来源时：`metrics.json` 的 `meta.provisional = true`，`metrics.md` 开头有“暂定结果”提示，按来源的表里非 human 的行标“（暂定）”，`letters.csv` 的 `provisional` 列为 `yes`。这些数字只用来看趋势，不是金标准。

**`rfid` 来源**（[0003](0003-rfid-verdict-and-coverage.md)）：小鼠钻管子出去又回来，人看视频判断不了是不是同一只，答案按前后两次的 RFID 读数定。它默认不算，`--sources human,rfid` 才算进去，并且是暂定的，原因：

- 身份层本身就是用同样的 RFID 读数推出来的，拿 RFID 定的答案去评身份层，是自己评自己，一致是必然的，说明不了身份层准不准。
- 这类题几乎都是断轨题，断轨题本来就不算跟踪器指标（2.3 节），所以对跟踪器的数字也没有帮助。
- 但在覆盖情况（`idgold coverage`）里，`rfid` 算作已答完：这些题人已经尽力了，挡着时间段没有意义。

## 7. 串链（`idgold chain`）

```
idgold chain --segments DIR --questions questions_key.json --gold gold.json [--sources human] \
             [--conflict off|majority] [--majority-share 0.8] [--roster T01,T02,...] --out DIR
```

`DIR` 里要有 `segments.json`、`tracks_window.csv`、`anchors.csv`，可选 `identity_window.csv`。

**节点**：每个题目条目（题号、in/out、标号）带 (轨迹, from, to)；再加上没有被任何条目覆盖的轨迹段（没有任何条目的轨迹整条是一个节点，有接触区间的则按接触区间切开；题的时间窗内、接触内的帧不算）。

**金标准连接**：答案来源在 `--sources` 里的题，字母 → 数字 n 把字母的节点和数字 n 的节点并起来。`gone`、`unclear` 不连。同一题里两个字母指向同一个数字（自相矛盾）一个都不连，记入 `duplicate_targets`。

**轨迹连续连接**：每条轨迹的条目按题的窗口顺序排（窗口互不重叠时就是帧的顺序：字母看 `from`，数字看 `to`，同一帧数字在前）。相邻的两个条目 a、b，只有 a 是数字（out）、b 是字母（in）才连，且这条轨迹自己的任何接触区间（`segments.json` 的 `events[].members[轨迹号]`）都不与 a、b 之间的开区间相交（两个端点取小的和大的，开区间 `(lo, hi)`；`hi − lo < 2` 时区间为空，总是连）。同一事件连续两个 5 秒片段共享边界帧，所以连；中间漏掉一道题（没有出题）时接触区间会挡住，不连。字母 → 数字这一步只由金标准答案决定，**不按轨迹**连同一题的 in → out。

**可信帧**：一个条目自己的帧 `[from, to]` 可信；字母向前、数字向后延伸到相邻条目、轨迹端点或这条轨迹的下一个接触区间为止（所以：轨迹开头到第一个字母的 `to`；两个连起来的数字→字母之间，从数字的 `from` 到字母的 `to`；最后一个数字的 `from` 到轨迹结尾；被漏掉的接触挡住时到接触边缘为止）。**字母 `to` 到数字 `from` 之间的帧不可信**（团内不标逐帧身份）。

一个帧只能属于一条链。两个条目的窗口重叠（相邻事件靠得很近，或窗口被数据边界截短），又分属两条链时，重叠的帧从两边都去掉，记入 `summary.json` 的 `ambiguous_frames`（不是内部错误）。`internal_errors` 只在真正不可能的情况下才非空（同一轨迹帧可信两次）；测试里在窗口互不重叠的随机合成数据上验证它们都为空。

**锚点**：`anchors.csv` 的每一行按 (track_id, frame_id) 找所在的链；落在不可信帧的丢弃并计数（`dropped_untrusted`）。

**链的卡号**：链上只有一张卡 → 这张卡（`tagged`）；有几张 → `conflict`，列出各卡的锚点数，卡号为空；`--conflict majority` 时若最多的卡占锚点的比例 ≥ `--majority-share` 且唯一最多则取它（`majority`，默认关）；没有锚点 → `unlabelled`。

**一致性检查**：同一张卡出现在两条帧有重叠的链上（一只鼠不能同时在两处）→ 逐条报重叠帧数和起止；一条链在同一帧占了两条轨迹 → 报；名册里（身份层、锚点、`--roster`）有、但没有链用上的卡 → `tags_never_seen`。

**逐帧比对身份层**（有 `identity_window.csv` 时）：对有卡号的链的可信帧，`mouse_id` 等于链的卡号 → 一致，是另一个已知卡号 → 不一致，unknown 或身份层没有这一行 → 未知。总的和每张卡分别报；宽口径 = 一致 /（一致 + 不一致），严口径 = 一致 / 全部；还报每张卡覆盖的帧数 / 窗口帧数。相邻帧高度相关，所以不给置信区间。

输出：`chains.json`（每条链：`id, tag, status, anchors, tracks[{track, spans, n_frames}], n_frames, nodes`，另有 `links`）、`summary.json`、`chain_report.md`。

## 8. 盲答残余错误率（`idgold blind`）

“预填 + 人工检查”的残余错误不能用确认率估计（预填会带偏人），要用不看预填的盲答样本：

1. `idgold blind sample --gold gold.json [--scenes scenes.json] --n 100 --seed 1 [--strata scene|kind|none] [--sources human] --out sample.json [--page PAGE_DIR]`：从答案来源允许的题里分层随机抽样。每层按总体题数比例分配（最大余数法），非空层尽量至少 1 题，不超过层的大小。全是 `unclear` 的题没有可比的字母，不进总体。记录每层的总体数、抽样数、权重 `N_h / n_h`。`--page` 另写 `PAGE_DIR/blind.js`（`window.GOLD_BLIND = {"ids": [...]};`），已存在则拒绝。
2. 另一个人（或同一人隔一段时间）在盲答模式下作答，得到进度快照 `blind_state.json`。**只有 `confirmed` 的记录算作答**。
3. `idgold blind residual --sample sample.json --gold gold.json --blind blind_state.json [--adjudication adj.json] --out DIR`：
   - 逐字母比较盲答和金标准（任一方是 `unclear` 的字母不比），报字母级、整题级（任一字母不同）的不一致率和精确区间，按层报；
   - 分层加权估计 = (Σ_h w_h · 不一致单位数) / (Σ_h w_h · 单位数)，`w_h = N_h / n_h`，其中 n_h 是该层可比较的题数；括号里的近似区间用线性化方差（带有限总体校正），样本小或不一致很少时不可靠，以精确区间为准；
   - 裁决文件 `{"Q0001": {"gold_wrong": true, "note": "…"}}` 判定不一致的题谁错。残余错误率 = 金标准错的题数 / n（n = 可比较的题数），给精确区间和加权估计。一个错都没有时上界约 3/n（n = 100 约 3%，精确 3.62%）。没裁决的不一致题单独列出，并给“全部算金标准错”的上界。两边一致的题按金标准对处理（两边犯同一个错的可能性无法排除）。

输出：`residual.json`、`residual.md`、`comparison.csv`。**抽样、盲答和裁决要人来做，工具只算统计。**

## 9. 已知局限

- 身份层的“未定”很多是 `unknown`（记录里没认出来的帧），严口径会把它们全算错，宽口径只看已认出的；两个数一起看。
- 断轨题的跟踪器不计分，所以跟踪器的总体正确率只代表接触类。
- 串链只信“字母→数字”的人工答案和“没有接触的轨迹延续”；答案本身错了会让一条链接到两只鼠，表现为锚点冲突、同一张卡出现在重叠的两条链上，或一条链在同一帧占了两条轨迹。
- `unclear` 的字母既不连接也不计分，所以样本里 `unclear` 多的场景被低估了难度。
