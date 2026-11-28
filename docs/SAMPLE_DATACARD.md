---
license: cc-by-4.0
pretty_name: mouse-identity-gold sample (one minute)
viewer: false
---

# mouse-identity-gold-sample-v1

一分钟的示例数据，用来从头到尾试跑 mouse-identity-gold（切段 → 出题 → 渲染 → 检查页 → 指标）。**不公开**：通过海报页面联系作者可以申请（https://neuroalliance26.murinova.com）。

| 项 | 内容 |
|---|---|
| 来源 | 发布者自己的录像：大场地（公开代号 siteE），名单 20 张卡（其中 1 张登记错误、没有鼠戴），暗期 |
| 窗口 | 1 分钟，1800 帧，30 fps，两个 30 秒视频分段（HEVC 1024×1024，原样拷贝） |
| 表 | `frames.csv`、`visual_tracks.csv`（跟踪器视觉轨迹）、`tracks.csv`（身份层，带 8 个关键点）、`rfid.csv`（读卡），只含这一分钟的行 |
| 金标准示例 | `expected/gold_human.json`：这一分钟前 20 道题的人工盲答（没有预填） |
| 期望结果 | `expected/`：用种子 9 出题得到的题目（67 道：接触 58、断轨 9）、切段摘要（89 段、51 个事件）、场景、指标 |
| 许可证 | 数据 CC BY 4.0（`LICENSE-DATA.txt`）；署名：The Trumouse authors，“mouse-identity-gold-sample-v1”，CC BY 4.0 |

## 处理

- 卡号换成 T01–T20（按原卡号排序；T20 是登记错误、没有鼠戴的那张，跑的时候 `--exclude-tags T20`）；名单外读到的卡换成 U01…；读卡记录里印在卡上的长号码清空；读卡器名只留行列号。
- `record.json` 只留工具会读的字段（小鼠名单、坐标空间、时区偏移、光照时间、单位、关键点），加上公开场地代号；主机、项目、实验、软件版本等都去掉。
- 视频逐字节原样拷贝（sha256 和原记录的清单一致），文件名去掉墙上时间，改成 `raw_<分段号>.mp4`。
- 帧时间（Unix 秒）保留，读卡要靠它对齐。

## 验证

拿到包以后：

```bash
python3 verify_release.py <包目录> --extract-to <新目录>                       # 只用标准库：校验和、安全解包
scripts/verify_sample_release.sh <包目录> [--render] [--lock FILE]            # 在 mouse-identity-gold 仓库里：跑流程并和 expected/ 比对
```

同样的输入生成的 tar 逐字节相同（成员排序、固定时间和属主）。
