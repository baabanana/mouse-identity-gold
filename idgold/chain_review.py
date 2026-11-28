"""Review page for chain problems: the same tag on two chains at the same time.

For every overlap reported by `idgold chain` this collects the two chains (tracks, frame spans, RFID anchors of
the tag, the question items that built them and their current answers) and, unless `--no-render`, renders a
short clip of the overlap with both chains' boxes in colour and the anchor moments marked. The page
(`index.html`, self-contained) can sit inside a check page directory and be opened through `idgold server`.
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .fileio import new_dir, read_json, write_atomic, write_json
from .tools import ffmpeg_exe
from .video import Video

FPS = 30
SIZE = 640
COLOURS = {"A": (0, 160, 255), "B": (255, 200, 0)}  # BGR: orange, cyan
ANCHOR = (0, 255, 255)  # yellow


def record_timezone(record_dir: Path) -> timezone:
    try:
        offset = json.loads((Path(record_dir) / "record.json").read_text(encoding="utf-8"))["timezone"]["utc_offset"]
        sign = -1 if offset.startswith("-") else 1
        return timezone(sign * timedelta(hours=int(offset[1:3]), minutes=int(offset[3:5])))
    except (KeyError, ValueError, OSError, TypeError):
        return timezone.utc


def clock(t: float, tz: timezone) -> str:
    return datetime.fromtimestamp(t, tz).strftime("%Y-%m-%d %H:%M:%S.%f")[:-4]


def overlap_cases(chain_dir: Path, segments_dir: Path, questions: dict, gold: dict, tz: timezone, pad: int) -> list[dict]:
    summary = read_json(chain_dir / "summary.json")
    chains = {c["id"]: c for c in read_json(chain_dir / "chains.json")["chains"]}
    frames = pd.read_csv(segments_dir / "frames_window.csv").set_index("frame_id")["time"]
    anchors = pd.read_csv(segments_dir / "anchors.csv", dtype={"tag": str})
    f_lo, f_hi = int(frames.index.min()), int(frames.index.max())
    cases = []
    for number, overlap in enumerate(summary.get("same_tag_overlaps", []), start=1):
        tag, first, last = overlap["tag"], int(overlap["first"]), int(overlap["last"])
        lo, hi = max(f_lo, first - pad), min(f_hi, last + pad)
        sides = {}
        for side, cid in zip("AB", overlap["chains"]):
            chain = chains[cid]
            tracks = [{"track": t["track"], "spans": [[a, b] for a, b in t["spans"]]} for t in chain["tracks"]]
            own = anchors[(anchors["tag"] == tag) & anchors.apply(lambda r: any(t["track"] == r["track_id"] and any(a <= r["frame_id"] <= b for a, b in t["spans"]) for t in tracks), axis=1)]
            items = []
            for node in chain.get("nodes", []):
                qid, io, label = node.split(":")
                entry = gold.get(qid, {})
                q = questions.get(qid, {})
                items.append({"question": qid, "number": int(qid[1:]), "side": io, "label": label, "source": entry.get("source", "none"),
                              "answer": entry.get("map", {}), "kind": q.get("kind"), "lo": q.get("lo"), "hi": q.get("hi")})
            sides[side] = {
                "chain": cid,
                "status": chain["status"],
                "tag": chain["tag"],
                "anchors_by_tag": chain["anchors"],
                "tracks": tracks,
                "first_frame": chain["first_frame"],
                "last_frame": chain["last_frame"],
                "anchors": [{"frame": int(r.frame_id), "time": clock(float(frames.get(int(r.frame_id), np.nan)), tz) if int(r.frame_id) in frames.index else None,
                             "track": int(r.track_id), "d_px": round(float(r.d), 1), "reads": f"{int(r.cluster_reads)}/{int(r.total)}"} for r in own.itertuples(index=False)],
                "items": items,
            }
        cases.append({"n": number, "tag": tag, "first": first, "last": last, "frames": last - first + 1, "seconds": round((last - first + 1) / FPS, 2),
                      "time_first": clock(float(frames[first]), tz), "time_last": clock(float(frames[last]), tz), "clip_lo": lo, "clip_hi": hi,
                      "clip": f"clips/overlap_{number}_{tag}.mp4", "sides": sides})
    return cases


def chain_frames(side: dict) -> dict[int, list[tuple[int, int]]]:
    return {t["track"]: t["spans"] for t in side["tracks"]}


def render_case(case: dict, tracks: pd.DataFrame, frame_times: pd.Series, video: Video, tz: timezone, path: Path, ffmpeg: str) -> int:
    lo, hi = case["clip_lo"], case["clip_hi"]
    window = tracks[(tracks["frame_id"] >= lo) & (tracks["frame_id"] <= hi)]
    spans = {side: chain_frames(case["sides"][side]) for side in "AB"}
    involved = window[window["track_id"].isin(set(spans["A"]) | set(spans["B"]))]
    xs, ys = involved["cx"].to_numpy(dtype=float), involved["cy"].to_numpy(dtype=float)
    side = int(min(1024, max(260, max(np.ptp(xs), np.ptp(ys)) + 160)))
    x0 = int(np.clip((xs.max() + xs.min()) / 2 - side / 2, 0, 1024 - side))
    y0 = int(np.clip((ys.max() + ys.min()) / 2 - side / 2, 0, 1024 - side))
    scale = SIZE / side
    anchor_frames = defaultdict(list)
    for s in "AB":
        for a in case["sides"][s]["anchors"]:
            anchor_frames[a["track"]].append(a["frame"])
    by_frame = {int(f): g for f, g in window.groupby("frame_id")}
    command = [ffmpeg, "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SIZE}x{SIZE}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    written = 0
    try:
        for frame in range(lo, hi + 1):
            if frame not in video.frames.index:
                continue
            image = cv2.resize(video.read(frame)[y0 : y0 + side, x0 : x0 + side], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)
            for row in by_frame.get(frame, pd.DataFrame()).itertuples(index=False):
                top = (int((row.cx - row.w / 2 - x0) * scale), int((row.cy - row.h / 2 - y0) * scale))
                bottom = (int((row.cx + row.w / 2 - x0) * scale), int((row.cy + row.h / 2 - y0) * scale))
                owner = next((s for s in "AB" if any(a <= frame <= b for a, b in spans[s].get(int(row.track_id), ()))), None)
                if owner:
                    colour = COLOURS[owner]
                    cv2.rectangle(image, top, bottom, colour, 3)
                    text = f"{owner} {case['tag']}"
                    anchor = (max(2, top[0]), max(46, top[1] - 6))
                    cv2.putText(image, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
                    cv2.putText(image, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
                elif int(row.track_id) in spans["A"] or int(row.track_id) in spans["B"]:
                    s = "A" if int(row.track_id) in spans["A"] else "B"
                    cv2.rectangle(image, top, bottom, COLOURS[s], 1)
                else:
                    cv2.rectangle(image, top, bottom, (150, 150, 150), 1)
                if any(abs(frame - f) <= 15 for f in anchor_frames.get(int(row.track_id), ())):
                    centre = (int((row.cx - x0) * scale), int((row.cy - y0) * scale))
                    cv2.circle(image, centre, 10, ANCHOR, 3)
                    cv2.putText(image, "RFID", (centre[0] + 12, centre[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ANCHOR, 2)
            during = case["first"] <= frame <= case["last"]
            cv2.rectangle(image, (0, 0), (SIZE, 28), (0, 0, 120) if during else (0, 0, 0), -1)
            stamp = clock(float(frame_times[frame]), tz)[11:] if frame in frame_times.index else ""
            cv2.putText(image, f"{stamp}  frame {frame}" + ("  OVERLAP" if during else ""), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            encoder.stdin.write(image.tobytes())
            written += 1
    finally:
        encoder.stdin.close()
        code = encoder.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed for overlap {case['n']}")
    return written


PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>同一张卡出现在两处</title>
<style>
 :root{--bg:#14171a;--panel:#1e2327;--line:#333b42;--text:#e8ecef;--dim:#98a2ab;--a:#ffa000;--b:#00c8ff;--y:#ffff00}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 -apple-system,"PingFang SC",sans-serif}
 header{padding:14px 18px;border-bottom:1px solid var(--line)} h1{font-size:18px;margin:0 0 4px} .dim{color:var(--dim)}
 main{padding:14px;display:grid;gap:16px;max-width:1300px;margin:0 auto}
 section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px;display:grid;grid-template-columns:minmax(280px,520px) 1fr;gap:16px}
 @media (max-width:900px){section{grid-template-columns:1fr}}
 video{width:100%;background:#000;border-radius:6px;display:block} h2{font-size:16px;margin:0 0 8px}
 button{background:#2a3137;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer;font:inherit}
 table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0 10px} td,th{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}
 .A{color:var(--a);font-weight:700} .B{color:var(--b);font-weight:700} .y{color:var(--y)} code{background:#2a3137;padding:0 4px;border-radius:3px}
 .missing{color:#f0b43c}
</style></head><body>
<header><h1>同一张卡同时出现在两条链上（__N__ 处）</h1>
<div class="dim">一只鼠不能同时在两处：每一处里，要么某条链里的某个人工答案错了，要么某次 RFID 锚点是幽灵读数，要么跟踪器把一只鼠拆成了两个框。
视频里 <span class="A">橙色 A</span>、<span class="B">青色 B</span> 是两条链在可信帧上的框（细线 = 同一条轨迹的其他帧），<span class="y">黄圈 RFID</span> 是这张卡的锚点（前后 0.5 秒），顶栏变红 = 重叠的时段。
看完请判断：这段时间里这张卡真正是哪个框？然后在检查页里核对列出的题（“跳到第 N 段”）。</div></header>
<main id="cases"></main>
<script>
const CASES = __DATA__;
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}[c]));
function sideHtml(name, s) {
  const spans = s.tracks.map(t => `轨迹 ${t.track}：` + t.spans.map(([a,b]) => `${a}–${b}`).join("，")).join("<br>");
  const anchors = s.anchors.length ? s.anchors.map(a => `<tr><td>${esc(a.time || "")}</td><td>${a.frame}</td><td>${a.track}</td><td>${a.d_px} px</td><td>${a.reads}</td></tr>`).join("") : `<tr><td colspan="5" class="dim">没有</td></tr>`;
  const items = s.items.map(i => `<tr><td>${i.question}（第 ${i.number} 段）</td><td>${i.side === "in" ? "开头字母" : "结尾数字"} ${esc(i.label)}</td><td>${esc(i.kind || "")}</td><td class="${i.source === "human" ? "" : "missing"}">${esc(i.source)}</td><td>${esc(JSON.stringify(i.answer))}</td></tr>`).join("");
  return `<h2><span class="${name}">${name}</span> 链 ${s.chain}（${esc(s.status)}，锚点 ${esc(JSON.stringify(s.anchors_by_tag))}）</h2>
  <div class="dim">${spans}</div>
  <table><tr><th>锚点时间</th><th>帧</th><th>轨迹</th><th>距离</th><th>读卡数/该秒总数</th></tr>${anchors}</table>
  <table><tr><th>题</th><th>条目</th><th>类型</th><th>答案来源</th><th>当前答案</th></tr>${items}</table>`;
}
document.getElementById("cases").innerHTML = CASES.map(c => `<section>
  <div><video src="${c.clip}" controls loop muted playsinline preload="metadata"></video>
   <div style="margin-top:6px"><span class="dim">速度</span> ${[0.25,0.5,1].map(r => `<button onclick="this.closest('div').previousElementSibling.playbackRate=${r}">${r}×</button>`).join(" ")}</div>
   <p class="dim">片段：帧 ${c.clip_lo}–${c.clip_hi}（前后各多 ${((c.first - c.clip_lo)/30).toFixed(1)} 秒）</p></div>
  <div><h2>第 ${c.n} 处：卡 ${esc(c.tag)}，重叠 ${c.frames} 帧（${c.seconds} 秒）</h2>
   <p>${esc(c.time_first)} → ${esc(c.time_last)}（记录的本地时间），帧 ${c.first}–${c.last}</p>
   ${sideHtml("A", c.sides.A)}${sideHtml("B", c.sides.B)}</div></section>`).join("");
document.querySelectorAll("video").forEach(v => { v.playbackRate = 0.5; v.addEventListener("loadedmetadata", () => v.playbackRate = 0.5); });
</script></body></html>
"""


def run(args: argparse.Namespace) -> int:
    tz = record_timezone(args.record)
    questions = {q["id"]: q for q in read_json(Path(args.questions) / "questions_key.json")["questions"]}
    gold = read_json(args.gold)["answers"]
    cases = overlap_cases(Path(args.chain), Path(args.segments), questions, gold, tz, int(args.pad_seconds * FPS))
    out = new_dir(Path(args.out))
    (out / "clips").mkdir()
    rendered = {}
    if not args.no_render and cases:
        tracks = pd.read_csv(Path(args.segments) / "tracks_window.csv")
        frame_times = pd.read_csv(Path(args.segments) / "frames_window.csv").set_index("frame_id")["time"]
        hour = read_json(Path(args.segments) / "segments.json")["hour"]
        video, ffmpeg = Video(Path(args.record), hour), ffmpeg_exe()
        for case in cases:
            rendered[case["n"]] = render_case(case, tracks, frame_times, video, tz, out / case["clip"], ffmpeg)
        video.close()
    for case in cases:
        case["rendered_frames"] = rendered.get(case["n"])
    write_json(out / "overlaps.json", cases, indent=1)
    page = PAGE.replace("__N__", str(len(cases))).replace("__DATA__", json.dumps(cases, ensure_ascii=False).replace("</", "<\\/"))
    write_atomic(out / "index.html", page)
    print(json.dumps({"overlaps": len(cases), "rendered": rendered, "out": str(out)}), flush=True)
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("chain-review", help="review page for a tag on two chains at once (with clips)", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chain", type=Path, required=True, help="output directory of `idgold chain`")
    p.add_argument("--segments", type=Path, required=True)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True, help="the gold.json the chain step used")
    p.add_argument("--record", type=Path, required=True, help="record directory (video, record.json for the time zone)")
    p.add_argument("--pad-seconds", type=float, default=3.0, help="clip context before and after the overlap (default 3 s)")
    p.add_argument("--no-render", action="store_true", help="page and data only, no clips")
    p.add_argument("--out", type=Path, required=True, help="new directory (put it inside the page directory to open it through `idgold server`)")
    p.set_defaults(func=run)
