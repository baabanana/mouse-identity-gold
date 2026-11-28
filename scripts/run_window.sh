#!/usr/bin/env bash
# Run one window of one record from start to finish.
# 跑一个片段：先 prepare（切段 → 出题 → 渲染 → 场景 → 逐帧框 → 拼图 → 检查页），人检查完再 finish（合并 → 指标 → 串链）。
#
#   scripts/run_window.sh prepare --record DIR --hour 2026-11-03_21h --work W [--frames 18000] [--skip-frames 0]
#                                 [--seed 10] [--exclude-tags TAG,...] [--model model_answers.json]
#                                 [--grids] [--workers 4] [--lock FILE]
#   scripts/run_window.sh finish  --record DIR --work W --state W/state.json
#
# prepare never calls the API. With --grids it also writes the frame grids for an optional first pass:
#   idgold llm dry-run --task W/sheets/task.json --out W/llm/requests.jsonl        # cost estimate, no network
#   ANTHROPIC_API_KEY=... idgold llm submit --task W/sheets/task.json --run W/llm --yes
#   idgold llm collect --task W/sheets/task.json --run W/llm
#   then rebuild the page:  idgold page ... --model W/llm/model_answers.json --out W/page2
# --lock FILE runs the heavy steps (rendering, frame grids) under `lockf -k FILE` (macOS / BSD) or `flock FILE` (Linux).
set -euo pipefail

mode="${1:-}"; shift || true
record="" hour="" work="" frames=18000 skip=0 seed="" exclude="" model="" grids=0 workers=4 lock="" state=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --record) record="$2"; shift 2 ;;
    --hour) hour="$2"; shift 2 ;;
    --work) work="$2"; shift 2 ;;
    --frames) frames="$2"; shift 2 ;;
    --skip-frames) skip="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --exclude-tags) exclude="$2"; shift 2 ;;
    --model) model="$2"; shift 2 ;;
    --grids) grids=1; shift ;;
    --workers) workers="$2"; shift 2 ;;
    --lock) lock="$2"; shift 2 ;;
    --state) state="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[[ -n "$record" && -n "$work" ]] || { sed -n '2,16p' "$0"; exit 2; }

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
idgold() { uv run --project "$ROOT" idgold "$@"; }
heavy() {
  if [[ -z "$lock" ]]; then "$@"
  elif command -v lockf >/dev/null; then lockf -k "$lock" "$@"
  else flock "$lock" "$@"; fi
}
step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

case "$mode" in
  prepare)
    [[ -n "$hour" ]] || { echo "--hour is required" >&2; exit 2; }
    [[ -n "$seed" ]] || seed=$(( RANDOM % 1000 + 1 ))
    mkdir -p "$work"
    step "segment"
    idgold segment --record "$record" --hour "$hour" --frames "$frames" --skip-frames "$skip" ${exclude:+--exclude-tags "$exclude"} --out "$work/segments"
    step "questions (seed $seed)"
    idgold questions --segments "$work/segments" --seed "$seed" --out "$work/questions"
    step "render clips"
    heavy uv run --project "$ROOT" idgold render --record "$record" --segments "$work/segments" --questions "$work/questions" --workers "$workers" --out "$work/render"
    step "scenes"
    idgold scenes --record "$record" --segments "$work/segments" --questions "$work/questions" --out "$work/scenes"
    step "per-frame boxes"
    idgold frames --segments "$work/segments" --questions "$work/questions" --out "$work/frames"
    if [[ "$grids" == 1 ]]; then
      step "frame grids for the optional first pass"
      heavy uv run --project "$ROOT" idgold sheets --clips "$work/render" --workers "$workers" --out "$work/sheets"
    fi
    step "check page"
    idgold page --render "$work/render" --questions "$work/questions" --frames "$work/frames" --scenes "$work/scenes" ${model:+--model "$model"} --out "$work/page"
    cat <<EOF

Ready. Check the clips:
  uv run --project "$ROOT" idgold server --page "$work/page" --state "$work/state.json" --port 8768
  open http://127.0.0.1:8768/ in Chrome (from another computer: ssh -L 8768:127.0.0.1:8768 <this host>).
Then: scripts/run_window.sh finish --record "$record" --work "$work" --state "$work/state.json"
EOF
    ;;
  finish)
    [[ -n "$state" ]] || { echo "--state is required" >&2; exit 2; }
    stamp=$(date -u +%Y%m%dT%H%M%SZ)
    step "merge"
    idgold merge --page "$work/page" --state "$state" --out "$work/gold_$stamp.json"
    step "metrics (human-checked questions only)"
    idgold metrics --questions "$work/questions/questions_key.json" --gold "$work/gold_$stamp.json" --scenes "$work/scenes/scenes.json" --identity "$work/segments/identity_window.csv" --out "$work/metrics_$stamp"
    step "chain gold answers and RFID anchors"
    idgold chain --segments "$work/segments" --questions "$work/questions/questions_key.json" --gold "$work/gold_$stamp.json" --out "$work/chain_$stamp"
    ;;
  *) sed -n '2,16p' "$0"; exit 2 ;;
esac
