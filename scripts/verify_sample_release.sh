#!/usr/bin/env bash
# End-to-end check of the sample package: verify checksums, extract, run the pipeline, compare with expected/.
#   scripts/verify_sample_release.sh <package dir> [--render] [--lock FILE]
# Without --render: segment, questions, scenes, frames, metrics (seconds, no video decoding).
# With --render: also renders every clip and builds the check page (decodes video; use --lock on a shared machine).
set -euo pipefail
pkg="${1:?usage: verify_sample_release.sh <package dir> [--render] [--lock FILE]}"; shift
render=0 lock=""
while [[ $# -gt 0 ]]; do
  case "$1" in --render) render=1; shift ;; --lock) lock="$2"; shift 2 ;; *) echo "unknown option $1" >&2; exit 2 ;; esac
done
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }
heavy() { if [[ -z "$lock" ]]; then "$@"; elif command -v lockf >/dev/null; then lockf -k "$lock" "$@"; else flock "$lock" "$@"; fi; }

step "checksums and extraction"
python3 "$ROOT/scripts/verify_release.py" "$pkg" --extract-to "$tmp/x"
base="$(find "$tmp/x" -mindepth 1 -maxdepth 1 -type d | head -1)"
run="$base/expected/run.json"
read -r record hour frames seed exclude < <(python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['record'], r['hour'], r['frames'], r['seed'], r['exclude_tags'] or '-')" "$run")
[[ "$exclude" == "-" ]] && exclude=""
W="$tmp/work"; mkdir "$W"
idgold() { uv run --project "$ROOT" idgold "$@"; }

step "pipeline"
idgold segment --record "$base/$record" --hour "$hour" --frames "$frames" ${exclude:+--exclude-tags "$exclude"} --out "$W/segments" >/dev/null
idgold questions --segments "$W/segments" --seed "$seed" --out "$W/questions" >/dev/null
idgold scenes --record "$base/$record" --segments "$W/segments" --questions "$W/questions" --out "$W/scenes" >/dev/null
idgold frames --segments "$W/segments" --questions "$W/questions" --out "$W/frames" >/dev/null
if [[ -f "$base/expected/gold_human.json" ]]; then
  idgold metrics --questions "$W/questions/questions_key.json" --gold "$base/expected/gold_human.json" --scenes "$W/scenes/scenes.json" --identity "$W/segments/identity_window.csv" --out "$W/metrics" >/dev/null
fi

step "compare with expected/"
uv run --project "$ROOT" python - "$base/expected" "$W" <<'EOF'
import json, sys
from pathlib import Path
exp, work = Path(sys.argv[1]), Path(sys.argv[2])
load = lambda p: json.loads(p.read_text(encoding="utf-8"))
pairs = [("segments summary", exp / "segments_summary.json", work / "segments/summary.json"),
         ("questions_key.json", exp / "questions_key.json", work / "questions/questions_key.json"),
         ("scenes.json", exp / "scenes.json", work / "scenes/scenes.json")]
if (exp / "metrics.json").exists():
    pairs.append(("metrics.json", exp / "metrics.json", work / "metrics/metrics.json"))
bad = 0
for name, a, b in pairs:
    same = load(a) == load(b)
    bad += not same
    print(f"[{'OK ' if same else 'DIFF'}] {name}")
sys.exit(1 if bad else 0)
EOF

if [[ "$render" == 1 ]]; then
  step "render clips and build the page"
  heavy uv run --project "$ROOT" idgold render --record "$base/$record" --segments "$W/segments" --questions "$W/questions" --workers 2 --out "$W/render" >/dev/null
  idgold page --render "$W/render" --questions "$W/questions" --frames "$W/frames" --scenes "$W/scenes" --out "$W/page" >/dev/null
  python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print('clips', m['rendered'], '/', m['questions'], 'video mismatch', m['video_mismatch']); sys.exit(0 if m['rendered']==m['questions'] and m['video_mismatch']==0 else 1)" "$W/render/metrics.json"
fi
printf '\n\033[1;32msample package OK\033[0m\n'
