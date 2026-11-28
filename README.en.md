# mouse-identity-gold

[中文](README.md)

A **gold-standard identity annotation tool** for group-housed mice: before and after every contact, crossing or track break ("event"), a person confirms which mouse is which. The confirmed answers are then used to measure how often the tracker and the identity layer get identities right.

License: MIT (see [`LICENSE`](LICENSE)); cite with [`CITATION.cff`](CITATION.cff).

> Only the code is public; the data are not, see [Data](#data) below.

## Pipeline

```
record directory (video + visual tracks)
  └─ idgold segment    track segments + events (contact / gap = track break / appear / disappear)
      └─ idgold questions  long events cut into 5 s slices, grouped by actual contact; each question asks
      │                    only "which end number is each start letter?"
          └─ idgold render     clips (640 px; start letters, end numbers, random colours; --no-labels: no letters, numbers or colours in the clips, only thin boxes and the START / END bar, the check page draws everything)
              ├─ idgold sheets + idgold llm   (optional) LLM first pass = pre-fill
              └─ idgold scenes / frames / page   check page: each box keeps its start letter's colour,
                  │                               end numbers take the colour of the letter they are matched to
                  ├─ idgold rfid       (optional) RFID evidence per question (rfid.js); questions a person cannot judge (tube) answered from RFID, source rfid
                  └─ idgold server     human check: Enter if right, W if wrong; several people at once, each on different questions; saved per question
                      ├─ idgold coverage   which stretch from 0:00 is answered (all questions / important ones)
                      └─ idgold merge      gold answers (each question records its source)
                          ├─ idgold metrics   tracker / identity-layer accuracy by event kind and region (--from / --to: one time range)
                          ├─ idgold chain     chain gold answers and RFID anchors into per-mouse identities
                          │    └─ idgold chain-review  a tag on two chains at once -> review page with clips
                          └─ idgold blind     blind re-answer sample for the residual error rate
```

Gold flow (internal design record 0002 §11, decided 2026-11-09): **LLM first pass + a person checks everything; no model review round.** Only answers confirmed by a person (source `human`) are gold, and metrics use only those by default.

## Install

Needs [uv](https://docs.astral.sh/uv/), Python 3.11+, and `ffmpeg` / `ffprobe` with libx264 for rendering and frame grids.

```bash
uv sync                       # core: numpy, pandas, opencv-python-headless
uv sync --extra llm           # optional: LLM first pass (anthropic SDK)
uv sync --extra ffmpeg        # optional: imageio-ffmpeg's bundled binary when no system ffmpeg (a GPL build)
uv sync --group browser       # dev: browser tests of the check page (uses the installed Google Chrome)
uv run idgold --help
```

## A new window, start to finish

Input is one record directory (see [`docs/formats.md`](docs/formats.md)): `record.json`, `manifest.csv`, `arena/regions.json`, and in the hour directory `frames.csv`, `visual_tracks.csv`, `video/`, optionally `tracks.csv` (identity layer, for metrics) and `rfid.csv` (anchors).

```bash
# 1. prepare: segment -> questions -> render -> scenes -> boxes -> page (no API call)
scripts/run_window.sh prepare --record /data/records/REC --hour 2026-11-03_21h --frames 18000 \
    --seed 11 --work work/rec --exclude-tags <mis-registered card> [--grids] [--lock /path/to/heavy.lock]

# 2. (optional) LLM first pass: estimate first (offline), then submit; the key is read from the environment only
uv run idgold llm dry-run --task work/rec/sheets/task.json --out work/rec/llm/requests.jsonl
ANTHROPIC_API_KEY=... uv run idgold llm submit --task work/rec/sheets/task.json --run work/rec/llm --yes
uv run idgold llm collect --task work/rec/sheets/task.json --run work/rec/llm
uv run idgold page --render work/rec/render --questions work/rec/questions --frames work/rec/frames \
    --scenes work/rec/scenes --model work/rec/llm/model_answers.json --out work/rec/page_model

# 3. human check (progress goes to state.json, with history in state.json.history/)
uv run idgold server --page work/rec/page_model --state work/rec/state.json --port 8768
#    open http://127.0.0.1:8768/ ; from another computer: ssh -L 8768:127.0.0.1:8768 <this host>

# 4. merge -> metrics -> chain
scripts/run_window.sh finish --record /data/records/REC --work work/rec --state work/rec/state.json
```

Every step also runs on its own (`uv run idgold <command> --help`) and writes a new output directory (existing ones are refused, nothing is overwritten). Defaults are the values of the internal 10-minute gold window: contact when box edges are within 8 px, a pair's contacts <= 5 frames apart merge, a track's contacts <= 15 frames apart merge, track breaks <= 90 frames and <= 150 px become gap events, 5 s slices, labels shown for 20 frames, 12 held frames at each end of a clip.

## Check page

- Each box keeps its start letter's colour through the clip. In the end picture (and the end stage of the clip) each mouse's big label is the **letter** the current answer gives it, with the number in small neutral text ("A 2号"): the same letter at the start and at the end must be the same mouse. End boxes no letter has are grey with only their number. Labels keep off other boxes and labels. The number buttons on the right are neutral; a small chip in a letter's colour shows which letter has that number now. With a letter selected, clicking a box in the end picture gives it that number. Blind mode still shows numbers only.
- **Enter** confirm and next; **W** mark wrong and move on; a letter key then a number key changes an answer; **U** unclear, **X** not at the end, **Q** whole question unclear, **Z** or **←** previous, **→** next (without confirming), **space** pause, **R** replay.
- Filters: all / not confirmed yet / important (model unsure, disagrees with the tracker, feeding area, ...) / marked wrong; with old review results also "review found a problem" and "still unsure after two rounds".
- Changing the filter keeps the current question if the new filter shows it; otherwise it goes to the next question the filter shows; if there is none after it (e.g. at the end) it goes to the first question the filter shows that is not confirmed yet. At the end of a filter the end page says how many questions are left unconfirmed under this filter and overall, and **Enter** goes to the first one left under this filter (or, when this filter has none left but others are, switches to "not confirmed yet"). It says "done" only when every question is confirmed.
- **Overview** (the "总览" button or **V**, **Esc** closes): one cell per question coloured by status: green = confirmed unchanged, blue = confirmed changed, yellow = confirmed with an "unclear" letter, red stripes = marked wrong and not fixed yet, dark grey = not seen (not confirmed); the white frame is the current question. Counts per status on top, progress per flag below (important, model confidence high / medium / low, differs from the tracker, feeding area, ...; only kinds the page has), click a kind to highlight its cells. Click a cell to open that question; if the current filter hides it, it opens anyway with a note offering "all questions". Uses the page's live progress, read only, never saves. Blind mode shows the blind questions and blind progress only, without flag kinds. Same numbers on the command line: `idgold state overview <state.json> --page <page dir> [--blind]`.
- Progress: with `idgold server` every change is written to the `--state` file, question by question; as static files it stays in the browser. "Export" downloads the progress file.
- **Several people at once (each on different questions)** ([`docs/0002-multi-annotator.md`](docs/0002-multi-annotator.md), in Chinese): the page asks for a name the first time (kept in that browser, "改名" in the header to change it); every answer records who saved it and when, older answers show as unnamed. The page sends only the questions it changed; other people's progress shows up in the header and the overview within a few seconds without replacing the answer on screen. "Next", a new filter and the end page skip questions someone else is looking at (a dot in the overview), and two pages never land on the same question by themselves; a question opened by hand opens anyway with a note. When two people saved different answers for the same question, the later one sees both side by side and chooses; both are kept in `state.json.log.jsonl`. Position and filter stay in each browser. There is no login: anyone who can reach the port can change answers.
- **Import old progress**: the page's import button or `idgold state import <file> --page <page dir> --out <state.json>`; accepts the old page's browser snapshot (`check_state_*.json`) and old exports; refuses a different record / hour / seed.
- **Cannot be judged, take RFID** (a mouse leaves through a tube and comes back): with `rfid.js` in the page directory (`idgold rfid --segments W/segments --questions W/questions/questions_key.json --js W/page/rfid.js`) each question shows the RFID reads just before / after and the answer they give; the button stores it as an `rfid` verdict (with the name; not a confirmation, left out of the metrics by default, see `docs/metrics.md` section 6). `idgold rfid … --state state.json --ids Q…` also follows human-confirmed answers and contact-free tracks to the nearest read and writes the path (`docs/0003-rfid-verdict-and-coverage.md`, in Chinese).
- What is answered: `idgold coverage --questions W/questions/questions_key.json --page W/page --state state.json`; metrics for a time range only: `idgold metrics … --from 0:00 --to 1:00`.
- Blind mode `index.html?mode=blind`: no pre-fill, no colour-following overlay; used for the residual error estimate (`idgold blind`). The clip shows the letters in the start window and the numbers in the end window only (drawn by the page, so the same with `--no-labels` clips), nothing in between.

## Metrics

See [`docs/metrics.md`](docs/metrics.md) (Chinese). Per start letter:

- **Tracker**: the end number on the same track, else "gone". Outcomes: correct, swap, broken, false continuation; gold "unclear" is counted separately and never enters the denominator. Gap events are broken for the tracker by definition, so only the identity layer is reported there.
- **Identity layer** (`mouse_id` in `tracks.csv`): is the start box's tag the same as the tag of the end box the gold answer names? If either side is unknown the letter is "unresolved" (excluded from the lenient rate, an error in the strict rate).
- Broken down by event kind, region (feeding area, maze, shelter, ...) and group size, with 95% intervals.
- **Chaining** (`idgold chain`): a letter and its answer are the same mouse; a track is trusted between two questions when it has no contact in between; RFID anchors give each chain its tag. Reports anchor conflicts, a tag in two places at once, and a frame-level comparison with the identity layer.
- **Residual error**: the pre-fill may bias the person, so estimate it on a blind sample (`idgold blind sample` / `residual`, Clopper–Pearson intervals).
- **Time range**: `idgold metrics … --from 0:00 --to 4:07` keeps the questions entirely inside the range and reports the range and the count per source; `idgold coverage` says which stretch is answered.
- **Answers from RFID** (source `rfid`): not gold, left out by default; `--sources human,rfid` includes them as provisional, because the identity layer is built from the same RFID reads (`docs/metrics.md` section 6).

## Tests and verification

```bash
scripts/test.sh                      # all tests: synthetic data made inside the tests; no network, no API key
scripts/verify_sample_release.sh <sample package> [--render]   # run the one-minute sample package end to end and compare
uv run python scripts/verify_archive.py --help   # re-run on the internal archive and compare item by item
```

Results are in the "结果 / results" section of [`docs/0001-plan.md`](docs/0001-plan.md).

## Data

The one-minute sample package `mouse-identity-gold-sample-v1` (contents: [`docs/SAMPLE_DATACARD.md`](docs/SAMPLE_DATACARD.md)) is **not public**; it is available on request: contact the authors via the poster page, https://neuroalliance26.murinova.com. Behaviour data are open through a demo MCP server, no login needed: https://demo-api.murinova.com/trumouse/mcp

The packaging and verification scripts stay in the repository: `scripts/make_sample_release.py` builds the sample package, `scripts/verify_release.py` checks and safely extracts it, and with the package `scripts/verify_sample_release.sh <sample package> [--render]` runs the pipeline end to end and compares with the expected results inside the package.

## Not included

The internal model review round (coloured grids, the model checks the first pass), metadata prompts, repeated-run voting and text features (including the "suspected exchange frame" rule) were not ported: the gold flow is first pass + full human check (design record 0002 §11); review is not cheaper than a person, and metadata, voting and text features did not beat the run-to-run variation; numbers computed from the tracker's own boxes cannot reveal the tracker's own errors (§12). Review results that were already paid for can be read with `idgold page --legacy-review`, only to reproduce older pages and merged answers.

## License

MIT, see [`LICENSE`](LICENSE). All dependencies are permissive (BSD / MIT / Apache / PSF), see [`docs/third-party-licenses.md`](docs/third-party-licenses.md). The ffmpeg used for rendering is installed by the user; builds with libx264 are GPL, and this repository only runs it as a subprocess and does not distribute it.
