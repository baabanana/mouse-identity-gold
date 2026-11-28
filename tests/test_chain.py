"""Chains on synthetic tracks: three mice plus a track break, two contacts, a skipped contact, a swap, anchors and a conflict."""
import json

import numpy as np
import pandas as pd
import pytest

from idgold import chain


def item(label, track, first, last):
    return {"label": label, "track": track, "from": first, "to": last, "colour": [0, 0, 0]}


def contact_question(qid, lo, hi, ins, outs, kind="contact"):
    return {"id": qid, "event": "E" + qid[1:], "kind": kind, "slice": 0, "slices": 1, "lo": lo, "hi": hi,
            "in": [item(label, track, lo, lo + 19) for label, track in ins], "out": [item(label, track, hi - 19, hi) for label, track in outs]}


# track 1, 2, 3 run over frames 0..999, track 4 ends at 400 (track break), track 5 starts at 420
TRACK_FRAMES = {1: (0, 999), 2: (0, 999), 3: (0, 999), 4: (0, 400), 5: (420, 999)}

SEGMENTS = {"f0": 0, "f1": 999, "events": [
    {"id": "E0001", "kind": "contact", "first": 200, "last": 260, "members": {"1": [[200, 260]], "2": [[200, 260]]}},
    {"id": "E0002", "kind": "contact", "first": 600, "last": 640, "members": {"1": [[600, 640]], "3": [[600, 640]]}},
    {"id": "E0003", "kind": "contact", "first": 800, "last": 830, "members": {"2": [[800, 830]], "3": [[800, 830]]}},   # no question was asked for it
    {"id": "E0004", "kind": "gap", "first": 400, "last": 420},
]}

QUESTIONS = [
    contact_question("Q0001", 170, 290, [("A", 1), ("B", 2)], [("1", 2), ("2", 1)]),     # the mice swapped tracks
    contact_question("Q0002", 570, 670, [("A", 3), ("B", 1)], [("1", 1), ("2", 3)]),
    {**contact_question("Q0003", 370, 450, [("A", 4)], [("1", 5)], kind="gap"), "in": [item("A", 4, 381, 400)], "out": [item("1", 5, 420, 439)]},
]

ANSWERS = {
    "Q0001": {"map": {"A": "1", "B": "2"}, "source": "human"},
    "Q0002": {"map": {"A": "2", "B": "1"}, "source": "human"},
    "Q0003": {"map": {"A": "1"}, "source": "human"},
}

ANCHOR_COLUMNS = ["tag", "second", "frame_id", "track_id", "segment", "d", "cluster_reads", "total"]
ANCHORS = [
    ("T01", 100, 1), ("T01", 500, 2),                # chain of letter A of Q0001 (track 1 start, track 2 end)
    ("T02", 100, 2), ("T02", 900, 1),                # chain of letter B of Q0001
    ("T03", 50, 3), ("T04", 700, 3),                 # two tags on the chain of track 3
    ("T02", 620, 1),                                 # inside the contact: not trusted
    ("T05", 100, 4), ("T05", 700, 5),                # chain over the track break
    ("T02", 900, 2),                                 # a lone stretch of track 2 that also says T02 while chain B is T02 at that time
]


def tracks_frame(spec=TRACK_FRAMES):
    return pd.DataFrame([{"frame_id": f, "track_id": t} for t, (a, b) in spec.items() for f in range(a, b + 1)])


def anchors_frame(rows=ANCHORS):
    return pd.DataFrame([dict(zip(ANCHOR_COLUMNS, [tag, frame / 30, frame, track, "", 5.0, 3, 3])) for tag, frame, track in rows])


def identity_frame():
    rows = []

    def put(track, first, last, tag):
        rows.extend({"frame_id": f, "track_id": track, "mouse_id": tag} for f in range(first, last + 1))

    put(1, 0, 189, "T01")
    put(2, 271, 500, "T01")
    put(2, 501, 520, "T02")                          # wrong
    put(2, 521, 799, "unknown")
    put(2, 0, 189, "T02")
    put(1, 271, 589, "T02")                          # track 1 [651, 999] has no identity rows at all
    return pd.DataFrame(rows)


def analyse(**kwargs):
    args = dict(segments_doc=SEGMENTS, tracks=tracks_frame(), anchors=anchors_frame(), identity=identity_frame(), questions=QUESTIONS, answers=ANSWERS, sources=["human"])
    args.update(kwargs)
    return chain.analyse(**args)


def chain_of(result, *node_names):
    found = [c for c in result["chains"] if all(n in c["nodes"] for n in node_names)]
    assert len(found) == 1, (node_names, [c["nodes"] for c in result["chains"]])
    return found[0]


def spans_of(c):
    return {t["track"]: t["spans"] for t in c["tracks"]}


def test_links_and_trusted_frames():
    result = analyse()
    s = result["summary"]
    assert s["links"]["gold_links"] == 5
    assert s["links"]["continuity_links"] == 1          # Q0001 out "2" -> Q0002 in "B" on track 1; the contact in between is outside (290, 570)
    assert s["n_chains"] == 6
    assert s["internal_errors"] == [] and s["ambiguous_frames"]["n_frames"] == 0

    alpha = chain_of(result, "Q0001:in:A")                # mouse of track 1 at the start; it ends on track 2
    assert "Q0001:out:1" in alpha["nodes"]
    assert spans_of(alpha) == {1: [[0, 189]], 2: [[271, 799]]}      # tail stops before the contact that has no question

    beta = chain_of(result, "Q0001:in:B")
    assert set(beta["nodes"]) == {"Q0001:in:B", "Q0001:out:2", "Q0002:in:B", "Q0002:out:1"}
    # head of track 2, then track 1 from the end of question 1, nothing between a letter's `to` and a number's `from` in Q0002
    assert spans_of(beta) == {2: [[0, 189]], 1: [[271, 589], [651, 999]]}

    gamma = chain_of(result, "Q0002:in:A")
    assert set(gamma["nodes"]) == {"Q0002:in:A", "Q0002:out:2"}
    assert spans_of(gamma) == {3: [[0, 589], [651, 799]]}

    delta = chain_of(result, "Q0003:in:A")                # gold link over the track break
    assert spans_of(delta) == {4: [[0, 400]], 5: [[420, 999]]}

    lone = sorted((c for c in result["chains"] if not any(":" in n and n[0] == "Q" for n in c["nodes"])), key=lambda c: c["id"])
    assert [spans_of(c) for c in lone] == [{2: [[831, 999]]}, {3: [[831, 999]]}]       # after the contact without a question
    assert all(c["status"] in ("unlabelled", "tagged") for c in lone)

    covered = {(t["track"], f) for c in result["chains"] for t in c["tracks"] for a, b in t["spans"] for f in range(a, b + 1)}
    assert (1, 220) not in covered and (2, 220) not in covered      # contact of E0001
    assert (1, 620) not in covered and (3, 620) not in covered      # contact of E0002 (and the gap between letter and number)
    assert (2, 815) not in covered and (3, 815) not in covered      # contact without a question
    assert (1, 195) not in covered and (1, 645) not in covered      # between a letter's `to` and a number's `from`
    assert (1, 289) in covered and (1, 589) in covered and (1, 590) not in covered and (1, 650) not in covered and (1, 651) in covered


def test_each_frame_has_one_chain_and_chains_cover_disjoint_rows():
    result = analyse()
    seen = {}
    for c in result["chains"]:
        for t in c["tracks"]:
            for a, b in t["spans"]:
                for f in range(a, b + 1):
                    assert (t["track"], f) not in seen
                    seen[(t["track"], f)] = c["id"]
    assert sum(c["n_frames"] for c in result["chains"]) == len(seen) == result["summary"]["trusted_rows"]


def test_anchors_tags_and_conflicts():
    result = analyse()
    s = result["summary"]
    assert s["anchors"]["total"] == 10 and s["anchors"]["used"] == 9
    assert s["anchors"]["dropped_untrusted"] == 1 and s["anchors"]["dropped_no_track_row"] == 0
    alpha = chain_of(result, "Q0001:in:A")
    beta = chain_of(result, "Q0001:in:B")
    gamma = chain_of(result, "Q0002:in:A")
    delta = chain_of(result, "Q0003:in:A")
    assert (alpha["tag"], alpha["status"], alpha["anchors"]) == ("T01", "tagged", {"T01": 2})
    assert (beta["tag"], beta["status"], beta["anchors"]) == ("T02", "tagged", {"T02": 2})
    assert (delta["tag"], delta["anchors"]) == ("T05", {"T05": 2})
    assert (gamma["tag"], gamma["status"], gamma["anchors"]) == (None, "conflict", {"T03": 1, "T04": 1})
    assert s["conflicts"][0]["chain"] == gamma["id"]
    assert s["chain_status"] == {"tagged": 4, "conflict": 1, "unlabelled": 1}


def test_conflict_majority_option():
    anchors = anchors_frame(ANCHORS + [("T03", 60, 3)] * 4)             # T03 now has 5 of 6 anchors on the chain
    off = analyse(anchors=anchors)
    assert chain_of(off, "Q0002:in:A")["status"] == "conflict"
    on = analyse(anchors=anchors, conflict="majority", majority_share=0.8)
    gamma = chain_of(on, "Q0002:in:A")
    assert (gamma["tag"], gamma["status"]) == ("T03", "majority")
    strict = analyse(anchors=anchors, conflict="majority", majority_share=0.9)
    assert chain_of(strict, "Q0002:in:A")["status"] == "conflict"
    tie = analyse(conflict="majority", majority_share=0.5)               # 1 : 1 is never a majority
    assert chain_of(tie, "Q0002:in:A")["status"] == "conflict"


def test_same_tag_on_overlapping_chains():
    s = analyse()["summary"]
    assert len(s["same_tag_overlaps"]) == 1
    overlap = s["same_tag_overlaps"][0]
    assert overlap["tag"] == "T02" and (overlap["first"], overlap["last"], overlap["n_frames"]) == (831, 999, 169)
    assert s["tags_never_seen"] == ["T03", "T04"]                         # seen in anchors, but only on a conflicting chain
    assert s["chains_with_two_tracks_on_one_frame"] == []


def test_frame_level_comparison_with_identity_layer():
    s = analyse()["summary"]
    cmp_ = s["identity_comparison"]
    alpha = cmp_["per_tag"]["T01"]
    assert (alpha["rows"], alpha["correct"], alpha["wrong"], alpha["unknown"]) == (719, 420, 20, 279)
    assert alpha["lenient"] == pytest.approx(420 / 440) and alpha["strict"] == pytest.approx(420 / 719)
    beta = cmp_["per_tag"]["T02"]
    # chain B: 190 + 319 + 349 rows, plus the lone stretch of track 2 (169 rows) which also carries T02; no identity rows -> unknown
    assert beta["rows"] == 190 + 319 + 349 + 169
    assert beta["correct"] == 190 + 319 and beta["wrong"] == 0 and beta["unknown"] == 349 + 169 and beta["missing_row"] == 349 + 169
    assert cmp_["per_tag"]["T05"]["unknown"] == cmp_["per_tag"]["T05"]["rows"]       # nothing known on the break chain
    assert cmp_["overall"]["rows"] == sum(v["rows"] for v in cmp_["per_tag"].values())
    t01 = s["per_tag"]["T01"]
    assert t01["window_frames"] == 1000 and t01["frames_covered"] == len(set(range(0, 190)) | set(range(271, 800)))
    assert t01["coverage"] == pytest.approx(t01["frames_covered"] / 1000)


def test_without_identity_and_anchors():
    result = analyse(identity=None, anchors=None)
    s = result["summary"]
    assert s["identity_comparison"] == {"available": False}
    assert s["anchors"]["file"] is False and all(c["status"] == "unlabelled" for c in result["chains"])
    assert all(c["tag"] is None for c in result["chains"])
    text = chain.render_report(result)
    assert "没有 identity_window.csv" in text


def test_only_allowed_sources_link():
    answers = {**ANSWERS, "Q0001": {"map": {"A": "1", "B": "2"}, "source": "model_first_pass"}}
    result = analyse(answers=answers)
    assert result["summary"]["links"]["questions_without_allowed_answer"] == 1
    assert result["summary"]["links"]["gold_links"] == 3
    assert chain_of(result, "Q0001:in:A") is not None and "Q0001:out:1" not in chain_of(result, "Q0001:in:A")["nodes"]
    prov = analyse(answers=answers, sources=["human", "model_first_pass"])
    assert prov["summary"]["provisional"] is True and prov["summary"]["links"]["gold_links"] == 5
    assert "暂定" in chain.render_report(prov)


def test_gone_unclear_and_duplicate_answers_do_not_link():
    answers = {"Q0001": {"map": {"A": "gone", "B": "unclear"}, "source": "human"},
               "Q0002": {"map": {"A": "1", "B": "1"}, "source": "human"},               # two letters on one number
               "Q0003": {"map": {"A": "9"}, "source": "human"}}                          # no such number
    result = analyse(answers=answers)
    links = result["summary"]["links"]
    assert links["gold_links"] == 0 and links["letters_gone"] == 1 and links["letters_unclear"] == 1
    assert links["duplicate_targets"] == [{"qid": "Q0002", "number": "1", "letters": ["A", "B"]}]
    assert links["invalid_answers"] == ["Q0003:A=9"]


def test_skipped_question_blocks_the_continuity_link():
    # the same two tracks, but a contact with no question lies between question 1 and question 2 on track 1
    segments = {"f0": 0, "f1": 999, "events": [
        {"id": "E1", "kind": "contact", "members": {"1": [[200, 260]], "2": [[200, 260]]}},
        {"id": "E2", "kind": "contact", "members": {"1": [[400, 420]], "2": [[400, 420]]}},       # skipped
        {"id": "E3", "kind": "contact", "members": {"1": [[600, 640]], "2": [[600, 640]]}},
    ]}
    questions = [contact_question("Q0001", 170, 290, [("A", 1), ("B", 2)], [("1", 1), ("2", 2)]),
                 contact_question("Q0002", 570, 670, [("A", 1), ("B", 2)], [("1", 1), ("2", 2)])]
    answers = {"Q0001": {"map": {"A": "1", "B": "2"}, "source": "human"}, "Q0002": {"map": {"A": "1", "B": "2"}, "source": "human"}}
    tracks = tracks_frame({1: (0, 999), 2: (0, 999)})
    blocked = chain.analyse(segments, tracks, None, None, questions, answers, ["human"])
    assert blocked["summary"]["links"]["continuity_links"] == 0 and blocked["summary"]["links"]["continuity_blocked"] == 2
    first = chain_of(blocked, "Q0001:in:A")
    second = chain_of(blocked, "Q0002:in:A")
    assert first["id"] != second["id"]
    assert spans_of(first)[1] == [[0, 189], [271, 399]]                     # stops where the skipped contact starts
    assert spans_of(second)[1] == [[421, 589], [651, 999]]                  # starts where the skipped contact ends
    lone = [c for c in blocked["chains"] if all(not n.startswith("Q") for n in c["nodes"])]
    assert lone == []                                                       # [190..199] etc. are inside question windows
    # without the skipped contact the two questions are one chain per mouse
    segments_open = {**segments, "events": [e for e in segments["events"] if e["id"] != "E2"]}
    joined = chain.analyse(segments_open, tracks, None, None, questions, answers, ["human"])
    assert joined["summary"]["links"]["continuity_links"] == 2
    assert spans_of(chain_of(joined, "Q0001:in:A", "Q0002:in:A"))[1] == [[0, 189], [271, 589], [651, 999]]


def test_consecutive_slices_of_one_event_share_the_boundary_frame():
    segments = {"f0": 0, "f1": 599, "events": [{"id": "E1", "kind": "contact", "members": {"1": [[150, 450]], "2": [[150, 450]]}}]}
    questions = [contact_question("Q0001", 120, 300, [("A", 1), ("B", 2)], [("1", 2), ("2", 1)]),
                 contact_question("Q0002", 300, 480, [("A", 2), ("B", 1)], [("1", 2), ("2", 1)])]
    answers = {"Q0001": {"map": {"A": "1", "B": "2"}, "source": "human"},      # slice 1: the mouse of track 1 ends on track 2 (swap)
               "Q0002": {"map": {"A": "2", "B": "1"}, "source": "human"}}      # slice 2: and back to track 1
    tracks = tracks_frame({1: (0, 599), 2: (0, 599)})
    result = chain.analyse(segments, tracks, None, None, questions, answers, ["human"])
    assert result["summary"]["links"]["continuity_links"] == 2           # out [281..300] -> in [300..319] on both tracks, although they are inside the contact
    c = chain_of(result, "Q0001:in:A", "Q0002:out:2")
    assert set(c["nodes"]) == {"Q0001:in:A", "Q0001:out:1", "Q0002:in:A", "Q0002:out:2"}
    assert spans_of(c) == {1: [[0, 139], [461, 599]], 2: [[281, 319]]}
    assert result["summary"]["internal_errors"] == [] and result["summary"]["ambiguous_frames"]["n_frames"] == 0
    # with a question missing in between (slice 2 not asked) the boundary link does not exist
    only_first = chain.analyse(segments, tracks, None, None, questions[:1], {"Q0001": answers["Q0001"]}, ["human"])
    assert only_first["summary"]["links"]["continuity_links"] == 0


def test_overlapping_windows_of_different_chains_are_dropped_not_double_counted():
    # a window clipped at the start of the data: the letter and the number of the same track overlap on frames 27..31
    segments = {"f0": 0, "f1": 200, "events": [{"id": "E1", "kind": "contact", "members": {"1": [[0, 20]], "2": [[0, 20]]}}]}
    questions = [contact_question("Q0001", 0, 46, [("A", 1), ("B", 2)], [("1", 2), ("2", 1)])]
    questions[0]["in"] = [item("A", 1, 0, 31), item("B", 2, 0, 31)]
    questions[0]["out"] = [item("1", 2, 27, 46), item("2", 1, 27, 46)]
    swap = {"Q0001": {"map": {"A": "1", "B": "2"}, "source": "human"}}
    tracks = tracks_frame({1: (0, 200), 2: (0, 200)})
    result = chain.analyse(segments, tracks, None, None, questions, swap, ["human"])
    s = result["summary"]
    assert s["ambiguous_frames"]["n_frames"] == 10                          # 27..31 on track 1 and on track 2
    assert {(r["track"], r["first"], r["last"]) for r in s["ambiguous_frames"]["runs"]} == {(1, 27, 31), (2, 27, 31)}
    assert s["internal_errors"] == []
    assert sum(c["n_frames"] for c in result["chains"]) == s["trusted_rows"]
    same = {"Q0001": {"map": {"A": "2", "B": "1"}, "source": "human"}}      # no swap: same chain on both sides, the frames stay
    result = chain.analyse(segments, tracks, None, None, questions, same, ["human"])
    assert result["summary"]["ambiguous_frames"]["n_frames"] == 0


def test_two_tracks_of_one_chain_on_one_frame_is_reported():
    # an impossible answer: letter on track 1 and number on track 2 are the same frames, so the chain has two boxes at one time
    segments = {"f0": 0, "f1": 300, "events": []}
    question = {"id": "Q0001", "event": "E1", "kind": "contact", "slice": 0, "slices": 1, "lo": 100, "hi": 119, "in": [item("A", 1, 100, 119)], "out": [item("1", 2, 100, 119)]}
    tracks = tracks_frame({1: (0, 300), 2: (0, 300)})
    result = chain.analyse(segments, tracks, None, None, [question], {"Q0001": {"map": {"A": "1"}, "source": "human"}}, ["human"])
    overlaps = result["summary"]["chains_with_two_tracks_on_one_frame"]
    assert len(overlaps) == 1 and overlaps[0]["tracks"] == [1, 2] and (overlaps[0]["first"], overlaps[0]["last"], overlaps[0]["n_frames"]) == (100, 119, 20)
    assert "同一帧占了两条轨迹" in chain.render_report(result)


def test_cli_writes_outputs(tmp_path):
    seg = tmp_path / "segments"
    seg.mkdir()
    (seg / "segments.json").write_text(json.dumps(SEGMENTS), encoding="utf-8")
    tracks_frame().assign(cx=1.0, cy=1.0, w=10, h=5).to_csv(seg / "tracks_window.csv", index=False)
    anchors_frame().to_csv(seg / "anchors.csv", index=False)
    identity_frame().to_csv(seg / "identity_window.csv", index=False)
    (tmp_path / "questions_key.json").write_text(json.dumps({"meta": {}, "questions": QUESTIONS}), encoding="utf-8")
    (tmp_path / "gold.json").write_text(json.dumps({"meta": {}, "answers": ANSWERS}), encoding="utf-8")
    out = tmp_path / "chain_out"
    argv = ["--segments", str(seg), "--questions", str(tmp_path / "questions_key.json"), "--gold", str(tmp_path / "gold.json"), "--out", str(out)]
    assert chain.main(argv) == 0
    chains = json.loads((out / "chains.json").read_text(encoding="utf-8"))
    assert len(chains["chains"]) == 6 and {"id", "tag", "status", "anchors", "tracks", "n_frames"} <= set(chains["chains"][0])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["internal_errors"] == [] and summary["anchors"]["used"] == 9
    text = (out / "chain_report.md").read_text(encoding="utf-8")
    assert "# 串链报告" in text and "T01" in text
    with pytest.raises(FileExistsError):
        chain.main(argv)


def test_geometry_helpers():
    assert chain.complement(0, 10, [(2, 3), (3, 5), (9, 20)]) == [(0, 1), (6, 8)]
    assert chain.complement(0, 10, []) == [(0, 10)]
    assert chain.complement(0, 10, [(-5, 20)]) == []
    assert chain.free_left([(200, 260)], 0, 570) == 261 and chain.free_left([(200, 260)], 0, 100) == 0
    assert chain.free_left([(200, 600)], 0, 570) == 570                      # x is inside the contact
    assert chain.free_right([(600, 640)], 999, 290) == 599 and chain.free_right([], 999, 290) == 999
    assert chain.free_right([(100, 300)], 999, 200) == 200
    assert chain.merge_intervals([(5, 8), (1, 2), (3, 4), (20, 30)]) == [(1, 8), (20, 30)]


def random_scenario(rng, n_tracks=4, n_events=12):
    """Contacts one after another (windows never overlap), pad 30 like the real questions, random answers and skipped questions."""
    segments = {"f0": 0, "f1": 0, "events": []}
    questions, answers = [], {}
    cursor = 100
    for number in range(1, n_events + 1):
        group = sorted(int(t) for t in rng.choice(np.arange(1, n_tracks + 1), size=int(rng.integers(2, 4)), replace=False))
        first, last = cursor, cursor + int(rng.integers(0, 200))
        segments["events"].append({"id": f"E{number}", "kind": "contact", "first": first, "last": last, "members": {str(t): [[first, last]] for t in group}})
        cursor = last + 61 + int(rng.integers(0, 150))
        if rng.random() < 0.2:
            continue                                                    # a contact without a question
        qid = f"Q{number:04d}"
        letters = [chr(65 + i) for i in range(len(group))]
        outs = [str(i + 1) for i in range(len(group))]
        order = [int(i) for i in rng.permutation(len(group))]
        question = {"id": qid, "event": f"E{number}", "kind": "contact", "slice": 0, "slices": 1, "lo": first - 30, "hi": last + 30,
                    "in": [item(letters[i], group[order[i]], first - 30, first - 11) for i in range(len(group))],
                    "out": [item(outs[i], group[int(j)], last + 11, last + 30) for i, j in enumerate(rng.permutation(len(group)))]}
        questions.append(question)
        choice = [int(i) for i in rng.permutation(len(group))]
        answers[qid] = {"map": {letters[i]: (outs[choice[i]] if rng.random() > 0.15 else str(rng.choice(["gone", "unclear"]))) for i in range(len(group))}, "source": "human"}
    end = cursor + 100
    segments["f1"] = end
    tracks = tracks_frame({t: (0, end) for t in range(1, n_tracks + 1)})
    return segments, tracks, questions, answers


@pytest.mark.parametrize("seed", range(12))
def test_no_frame_belongs_to_two_chains_on_valid_input(seed):
    rng = np.random.default_rng(seed)
    segments, tracks, questions, answers = random_scenario(rng)
    result = chain.analyse(segments, tracks, None, None, questions, answers, ["human"])
    s = result["summary"]
    assert s["internal_errors"] == [] and s["ambiguous_frames"]["n_frames"] == 0
    seen = set()
    for c in result["chains"]:
        for t in c["tracks"]:
            for a, b in t["spans"]:
                for f in range(a, b + 1):
                    assert (t["track"], f) not in seen
                    seen.add((t["track"], f))
    assert len(seen) == s["trusted_rows"]
    contact_frames = {(int(t), f) for e in segments["events"] for t, ivs in e["members"].items() for a, b in ivs for f in range(a, b + 1)}
    # inside a contact only the frames of items next to a slice boundary could be trusted; one-slice questions have none
    assert not (seen & contact_frames)
    # every chain is a physically possible trajectory when the answers are consistent: the same mouse never on two tracks at once
    assert s["chains_with_two_tracks_on_one_frame"] == []


def close_events(second_first):
    """Two contacts of tracks 1 and 2 so close that the question windows (pad 30) overlap on both tracks."""
    segments = {"f0": 0, "f1": 599, "events": [
        {"id": "E1", "kind": "contact", "members": {"1": [[200, 230]], "2": [[200, 230]]}},
        {"id": "E2", "kind": "contact", "members": {"1": [[second_first, second_first + 30]], "2": [[second_first, second_first + 30]]}},
    ]}
    questions = [contact_question("Q0001", 170, 260, [("A", 1), ("B", 2)], [("1", 1), ("2", 2)]),
                 contact_question("Q0002", second_first - 30, second_first + 60, [("A", 1), ("B", 2)], [("1", 1), ("2", 2)])]
    answers = {q["id"]: {"map": {"A": "1", "B": "2"}, "source": "human"} for q in questions}
    return segments, tracks_frame({1: (0, 599), 2: (0, 599)}), questions, answers


def test_overlapping_windows_link_when_no_contact_lies_in_the_overlap():
    segments, tracks, questions, answers = close_events(275)          # windows [170, 260] and [245, 335] overlap on 245..260
    result = chain.analyse(segments, tracks, None, None, questions, answers, ["human"])
    s = result["summary"]
    assert s["links"]["continuity_links"] == 2 and s["ambiguous_frames"]["n_frames"] == 0 and s["internal_errors"] == []
    assert spans_of(chain_of(result, "Q0001:in:A", "Q0002:out:1")) == {1: [[0, 189], [241, 264], [316, 599]]}


def test_overlapping_windows_with_a_contact_in_the_overlap_are_ambiguous():
    segments, tracks, questions, answers = close_events(255)          # the second contact starts inside the first window
    result = chain.analyse(segments, tracks, None, None, questions, answers, ["human"])
    s = result["summary"]
    assert s["links"]["continuity_links"] == 0 and s["links"]["continuity_blocked"] == 2
    assert {(r["track"], r["first"], r["last"]) for r in s["ambiguous_frames"]["runs"]} == {(1, 241, 244), (2, 241, 244)}
    assert s["internal_errors"] == []
    seen = [(t["track"], f) for c in result["chains"] for t in c["tracks"] for a, b in t["spans"] for f in range(a, b + 1)]
    assert len(seen) == len(set(seen)) and (1, 242) not in seen and (2, 242) not in seen
