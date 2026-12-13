#!/usr/bin/env python3
"""Parse human-confirmed golden labels into a locked held-out evaluation file
pipeline/v2/golden_test_set.json (never to be used for training).
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import poc_grip_solver_sk1 as P  # noqa: E402

OPEN_MIDI = [40, 45, 50, 55, 59, 64]
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
PC_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

LINE_RE = re.compile(r"^(sk1|sk2|tom1|tom2)\s+(\d+:\d+):\s+(.+)$")


def parse_tab(tab_str):
    parts = tab_str.strip().split("-")
    if len(parts) != 6:
        raise ValueError(f"Expected 6 hyphen-separated tokens in tab '{tab_str}'")
    frets = []
    for tok in parts:
        if tok.lower() == "x":
            frets.append(-1)
        else:
            if not re.fullmatch(r"\d+", tok):
                raise ValueError(f"Invalid fret token '{tok}' in tab '{tab_str}'")
            f = int(tok)
            if not (0 <= f <= 20):
                raise ValueError(f"Fret out of range 0..20: {f} in '{tab_str}'")
            frets.append(f)
    if all(f < 0 for f in frets):
        raise ValueError(f"Tab has no sounded strings: '{tab_str}'")
    return frets, "-".join("x" if f < 0 else str(f) for f in frets)


def midi_name(m):
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def shape_norm_from_frets(frets):
    active = [f for f in frets if f >= 0]
    mn = min(active)
    if mn == 0:
        return "OPEN:" + "-".join("x" if f < 0 else str(f) for f in frets)
    return "-".join("x" if f < 0 else str(f - mn) for f in frets)


def tab_pcs(frets):
    return sorted({(OPEN_MIDI[s] + f) % 12 for s, f in enumerate(frets) if f >= 0})


def is_lookalike(tab_a, tab_b):
    if not tab_a or not tab_b:
        return False
    if tab_a == tab_b:
        return True
    fa, _ = parse_tab(tab_a)
    fb, _ = parse_tab(tab_b)
    if tab_pcs(fa) != tab_pcs(fb):
        return False
    shared_eq = all(a == b for a, b in zip(fa, fb) if a >= 0 and b >= 0)
    diff_s = sum(1 for a, b in zip(fa, fb) if a != b)
    return shared_eq and diff_s <= 2


def main():
    ap = argparse.ArgumentParser(description="Save confirmed human golden review labels into golden_test_set.json")
    ap.add_argument("--input", default=os.path.join(HERE, "golden_review_raw.txt"), help="Raw human paste text file")
    ap.add_argument("--output", default=os.path.join(HERE, "golden_test_set.json"), help="Output golden_test_set.json")
    args = ap.parse_args()

    raw_text = open(args.input, "r", encoding="utf-8").read()
    key_data = json.load(open(os.path.join(HERE, "golden_review_key.json"), "r", encoding="utf-8"))
    rev_data = json.load(open(os.path.join(REPO, "data/golden_review.json"), "r", encoding="utf-8"))

    key_by_id = {(it["clip"], it["beatKey"]): it for it in key_data["items"]}
    rev_by_id = {(it["clip"], it["beatKey"]): it for it in rev_data["items"]}

    lib = P.build_playable_grip_dictionary()
    dict_by_tab = {"-".join("x" if x < 0 else str(x) for x in g["frets"]): g for g in lib}

    beats = []
    cant_tell = []
    seen_ids = set()
    counts_by_clip = {}

    for lineno, raw_line in enumerate(raw_text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = LINE_RE.match(line)
        if not m:
            raise ValueError(f"Line {lineno} did not match expected format: {line}")
        clip, beat_key, payload = m.group(1), m.group(2), m.group(3).strip()
        uid = (clip, beat_key)
        if uid in seen_ids:
            raise ValueError(f"Duplicate beat {clip} {beat_key} on line {lineno}")
        if uid not in key_by_id or uid not in rev_by_id:
            raise ValueError(f"Beat {clip} {beat_key} not found in golden_review_key.json / golden_review.json")
        seen_ids.add(uid)

        k_it = key_by_id[uid]
        r_it = rev_by_id[uid]

        if payload == "CANT_TELL":
            cant_tell.append({"id": k_it["id"], "clip": clip, "beatKey": beat_key})
            continue

        was_none = False
        if payload.startswith("NONE:"):
            was_none = True
            tab_raw = payload[len("NONE:"):].strip()
        else:
            tab_raw = payload

        frets, tab_clean = parse_tab(tab_raw)
        midi_notes = [OPEN_MIDI[s] + f for s, f in enumerate(frets) if f >= 0]
        note_names = [midi_name(mn) for mn in midi_notes]
        pcs = sorted({mn % 12 for mn in midi_notes})
        bass_midi = midi_notes[0]
        bass_note = midi_name(bass_midi)
        n_strings = len(midi_notes)
        in_dict = tab_clean in dict_by_tab
        dict_names = [dict_by_tab[tab_clean]["name"]] if in_dict else []

        entry = {
            "id": k_it["id"],
            "clip": clip,
            "fk": k_it["fk"],
            "beatKey": beat_key,
            "m": int(k_it["m"]),
            "bi": int(k_it["bi"]),
            "sub": k_it["sub"],
            "role": r_it["role"],
            "key": r_it["key"],
            "beatStart": float(r_it["beatStart"]),
            "beatEnd": float(r_it["beatEnd"]),
            "stratum": k_it["stratum"],
            "fi_sync": int(k_it["fi_sync"]),
            "fi_old": int(k_it["fi_old"]),
            "av_offset_s": float(k_it["av_offset_s"]),
            "tab": tab_clean,
            "frets": frets,
            "midi_notes": midi_notes,
            "note_names": note_names,
            "pcs": pcs,
            "pc_names": [PC_NAMES[p] for p in pcs],
            "bass_midi": bass_midi,
            "bass_note": bass_note,
            "n_strings": n_strings,
            "is_single_bass": (n_strings == 1),
            "was_none": was_none,
            "in_1273_dict": in_dict,
            "dict_name": dict_names[0] if dict_names else None,
            "shape_norm": shape_norm_from_frets(frets),
            "pre_top1_tab": k_it["pre_top1_tab"],
            "pre_top1_name": k_it["pre_top1_name"],
            "audit_top1_tab": k_it["audit_top1_tab"],
            "audit_top1_name": k_it["audit_top1_name"],
        }
        beats.append(entry)
        counts_by_clip[clip] = counts_by_clip.get(clip, 0) + 1

    n_conf = len(beats)
    in_dict_cnt = sum(1 for b in beats if b["in_1273_dict"])
    missing_cnt = n_conf - in_dict_cnt
    single_bass_cnt = sum(1 for b in beats if b["is_single_bass"])
    unique_shapes_cnt = len({b["shape_norm"] for b in beats})
    solver_exact = sum(1 for b in beats if b["pre_top1_tab"] == b["tab"])
    solver_near = sum(1 for b in beats if is_lookalike(b["pre_top1_tab"], b["tab"]))
    audit_exact = sum(1 for b in beats if b["audit_top1_tab"] == b["tab"])
    audit_near = sum(1 for b in beats if is_lookalike(b["audit_top1_tab"], b["tab"]))

    out_obj = {
        "policy": "HELD_OUT_EVAL_ONLY_DO_NOT_TRAIN",
        "version": "v1",
        "total_planned": int(key_data["counts"]["total"]),
        "confirmed_count": n_conf,
        "cant_tell_count": len(cant_tell),
        "counts_by_clip": counts_by_clip,
        "summary": {
            "in_1273_dict": in_dict_cnt,
            "missing_from_1273_dict": missing_cnt,
            "single_bass_count": single_bass_cnt,
            "unique_shapes": unique_shapes_cnt,
            "solver_exact": solver_exact,
            "solver_near_miss_or_exact": solver_near,
            "audit_exact": audit_exact,
            "audit_near_miss_or_exact": audit_near,
        },
        "beats": beats,
        "cant_tell_beats": cant_tell,
    }

    tmp_p = args.output + ".tmp"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    os.replace(tmp_p, args.output)

    clip_str = ", ".join(f"{k}={v}" for k, v in counts_by_clip.items())
    print(f"Saved {args.output}")
    print(
        f"confirmed={n_conf} ({clip_str}, cant_tell={len(cant_tell)}), "
        f"in_dict={in_dict_cnt}/{n_conf}, missing={missing_cnt}/{n_conf}, "
        f"single_bass={single_bass_cnt}/{n_conf}, unique_shapes={unique_shapes_cnt}, "
        f"solver_exact={solver_exact}/{n_conf} (near={solver_near}/{n_conf}), "
        f"audit_exact={audit_exact}/{n_conf} (near={audit_near}/{n_conf})"
    )


if __name__ == "__main__":
    main()
