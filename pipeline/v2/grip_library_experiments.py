#!/usr/bin/env python3
"""Offline grip-library experiments on the 4 Peerie Willie clips (replays captured solver inputs).

Three ideas, each switchable:
  1. STRUCK   : score audio only against the strings each stroke actually sounds
                (boom = bass string, chik = strings above the bass, held pair = all).
  2. GROUP    : merge look-alike grips (one is the other with strings added/removed, same bass
                fret) into one answer; the answer shown is the most likely member, with a nudge
                towards fuller grips he is known to play.
  3. PERSONAL : personal vocabulary prior: documented Peerie Willie shapes + grips confirmed by eye on
                OTHER clips (leave-one-clip-out, so a clip never learns from its own answers).

Golden = hand-checked top choice per beat (data/voicings/*.json after the 320-beat visual audit),
excluding beats where the frame was too blurred to judge.
"""
import argparse
import json
import math
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import poc_grip_solver_sk1 as P  # noqa: E402
import neural_amt as NA  # noqa: E402

CLIPS = ["sk1", "sk2", "tom1", "tom2"]  # capture order
ABSTAIN = {
    "tom": {"8:7", "9:7", "11:7", "12:4", "25:3", "27:3", "27:5"},
    "sk1": {"27:6", "28:4", "29:2", "34:7", "60:3", "61:4", "61:5", "62:3", "63:3", "64:1", "64:3",
            "64:7", "65:3", "67:1", "71:1", "71:5", "73:0", "74:7"},
}


def clip_of(file_key, m):
    if file_key == "tom":
        return "tom1" if m <= 13 else "tom2"
    return "sk1" if m <= 36 else "sk2"


def tab_of(fr):
    return "-".join("x" if f < 0 else str(f) for f in fr)


# ---------------------------------------------------------------- 1. struck-string audio scoring
_orig_score = NA.score_grip_neural_amt
STRUCK_W = 1.0


def struck_score(g, amt_item, role):
    """Same scorer, but the recall term only expects notes from strings the stroke really sounds.
    Unstruck-but-held notes are optional: they earn credit if heard, never a penalty if silent."""
    if role not in ("boom", "chik"):
        return _orig_score(g, amt_item, role)
    fr = g["frets"]
    snd = [s for s in range(6) if fr[s] >= 0]
    if len(snd) < 2:
        return _orig_score(g, amt_item, role)
    bass_s = snd[0]
    open_midi = [40, 45, 50, 55, 59, 64]
    s_midi = {s: open_midi[s] + fr[s] for s in snd}
    if role == "boom":
        struck = {bass_s}
    else:
        struck = set(snd[1:]) if len(snd) >= 3 else set(snd)
    Pm = amt_item["P_midi"]
    PCf = amt_item["P_full_pc"]
    p_clip = np.clip(Pm[19:56], 0.06, 0.94)
    req, opt = [], []
    for s in snd:
        m = s_midi[s]
        if not (40 <= m <= 76):
            continue
        p_eff = max(float(p_clip[m - 40]), 0.45 * float(PCf[m % 12]))
        (req if s in struck else opt).append(p_eff)
    if not req:
        return _orig_score(g, amt_item, role)
    # Recall over struck strings, optional notes only add evidence (never subtract)
    logs = [math.log(p) for p in req] + [max(math.log(p), math.log(0.5)) for p in opt]
    pos_ll = 3.5 * float(np.mean(logs))
    full = _orig_score(g, amt_item, role)
    # Replace the original recall term (3.5*mean log over all notes) with the struck-string one
    midi_set = {m for m in g["midi"] if 40 <= m <= 76}
    orig_logs = []
    for m in midi_set:
        p = float(p_clip[m - 40])
        orig_logs.append(math.log(max(p, 0.45 * float(PCf[m % 12]))))
    n_active = float(np.sum(Pm[19:56] >= 0.24))
    if role == "boom" and n_active <= 1.5:
        orig_logs.sort(reverse=True)
        orig_pos = 2.0 * float(np.mean(orig_logs[:min(2, len(orig_logs))]))
        return full  # sparse boom already uses best-2 notes; leave untouched
    orig_pos = 3.5 * float(np.mean(orig_logs))
    return full + STRUCK_W * 0.55 * (pos_ll - orig_pos)


# ---------------------------------------------------------------- 3. personal vocabulary
def shape_sig(fr):
    """Transposition-invariant shape for movable grips; exact frets for grips using open strings."""
    if 0 in fr:
        return ("open",) + tuple(fr)
    pos = [f for f in fr if f > 0]
    if not pos:
        return None
    base = min(pos)
    return ("mov",) + tuple(-1 if f < 0 else f - base for f in fr)


def documented_sigs(grips_raw):
    """Shapes from the Peerie Willie reference (the families the existing style bias boosts)."""
    sigs = set()
    biased = P.apply_peerie_willie_style_bias(grips_raw, boost=1.0, barre_pen=0.0)
    for g0, g1 in zip(grips_raw, biased):
        if g1["prior"] - g0["prior"] > 0.5:
            sigs.add(shape_sig(g0["frets"]))
    return sigs


def apply_personal_prior(grips, vocab_counts, doc_sigs, boost, unseen_pen):
    out = []
    for g in grips:
        g2 = dict(g)
        sig = shape_sig(g["frets"])
        n = vocab_counts.get(sig, 0)
        if n > 0:
            g2["prior"] = g["prior"] + boost * min(1.0, 0.5 + 0.25 * n)
        elif sig in doc_sigs:
            g2["prior"] = g["prior"]  # already boosted by the documented-style bias
        else:
            g2["prior"] = g["prior"] - unseen_pen
        out.append(g2)
    return out


# ---------------------------------------------------------------- 2. look-alike grouping
def lookalike(fa, fb):
    """True when one grip is the other with some strings left out, with the same bass note."""
    sa = [s for s in range(6) if fa[s] >= 0]
    sb = [s for s in range(6) if fb[s] >= 0]
    if not sa or not sb or sa[0] != sb[0] or fa[sa[0]] != fb[sb[0]]:
        return False
    common = 0
    a_extra = b_extra = False
    for s in range(6):
        if fa[s] >= 0 and fb[s] >= 0:
            if fa[s] != fb[s]:
                return False
            common += 1
        elif fa[s] >= 0:
            a_extra = True
        elif fb[s] >= 0:
            b_extra = True
    if a_extra and b_extra:
        return False
    return common >= 2


def group_ranked(ranked, vocab_sigs, full_nudge=0.15):
    """ranked: list of (prob, sv, sa, g). Returns grouped list of (group_prob, sv, sa, rep_g, members)."""
    groups = []
    for item in ranked:
        fr = item[3]["frets"]
        for gp in groups:
            if lookalike(gp["members"][0][3]["frets"], fr):
                gp["members"].append(item)
                break
        else:
            groups.append({"members": [item]})
    out = []
    for gp in groups:
        mem = gp["members"]
        tot = sum(x[0] for x in mem)

        def rep_score(x):
            n_snd = sum(1 for f in x[3]["frets"] if f >= 0)
            known = shape_sig(x[3]["frets"]) in vocab_sigs
            return math.log(max(x[0], 1e-9)) + (full_nudge * n_snd if known else 0.0)

        rep = max(mem, key=rep_score)
        out.append((tot, rep[1], rep[2], rep[3], mem))
    out.sort(key=lambda z: -z[0])
    return out


# ---------------------------------------------------------------- replay
def load_goldens():
    gold = {}
    for fk in ("sk1", "tom"):
        d = json.load(open(os.path.join(REPO, f"data/voicings/{fk}.json")))
        for k, b in d["beats"].items():
            gold[(clip_of(fk, b["m"]), b["m"], b["sub"])] = (fk, k, tuple(b["cands"][0]["frets"]), k in ABSTAIN[fk])
    return gold


def load_audit_keys():
    ov = json.load(open(os.path.join(HERE, "visual_audit_overrides.json")))
    return {(fk, k) for fk in ("tom", "sk1") for k in ov[fk]}


def beat_id(clip, bname):
    parts = bname.split()
    return (clip, int(parts[0][1:]), parts[1])


def run_clip(cap, grips, struck, struck_w=1.0):
    global STRUCK_W
    STRUCK_W = struck_w
    NA.score_grip_neural_amt = struck_score if struck else _orig_score
    sfns = None
    if cap["skel_tab"] is not None:
        sfns = [None if t is None else (lambda g, _t=t: _t.get((tuple(g["frets"]), g["name"]), 0.0)) for t in cap["skel_tab"]]
    res = P.solve_sequence(
        grips, cap["beat_frames"], cap["aud"], key_pc=cap["key_pc"], is_minor=cap["is_minor"],
        key_specs=cap["key_specs"], aud_weight=1.40, pair_motion=cap["pair_motion"],
        inter_motion=cap["inter_motion"], skeleton_bias_fns=sfns,
    )
    NA.score_grip_neural_amt = _orig_score
    return res


def evaluate(cfg, caps, grips_base, gold, audit_keys, doc_sigs, verbose=False):
    stats = Counter()
    per_clip = defaultdict(Counter)
    wrong = []
    for ci, clip in enumerate(CLIPS):
        cap = caps[ci]
        if cfg["personal"]:
            vc = Counter()
            for (c2, m, sub), (fk, k, fr, abst) in gold.items():
                if c2 != clip and not abst:
                    vc[shape_sig(list(fr))] += 1
            grips = apply_personal_prior(grips_base, vc, doc_sigs, cfg["boost"], cfg["unseen_pen"])
            vocab = set(vc) | doc_sigs
        else:
            grips = grips_base
            vocab = doc_sigs
        res = run_clip(cap, grips, cfg["struck"], cfg.get("struck_w", 1.0))
        for i, bf in enumerate(cap["beat_frames"]):
            bid = beat_id(clip, bf[0])
            if bid not in gold:
                continue
            fk, k, gfr, abst = gold[bid]
            if abst:
                continue
            ranked = res[i][0]
            if cfg["group"]:
                gr = group_ranked(ranked, vocab, full_nudge=cfg["nudge"])
                top = [tuple(x[3]["frets"]) for x in gr[:4]]
                top_cls = [[tuple(m[3]["frets"]) for m in x[4]] for x in gr[:4]]
            else:
                top = [tuple(x[3]["frets"]) for x in ranked[:4]]
                top_cls = [[t] for t in top]
            hit1 = top[0] == gfr
            hit4 = gfr in top
            cls1 = gfr in top_cls[0]
            is_fix = (fk, k) in audit_keys
            grp = "fixed" if is_fix else "kept"
            for c in ("all", grp):
                stats[c + "_n"] += 1
                stats[c + "_top1"] += hit1
                stats[c + "_top4"] += hit4
                stats[c + "_cls1"] += cls1
            per_clip[clip]["n"] += 1
            per_clip[clip]["top1"] += hit1
            if not hit1:
                wrong.append((clip, k, tab_of(gfr), tab_of(top[0])))
    return stats, per_clip, wrong


def fmt(stats, per_clip):
    s = []
    for c in ("all", "fixed", "kept"):
        n = stats[c + "_n"] or 1
        s.append(f"{c}: top1 {stats[c+'_top1']}/{stats[c+'_n']} ({100*stats[c+'_top1']/n:.1f}%) "
                 f"top4 {100*stats[c+'_top4']/n:.1f}% class1 {100*stats[c+'_cls1']/n:.1f}%")
    s.append(" | ".join(f"{c} {per_clip[c]['top1']}/{per_clip[c]['n']}" for c in CLIPS))
    return "\n    ".join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="all")
    ap.add_argument("--dump_wrong", default="")
    args = ap.parse_args()
    caps = pickle.load(open(os.path.join(HERE, "solver_inputs_cache.pkl"), "rb"))
    grips_raw = P.build_playable_grip_dictionary()
    grips_base = P.apply_peerie_willie_style_bias(grips_raw)
    doc_sigs = documented_sigs(grips_raw)
    gold = load_goldens()
    audit_keys = load_audit_keys()
    base = dict(struck=False, group=False, personal=False, boost=0.35, unseen_pen=0.10, nudge=0.15)
    configs = {
        "baseline": dict(base),
        "struck": dict(base, struck=True),
        "group": dict(base, group=True),
        "personal": dict(base, personal=True),
        "struck+group": dict(base, struck=True, group=True),
        "struck+personal": dict(base, struck=True, personal=True),
        "group+personal": dict(base, group=True, personal=True),
        "all3": dict(base, struck=True, group=True, personal=True),
        "personal_b15": dict(base, personal=True, boost=0.15, unseen_pen=0.0),
        "personal_b25": dict(base, personal=True, boost=0.25, unseen_pen=0.0),
        "personal_pen05": dict(base, personal=True, boost=0.0, unseen_pen=0.05),
        "struck_w30": dict(base, struck=True, struck_w=0.3),
        "group_nonudge": dict(base, group=True, nudge=0.0),
    }
    if args.configs != "all":
        configs = {k: v for k, v in configs.items() if k in args.configs.split(",")}
    print(f"grips={len(grips_base)} documented shapes={len(doc_sigs)} golden beats="
          f"{sum(1 for v in gold.values() if not v[3])} (abstained {sum(1 for v in gold.values() if v[3])})")
    for name, cfg in configs.items():
        st, pc, wrong = evaluate(cfg, caps, grips_base, gold, audit_keys, doc_sigs)
        print(f"[{name}]\n    {fmt(st, pc)}", flush=True)
        if args.dump_wrong == name:
            for w in wrong:
                print("   WRONG", w)


if __name__ == "__main__":
    main()
