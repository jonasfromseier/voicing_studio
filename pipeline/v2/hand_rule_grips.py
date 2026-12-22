#!/usr/bin/env python3
"""Biomechanical hand-rule grip generator (v3) extending the base dictionary with:
1. Open grips with muted high-e (when harmonic content stays intact)
2. Single-note walking bass runs on strings 6 & 5 (frets 0..12)
3. Systematic movable E6-root, A5-root, line-cliche, inversion, and natural 3/4-string
   muted-interior subsets within a 4-fret span (including thumb-over and index-barre).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import poc_grip_solver_sk1 as P  # noqa: E402

OPEN_MIDI = P.OPEN_MIDI
NOTE_NAMES = P.NOTE_NAMES

EXPECTED_IVS = {
    "":        {0, 4, 7},
    "m":       {0, 3, 7},
    "aug":     {0, 4, 8},
    "7":       {0, 4, 7, 10},
    "maj7":    {0, 4, 7, 11},
    "m7":      {0, 3, 7, 10},
    "m(maj7)": {0, 3, 7, 11},
    "6":       {0, 4, 7, 9},
    "m6":      {0, 3, 7, 9},
    "6/9":     {0, 2, 4, 9},
    "m6/9":    {0, 2, 3, 9},
    "9":       {0, 2, 4, 10},
    "m9":      {0, 2, 3, 10},
    "maj9":    {0, 2, 4, 11},
    "13":      {0, 4, 9, 10},
    "7b9":     {0, 1, 4, 10},
    "7#9":     {0, 3, 4, 10},
    "7#5":     {0, 4, 8, 10},
    "7b5":     {0, 4, 6, 10},
    "m7b5":    {0, 3, 6, 10},
    "dim7":    {0, 3, 6, 9},
    "bass":    {0},
}


def build_hand_rule_grip_library():
    grips = {}

    # 1. Seed from the 1,273-grip base dictionary
    for g in P.build_playable_grip_dictionary():
        g2 = dict(g)
        g2["frets"] = list(g["frets"])
        g2["fingers"] = list(g["fingers"])
        g2["fingerings"] = [list(fg) for fg in (g.get("fingerings") or [g["fingers"]])]
        g2["midi"] = list(g["midi"])
        g2["pcs"] = set(g["pcs"])
        grips[tuple(g2["frets"])] = g2

    def add_grip(frets, fingers, root_s, quality, family, prior=0.0, root_pc_override=None, custom_name=None):
        if any(f < -1 or f > 16 for f in frets):
            return
        pos_f = [f for f in frets if f > 0]
        if family != "single_bass":
            if not pos_f or max(pos_f) - min(pos_f) > 4:
                return
        key = tuple(frets)
        if root_pc_override is not None:
            root_pc = int(root_pc_override) % 12
        else:
            f_root = frets[root_s]
            if f_root < 0:
                return
            root_pc = (OPEN_MIDI[root_s] + f_root) % 12
        sounding = [(s, OPEN_MIDI[s] + frets[s]) for s in range(6) if frets[s] >= 0]
        if not sounding:
            return
        _, bass_midi = min(sounding, key=lambda x: x[1])
        bass_pc = bass_midi % 12
        if custom_name is not None:
            name = custom_name
        else:
            name = NOTE_NAMES[root_pc] + quality
            if bass_pc != root_pc and quality not in ("dim7", "bass"):
                name += "/" + NOTE_NAMES[bass_pc]
        fg_copy = list(fingers)
        if key not in grips:
            grips[key] = {
                "frets": list(frets),
                "fingers": fg_copy,
                "fingerings": [fg_copy],
                "name": name,
                "quality": quality,
                "root_pc": root_pc,
                "family": family,
                "prior": float(prior),
                "midi": [m for _, m in sounding],
                "pcs": {(m % 12) for _, m in sounding},
                "bass_midi": bass_midi,
            }
        else:
            if fg_copy not in grips[key]["fingerings"]:
                grips[key]["fingerings"].append(fg_copy)
            # Preserve existing canonical name unless new entry explicitly raises prior among non-seed grips
            if prior > grips[key]["prior"] and grips[key]["family"] == family:
                grips[key]["fingers"] = fg_copy
                grips[key]["prior"] = float(prior)

    def add_transposed(offsets, fingers, root_s, quality, family, prior, r, root_pc_override=None):
        frets = []
        for off in offsets:
            if off is None or off == -99:
                frets.append(-1)
            else:
                f = r + off
                if f < 1 or f > 16:
                    return
                frets.append(f)
        rpc = None
        if root_pc_override is not None:
            rpc = root_pc_override(r) if callable(root_pc_override) else root_pc_override
        add_grip(frets, fingers, root_s, quality, family, prior, root_pc_override=rpc)

    # 2. Rule A — Open-position muted high-e (s=5 -> -1)
    for g in list(grips.values()):
        if g["family"].startswith("open") and g["frets"][5] >= 0:
            fr2 = list(g["frets"])
            fr2[5] = -1
            if sum(1 for f in fr2 if f >= 0) < 3:
                continue
            pcs2 = {(OPEN_MIDI[s] + f) % 12 for s, f in enumerate(fr2) if f >= 0}
            if pcs2 != g["pcs"]:
                # Allow dropping the 5th in a 4-note chord if >= 3 PCs and root+3rd remain
                if len(pcs2) < 3:
                    continue
                ivs2 = {(p - g["root_pc"]) % 12 for p in pcs2}
                if 0 not in ivs2 or not ({3, 4} & ivs2):
                    continue
            for fg in g["fingerings"]:
                fg2 = list(fg)
                fg2[5] = None
                add_grip(fr2, fg2, 0, g["quality"], g["family"], prior=g["prior"] * 0.92,
                         root_pc_override=g["root_pc"], custom_name=g["name"])

    # 3. Rule B — Single-note walking bass runs on strings 6 & 5 (frets 0..12) and string 4 (frets 0..7)
    for s in (0, 1, 2):
        max_f = 13 if s in (0, 1) else 8
        for f in range(0, max_f):
            fr = [-1] * 6
            fr[s] = f
            pc = (OPEN_MIDI[s] + f) % 12
            nm = f"{NOTE_NAMES[pc]} (bass)"
            if f == 0:
                fgs = [[None] * 6]
            elif s == 0:
                fgs = [[fk if i == 0 else None for i in range(6)] for fk in ("T", "1", "2", "3")]
            elif s == 1:
                fgs = [[fk if i == 1 else None for i in range(6)] for fk in ("1", "2", "3", "4")]
            else:
                fgs = [[fk if i == 2 else None for i in range(6)] for fk in ("1", "2", "3", "4")]
            for fg in fgs:
                add_grip(fr, fg, s, "bass", "single_bass", prior=0.08, root_pc_override=pc, custom_name=nm)

    # 4. Rule C — Movable E6-root, A5-root, line-cliche, inversion & muted-interior subsets
    # Each E6 template: (offsets_6, thumb_fg, barre_fg, quality, base_prior)
    E6_TEMPLATES = [
        ([0, 2, 2, 1, 0, None],   ["T", "3", "4", "2", "1", None], ["1", "3", "4", "2", "1", None], "",        0.22),
        ([0, 2, 1, 1, 0, None],   ["T", "4", "2", "3", "1", None], ["1", "4", "2", "3", "1", None], "maj7",    0.18),
        ([0, 2, None, 1, 2, None],["T", "3", None,"2", "4", None], None,                           "6",       0.20),
        ([0, 2, 2, 1, 2, None],   ["T", "3", "4", "2", "4", None], ["1", "3", "3", "2", "4", None],"6",       0.19),
        ([0, 2, 2, 0, 0, None],   ["T", "3", "4", "1", "1", None], ["1", "3", "4", "1", "1", None], "m",       0.22),
        ([0, 2, 1, 0, 0, None],   ["T", "4", "3", "1", "2", None], ["1", "4", "3", "1", "1", None], "m(maj7)", 0.16),
        ([0, 2, 0, 0, 0, None],   ["T", "3", "1", "1", "1", None], ["1", "3", "1", "1", "1", None], "m7",      0.22),
        ([0, 2, -1, 0, 0, None],  ["T", "4", "1", "2", "3", None], None,                           "m6",      0.16),
        ([0, None, -1, 0, 0, None],["T", None,"1", "2", "3", None],["2", None,"1", "3", "4", None], "m6",      0.20),
        ([0, 2, 0, 1, 0, None],   ["T", "3", "1", "2", "1", None], ["1", "3", "1", "2", "1", None], "7",       0.22),
        ([0, None, 0, 1, 2, None],["T", None,"1", "2", "4", None], ["1", None,"2", "3", "4", None], "13",      0.20),
    ]

    for r in range(1, 15):
        for off, fg_t, fg_b, q, pr in E6_TEMPLATES:
            fgs = []
            if fg_t is not None:
                fgs.append((fg_t, "e_rule_t"))
            if fg_b is not None:
                fgs.append((fg_b, "e_rule_b"))

            def _emit_variant(offs_v, fam_v, pr_v):
                for fg_base, fam_tag in fgs:
                    fg_v = [fg_base[s] if offs_v[s] is not None else None for s in range(6)]
                    add_transposed(offs_v, fg_v, 0, q, fam_v if fam_v else fam_tag, pr_v, r)

            # Full template (e.g. 5-7-6-6-5-x, 5-7-x-6-7-x)
            _emit_variant(off, None, pr)

            # Muted D4 (strings 6-5-3-2, e.g. 5-7-x-6-5-x, 6-8-x-7-6-x, 1-3-x-2-1-x)
            if off[1] is not None and off[2] is not None and off[3] is not None and off[4] is not None:
                ov = [off[0], off[1], None, off[3], off[4], None]
                _emit_variant(ov, "e_rule_muteD", pr * 0.94)

            # Muted B2 (lower 4 strings 6-5-4-3, e.g. 8-10-10-8-x-x, 8-10-9-8-x-x)
            if off[1] is not None and off[2] is not None and off[3] is not None:
                ov = [off[0], off[1], off[2], off[3], None, None]
                _emit_variant(ov, "e_rule_low4", pr * 0.92)

            # Muted A5 (strings 6-4-3-2)
            if off[2] is not None and off[3] is not None and off[4] is not None:
                ov = [off[0], None, off[2], off[3], off[4], None]
                _emit_variant(ov, "e_rule_muteA", pr * 0.96)

            # 3-string 6-4-3 shell (mute A5 & B2) when >= 3 PCs remain
            if off[2] is not None and off[3] is not None:
                ov = [off[0], None, off[2], off[3], None, None]
                if len({(OPEN_MIDI[s] + ov[s]) % 12 for s in (0, 2, 3)}) >= 3:
                    _emit_variant(ov, "e_shell", pr * 0.90)

            # 3-string 6-5-4 shell (mute G3 & B2, e.g. 7-9-7-x-x-x) when D4 adds 6th/7th (>= 3 PCs)
            if off[1] is not None and off[2] is not None:
                ov = [off[0], off[1], off[2], None, None, None]
                if len({(OPEN_MIDI[s] + ov[s]) % 12 for s in (0, 1, 2)}) >= 3:
                    _emit_variant(ov, "e_rule_low3", pr * 0.86)

        # Movable E6-bass inversions
        # maj/3 on 6-4-3 (e.g. 10-x-8-10-x-x = Bb/D) & 6-4-3-2
        add_transposed([0, None, -2, 0, None, None], ["2", None, "1", "3", None, None], 2, "", "slash_inv", 0.14, r)
        add_transposed([0, None, -2, 0, None, None], ["T", None, "1", "3", None, None], 2, "", "slash_inv", 0.14, r)
        add_transposed([0, None, -2, 0, -1, None],   ["3", None, "1", "4", "2", None],  2, "7", "slash_7_3", 0.16, r)
        add_transposed([0, None, -2, 0, -1, None],   ["T", None, "1", "3", "2", None],  2, "7", "slash_7_3", 0.16, r)

        # 7/5 on 6-4-3-2 (e.g. 7-x-6-7-5-x = E7/B) & 6-4-3 shell (also dim7)
        add_transposed([0, None, -1, 0, -2, None], ["3", None, "2", "4", "1", None], 0, "7", "slash_7_5", 0.18, r,
                       root_pc_override=lambda rr: (OPEN_MIDI[0] + rr + 5) % 12)
        add_transposed([0, None, -1, 0, -2, None], ["T", None, "2", "3", "1", None], 0, "7", "slash_7_5", 0.18, r,
                       root_pc_override=lambda rr: (OPEN_MIDI[0] + rr + 5) % 12)
        add_transposed([0, None, -1, 0, None, None], ["T", None, "1", "2", None, None], 0, "dim7", "dim_th3", 0.14, r)
        add_transposed([0, None, -1, 0, None, None], ["2", None, "1", "3", None, None], 0, "dim7", "dim_th3", 0.12, r)

        # Movable A5-root line-cliches, inversions & natural 3-string subsets
        # C-form major [-1, 3, 2, 0, 1, None] + mute D4 (x-6-x-3-4-x = Eb) + lower 3-string
        add_transposed([None, 3, 2, 0, 1, None],    [None, "4", "3", "1", "2", None], 1, "", "c_form", 0.22, r)
        add_transposed([None, 3, None, 0, 1, None], [None, "4", None, "1", "2", None], 1, "", "c_rule_muteD", 0.12, r)
        add_transposed([None, 3, 2, 0, None, None], [None, "3", "2", "1", None, None], 1, "", "c_rule_low3", 0.14, r)

        # A-form minor line cliche (m, m(maj7), m7, m6) + lower 3-string 5-4-3 subsets
        A_MIN_TEMPLATES = [
            ([None, 0, 2, 2, 1, None],  [None, "1", "3", "4", "2", None], "m",       0.20),
            ([None, 0, 2, 1, 1, None],  [None, "1", "4", "2", "3", None], "m(maj7)", 0.14),
            ([None, 0, 2, 0, 1, None],  [None, "1", "3", "1", "2", None], "m7",      0.22),
            ([None, 0, 2, -1, 1, None], [None, "2", "4", "1", "3", None], "m6",      0.16),
        ]
        for off_a, fg_a, q_a, pr_a in A_MIN_TEMPLATES:
            add_transposed(off_a, fg_a, 1, q_a, "a_form_lc", pr_a, r)
            ov_a3 = [None, off_a[1], off_a[2], off_a[3], None, None]
            if len({(OPEN_MIDI[s] + ov_a3[s]) % 12 for s in (1, 2, 3)}) >= 3:
                fg_a3 = [fg_a[s] if ov_a3[s] is not None else None for s in range(6)]
                add_transposed(ov_a3, fg_a3, 1, q_a, "a_rule_low3", pr_a * 0.88, r)

        # A5 7/b7 (3rd inv dom7, e.g. x-3-4-2-3-x & x-3-4-2-x-x = D7/C)
        add_transposed([None, 1, 2, 0, 1, None],    [None, "2", "4", "1", "3", None],  4, "7", "slash_7_7", 0.16, r,
                       root_pc_override=lambda rr: (OPEN_MIDI[1] + rr + 3) % 12)
        add_transposed([None, 1, 2, 0, None, None], [None, "2", "3", "1", None, None], 3, "7", "slash_7_7_low3", 0.14, r,
                       root_pc_override=lambda rr: (OPEN_MIDI[1] + rr + 3) % 12)

        # A5 7/5 shell (e.g. x-2-x-1-3-x = E7/B, x-3-x-2-4-x = F7/C)
        add_transposed([None, 1, None, 0, 2, None], [None, "2", None, "1", "4", None], 1, "7", "slash_7_5_a5", 0.16, r,
                       root_pc_override=lambda rr: (OPEN_MIDI[1] + rr + 6) % 12)

        # A5 maj/3 (1st inv major, e.g. x-4-2-2-2-x = A/C#) + 3-string x-4-2-2-x-x + D-G-B triad x-x-2-2-2-x (A/E)
        add_transposed([None, 2, 0, 0, 0, None],    [None, "3", "1", "1", "1", None],  3, "", "slash_inv", 0.18, r)
        add_transposed([None, 2, 0, 0, None, None], [None, "3", "1", "1", None, None], 3, "", "slash_inv_low3", 0.12, r)
        add_transposed([None, None, 0, 0, 0, None], [None, None, "1", "1", "1", None], 3, "", "dgb_triad", 0.14, r)

    out = list(grips.values())
    for g in out:
        q = g["quality"]
        fam = g["family"]
        ivs = {(m - g["root_pc"]) % 12 for m in g["midi"]}
        exp = EXPECTED_IVS[q]
        if fam == "single_bass":
            ok = (len(g["midi"]) == 1 and ivs == {0})
        elif fam == "tenth":
            ok = ivs == ({0, 4} if q == "" else {0, 3})
        elif fam == "c_rule_muteD":
            ok = ivs == {0, 7}
        elif fam == "slash_7_3_rl":
            ok = ivs == {4, 7, 10}
        elif fam in ("slash_7_7_low3", "slash_7_5_a5"):
            # Rootless dominant 7th shell: 3, 5, b7 (e.g. x-2-x-1-3-x = E7/B)
            ok = ivs == {4, 7, 10}
        elif q in ("7", "maj7", "m7", "m(maj7)", "6", "m6"):
            ok = ivs.issubset(exp) and ((exp - {7}).issubset(ivs) or (fam in ("e_rule_low3", "a_rule_low3") and len(ivs) >= 3))
        elif q == "13":
            ok = ivs.issubset(exp | {2, 7}) and exp.issubset(ivs)
        elif q in ("9", "m9", "maj9", "7b9", "7#9", "6/9", "m6/9"):
            ok = ivs.issubset(exp | {7}) and exp.issubset(ivs)
        elif q in ("7#5", "7b5", "aug"):
            ok = ivs == exp
        elif q == "dim7":
            ok = ivs.issubset(exp) and len(ivs) >= 3
        else:
            ok = ivs == exp
        assert ok, f"Invalid chord formula {g['name']} {g['frets']} fam={fam} ivs={sorted(ivs)}"
    return out


if __name__ == "__main__":
    lib = build_hand_rule_grip_library()
    by_tab = {"-".join("x" if x < 0 else str(x) for x in g["frets"]): g for g in lib}
    fams = {}
    for g in lib:
        fams[g["family"]] = fams.get(g["family"], 0) + 1
    print(f"Total unique grips: {len(lib)}")
    print("By family:", dict(sorted(fams.items(), key=lambda kv: -kv[1])))

    gt_path = os.path.join(HERE, "golden_test_set.json")
    if os.path.exists(gt_path):
        gt = json.load(open(gt_path, "r", encoding="utf-8"))
        beats = gt["beats"]
        covered = [b for b in beats if b["tab"] in by_tab]
        missed = [b for b in beats if b["tab"] not in by_tab]
        print(f"Held-out coverage on golden_test_set.json: {len(covered)}/{len(beats)} ({len(covered)/len(beats):.1%})")
        for b in missed:
            print("  STILL MISSING:", b["id"], b["tab"], b["note_names"])
