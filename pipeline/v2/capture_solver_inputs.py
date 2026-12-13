#!/usr/bin/env python3
"""Capture every input the sequence solver sees (vision skeletons, audio, motion, key, fiddle
skeleton bias) for all 4 Peerie Willie clips into one pickle, so grip-library experiments can be
replayed offline in seconds without WiLoR / video decoding.

Usage:  python3 pipeline/v2/capture_solver_inputs.py   (afterwards: git checkout data/voicings)
Output: pipeline/v2/solver_inputs_cache.pkl
"""
import os
import pickle
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poc_grip_solver_sk1 as P  # noqa: E402

OUT = os.path.join(HERE, "solver_inputs_cache.pkl")
_orig = P.solve_sequence
CAPS = []


def _capturing(grips, beat_frames, aud, **kw):
    if kw.get("aud_weight", 1.40) > 0.0 and aud is not None:
        sfns = kw.get("skeleton_bias_fns")
        sk_tab = None
        if sfns is not None:
            sk_tab = []
            for fn in sfns:
                if fn is None:
                    sk_tab.append(None)
                else:
                    sk_tab.append({(tuple(g["frets"]), g["name"]): float(fn(g)) for g in grips})
        CAPS.append({
            "beat_frames": beat_frames,
            "aud": {bf[1]: aud[bf[1]] for bf in beat_frames},
            "key_pc": kw.get("key_pc", 9),
            "is_minor": kw.get("is_minor", False),
            "key_specs": kw.get("key_specs"),
            "pair_motion": kw.get("pair_motion"),
            "inter_motion": kw.get("inter_motion"),
            "skel_tab": sk_tab,
            "script": os.environ.get("CAP_TAG", "?"),
        })
        print(f"[capture] {os.environ.get('CAP_TAG')} call #{len(CAPS)}: {len(beat_frames)} beats", flush=True)
    return _orig(grips, beat_frames, aud, **kw)


P.solve_sequence = _capturing

for tag, script, argv in [
    ("sk1", "solve_full_sk1.py", []),
    ("sk2tom", "solve_sk2_and_tom.py", ["--target", "both"]),
]:
    os.environ["CAP_TAG"] = tag
    sys.argv = [script] + argv
    runpy.run_path(os.path.join(HERE, script), run_name="__main__")

with open(OUT, "wb") as f:
    pickle.dump(CAPS, f)
print(f"Saved {len(CAPS)} captured solver calls -> {OUT}")
