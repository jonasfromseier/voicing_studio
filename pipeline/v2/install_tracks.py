"""Install ECC per-frame tracks + hand tags into data/recordings.js.
Each hdClip gets: p (per native video frame), fps (native), step=1, hand=<tag>.  Skips tags whose final json is missing."""
import os

import json, re, os, sys
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
fn = REPO + "/data/recordings.js"
src = open(fn).read()
m = re.match(r"(\s*window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$", src, re.S)
recs = json.loads(m.group(2))
MAP = {"tom1": (0, 0), "tom2": (0, 1), "sk1": (1, 0), "sk2": (1, 1), "tj": (2, 0),
       "r1a": (3, 0), "r1b": (3, 1), "r2": (3, 2), "jig": (4, 0)}
for tag, (ri, ci) in MAP.items():
    j = f"/tmp/sam/{tag}_v3.json"
    assert os.path.exists(j), f"missing {j}"
    E = json.load(open(j)); clip = recs[ri]["hdClips"][ci]
    clip["p"] = E["p"]; clip["fps"] = E["fps"]; clip["step"] = 1; clip["hand"] = tag
    print(tag, clip["src"], len(E["p"]), E["fps"], "accepted", sum(E["acc"]))
open(fn, "w").write(m.group(1) + json.dumps(recs, separators=(",", ":")) + m.group(3))
print(os.path.getsize(fn) // 1024, "KB")
