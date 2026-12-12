"""Patch ONLY margaret_robertson_set1 measures & bpm in data/recordings.js using fixed detect_boom_chik_measures."""
import os

import json
import sys
from pathlib import Path

REPO = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
MEDIA = REPO / "media"
sys.path.insert(0, str(REPO / "pipeline"))

from build_all_practice_studio import detect_boom_chik_measures


def main():
    secs = [(1.65, 78.65, 103.0), (78.60, 144.20, 120.0), (144.00, 184.5, 104.0)]
    measures, bpm, dur, _ = detect_boom_chik_measures(
        MEDIA / "margaret1_guitar.mp3", start_bpm=105.0, sections=secs
    )

    max_bar_dur = max(m["end"] - m["start"] for m in measures)
    min_bar_dur = min(m["end"] - m["start"] for m in measures)
    max_beat_gap = max(b["end"] - b["t"] for m in measures for b in m["beats"])
    min_inter_gap = min(measures[i + 1]["start"] - measures[i]["end"] for i in range(len(measures) - 1))

    print(
        f"Detected margaret1: {len(measures)} bars, bpm={bpm}, dur={dur}s, "
        f"bar_dur=[{min_bar_dur:.3f}..{max_bar_dur:.3f}]s, "
        f"max_beat_gap={max_beat_gap:.3f}s, min_inter_gap={min_inter_gap:.4f}s"
    )

    assert len(measures) == 84, f"Expected 84 measures, got {len(measures)}"
    assert max_bar_dur <= 2.70, f"max_bar_dur={max_bar_dur:.3f}s > 2.70s"
    assert max_beat_gap <= 0.45, f"max_beat_gap={max_beat_gap:.3f}s > 0.45s"
    assert min_inter_gap >= -0.001, f"min_inter_gap={min_inter_gap:.4f}s < -0.001s"

    m1 = next(m for m in measures if m["num"] == 1)
    m26 = next(m for m in measures if m["num"] == 26)
    m29 = next(m for m in measures if m["num"] == 29)
    m34 = next(m for m in measures if m["num"] == 34)
    m54 = next(m for m in measures if m["num"] == 54)

    print(f"  M1:  {m1['start']:.3f}..{m1['end']:.3f} dur={m1['end']-m1['start']:.3f}s nbeats={len(m1['beats'])}")
    print(f"  M26: {m26['start']:.3f}..{m26['end']:.3f} dur={m26['end']-m26['start']:.3f}s nbeats={len(m26['beats'])}")
    print(f"  M29: {m29['start']:.3f}..{m29['end']:.3f} dur={m29['end']-m29['start']:.3f}s nbeats={len(m29['beats'])}")
    print(f"  M34: {m34['start']:.3f}..{m34['end']:.3f} dur={m34['end']-m34['start']:.3f}s nbeats={len(m34['beats'])}")
    print(f"  M54: {m54['start']:.3f}..{m54['end']:.3f} dur={m54['end']-m54['start']:.3f}s nbeats={len(m54['beats'])}")

    assert abs(m1["start"] - 1.707) < 0.08, f"Unexpected M1 start: {m1['start']}"
    assert abs(m26["start"] - 61.672) < 0.05 and abs(m26["end"] - 63.948) < 0.05, f"Unexpected M26 bounds: {m26}"
    assert 2.1 <= (m26["end"] - m26["start"]) <= 2.5 and len(m26["beats"]) == 8
    assert 1.8 <= (m54["end"] - m54["start"]) <= 2.3 and len(m54["beats"]) == 8
    assert abs(m29["start"] - 68.580) < 0.05, f"Unexpected M29 start: {m29['start']}"
    assert abs(m34["start"] - 78.692) < 0.05, f"Unexpected M34 start: {m34['start']}"

    rec_js_path = REPO / "data/recordings.js"
    raw = rec_js_path.read_text(encoding="utf-8")
    prefix = "window.__PRACTICE_RECORDINGS__ = "
    assert raw.startswith(prefix), "Unexpected recordings.js header"
    data = json.loads(raw[raw.index("[") : raw.rindex("]") + 1])

    updated = False
    for rec in data:
        if rec.get("id") == "margaret_robertson_set1":
            rec["measures"] = measures
            rec["bpm"] = bpm
            updated = True
            break
    assert updated, "margaret_robertson_set1 not found in recordings.js"

    out_text = prefix + json.dumps(data, separators=(",", ":")) + ";\n"
    rec_js_path.write_text(out_text, encoding="utf-8")
    print(f"Patched {rec_js_path} successfully ({len(out_text)} bytes).")


if __name__ == "__main__":
    main()
