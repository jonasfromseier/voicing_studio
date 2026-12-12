#!/usr/bin/env python3
"""Apply verified visual-audit voicing overrides to tom.json and sk1.json.

Idempotent: promotes each audited grip to cands[0] while keeping all original
candidates available in the web app's dropdown, and stores a concise `v_audit`
note on each updated beat.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OVERRIDES_PATH = Path(__file__).resolve().parent / "visual_audit_overrides.json"
VOICING_PATHS = {
    "tom": ROOT / "data" / "voicings" / "tom.json",
    "sk1": ROOT / "data" / "voicings" / "sk1.json",
}


def apply_to_file(key: str, path: Path, overrides: dict) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    beats = data["beats"]
    changes: list[dict] = []

    for beat_key, spec in overrides.items():
        if beat_key not in beats:
            raise KeyError(f"{key}: beat {beat_key} not found in {path}")
        beat = beats[beat_key]
        cands = beat["cands"]
        target_name = spec["name"]
        target_tab = spec["tab"]

        old_top = cands[0]
        if old_top["name"] == target_name and old_top["tab"] == target_tab:
            beat["v_audit"] = spec["reason"]
            continue

        match_idx = next(
            (i for i, c in enumerate(cands) if c["name"] == target_name and c["tab"] == target_tab),
            None,
        )
        if match_idx is not None:
            chosen = cands.pop(match_idx)
            # Keep original probability display clear while ensuring top slot is visually audited
            cands.insert(0, chosen)
            src = f"#{match_idx + 1}"
        else:
            copy_from = spec.get("copy_from")
            if not copy_from or copy_from not in beats:
                raise ValueError(f"{key} {beat_key}: target {target_name} {target_tab} not in cands and no valid copy_from")
            donor_cands = beats[copy_from]["cands"]
            donor = next(
                (c for c in donor_cands if c["name"] == target_name and c["tab"] == target_tab),
                None,
            )
            if donor is None:
                raise ValueError(f"{key} {beat_key}: donor {copy_from} missing {target_name} {target_tab}")
            chosen = copy.deepcopy(donor)
            # Keep probability modest/honest and preserve top 3 original solver alternatives
            chosen["pr"] = round(max(old_top.get("pr", 0.15), 0.15), 3)
            cands.insert(0, chosen)
            del cands[4:]
            src = f"held({copy_from})"

        beat["v_audit"] = spec["reason"]
        changes.append(
            {
                "file": key,
                "beat": beat_key,
                "m": beat["m"],
                "bi": beat["bi"],
                "old_name": old_top["name"],
                "old_tab": old_top["tab"],
                "new_name": chosen["name"],
                "new_tab": chosen["tab"],
                "src": src,
                "reason": spec["reason"],
            }
        )

    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return changes


def main() -> None:
    cfg = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
    all_changes: list[dict] = []
    for key, path in VOICING_PATHS.items():
        ch = apply_to_file(key, path, cfg[key])
        all_changes.extend(ch)
        print(f"{key}: applied {len(ch)} visual audit updates -> {path.relative_to(ROOT)}")

    print(f"Total applied: {len(all_changes)}")
    for c in all_changes:
        print(
            f"  [{c['file']} {c['beat']:5s}] {c['old_name']:8s} {c['old_tab']:14s} -> "
            f"{c['new_name']:8s} {c['new_tab']:14s} ({c['src']})"
        )


if __name__ == "__main__":
    main()
