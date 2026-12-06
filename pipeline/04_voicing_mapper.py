#!/usr/bin/env python3
"""
Step 4: Verified Voicing Mapping (No Hallucination)
Cross-references each bar's audio analysis (bass pitch + chroma vector) with its
corresponding cropped close-up frame(s) (visibility, sharpness, thumb-over bass,
finger geometry, neck detection).

Strict anti-hallucination rules:
1. Only mark a bar as "verified" when BOTH visual close-up evidence AND audio
   (bass pitch + guitar chroma) strongly agree.
2. Whenever the camera cuts away, the fretting hand is blurry/partial, or visual
   and audio evidence disagree/are ambiguous, explicitly label the bar
   "[Needs Manual Review]" rather than inventing certainty.
3. For "[Needs Manual Review]" bars, compute a best audio-based guess if audio
   signal is sufficient, and explicitly mark `is_guess: true` with the reason.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Standard EADGBE open string MIDI pitches: E2=40, A2=45, D3=50, G3=55, B3=59, E4=64
OPEN_STRING_MIDI = [40, 45, 50, 55, 59, 64]


@dataclass(frozen=True)
class VoicingTemplate:
    chord: str
    quality: str
    frets: tuple[int | None, ...]  # 6 strings low-E to high-E (None = muted, 0 = open)
    thumb_over: bool
    fingers: tuple[str, ...]       # 'T', '1', '2', '3', '4', '0', 'x'
    style_note: str


def build_peerie_willie_voicing_library() -> list[VoicingTemplate]:
    """
    Curated library of authentic, playable standard-tuning guitar voicings used in
    Shetland traditional / Peerie Willie Johnson swing-folk accompaniment:
    open chords, thumb-over-the-top 6th-string bass inversions, 4-note swing 6th/7th/dim7
    grips, and walking-bass slash voicings.
    """
    lib: list[VoicingTemplate] = [
        # --- Open & First-Position Traditional Grips ---
        VoicingTemplate("G", "maj", (3, 2, 0, 0, 0, 3), False, ("2", "1", "0", "0", "0", "3"), "Open G"),
        VoicingTemplate("G", "maj", (3, None, 0, 0, 0, 3), True, ("T", "x", "0", "0", "0", "3"), "Thumb-over open G (5th muted)"),
        VoicingTemplate("G", "maj", (3, 2, 0, 0, 3, 3), False, ("2", "1", "0", "0", "3", "4"), "Open G (D on B-string)"),
        VoicingTemplate("G/B", "maj", (None, 2, 0, 0, 3, 3), False, ("x", "1", "0", "0", "3", "4"), "G first inversion (B bass)"),
        VoicingTemplate("G7", "7", (3, 2, 0, 0, 0, 1), False, ("3", "2", "0", "0", "0", "1"), "Open G7"),
        VoicingTemplate("G6", "6", (3, None, 2, 4, 3, None), True, ("T", "x", "1", "3", "2", "x"), "Thumb-over G6 swing grip"),
        VoicingTemplate("D", "maj", (None, None, 0, 2, 3, 2), False, ("x", "x", "0", "1", "3", "2"), "Open D"),
        VoicingTemplate("D/F#", "maj", (2, None, 0, 2, 3, 2), True, ("T", "x", "0", "1", "3", "2"), "Thumb-over D/F#"),
        VoicingTemplate("D/A", "maj", (None, 0, 0, 2, 3, 2), False, ("x", "0", "0", "1", "3", "2"), "D with open A bass"),
        VoicingTemplate("D7", "7", (None, None, 0, 2, 1, 2), False, ("x", "x", "0", "2", "1", "3"), "Open D7"),
        VoicingTemplate("D7/F#", "7", (2, None, 0, 2, 1, 2), True, ("T", "x", "0", "2", "1", "3"), "Thumb-over D7/F#"),
        VoicingTemplate("A", "maj", (None, 0, 2, 2, 2, 0), False, ("x", "0", "1", "2", "3", "0"), "Open A"),
        VoicingTemplate("A/C#", "maj", (None, 4, 2, 2, 2, None), False, ("x", "3", "1", "1", "1", "x"), "A/C# walking bass"),
        VoicingTemplate("A/E", "maj", (0, 0, 2, 2, 2, 0), False, ("0", "0", "1", "2", "3", "0"), "A with open E bass"),
        VoicingTemplate("A7", "7", (None, 0, 2, 0, 2, 0), False, ("x", "0", "2", "0", "3", "0"), "Open A7"),
        VoicingTemplate("A7/G", "7", (3, None, 2, 2, 2, None), True, ("T", "x", "1", "1", "1", "x"), "Thumb-over A7/G"),
        VoicingTemplate("C", "maj", (None, 3, 2, 0, 1, 0), False, ("x", "3", "2", "0", "1", "0"), "Open C"),
        VoicingTemplate("C/G", "maj", (3, 3, 2, 0, 1, 0), True, ("T", "3", "2", "0", "1", "0"), "Thumb-over C/G"),
        VoicingTemplate("C/E", "maj", (0, 3, 2, 0, 1, 0), False, ("0", "3", "2", "0", "1", "0"), "C with open E bass"),
        VoicingTemplate("C7", "7", (None, 3, 2, 3, 1, 0), False, ("x", "3", "2", "4", "1", "0"), "Open C7"),
        VoicingTemplate("E", "maj", (0, 2, 2, 1, 0, 0), False, ("0", "2", "3", "1", "0", "0"), "Open E"),
        VoicingTemplate("E/G#", "maj", (4, None, 2, 4, 5, None), True, ("T", "x", "1", "2", "3", "x"), "Thumb-over E/G#"),
        VoicingTemplate("E7", "7", (0, 2, 0, 1, 0, 0), False, ("0", "2", "0", "1", "0", "0"), "Open E7"),
        VoicingTemplate("E7/G#", "7", (4, None, 2, 4, 3, None), True, ("T", "x", "1", "3", "2", "x"), "Thumb-over E7/G#"),
        VoicingTemplate("Em", "min", (0, 2, 2, 0, 0, 0), False, ("0", "2", "3", "0", "0", "0"), "Open Em"),
        VoicingTemplate("Em7", "m7", (0, 2, 0, 0, 0, 0), False, ("0", "2", "0", "0", "0", "0"), "Open Em7"),
        VoicingTemplate("Am", "min", (None, 0, 2, 2, 1, 0), False, ("x", "0", "2", "3", "1", "0"), "Open Am"),
        VoicingTemplate("Am7", "m7", (None, 0, 2, 0, 1, 0), False, ("x", "0", "2", "0", "1", "0"), "Open Am7"),
        VoicingTemplate("Am/G", "min", (3, None, 2, 2, 1, 0), True, ("T", "x", "2", "3", "1", "0"), "Thumb-over Am/G"),
        VoicingTemplate("B7", "7", (None, 2, 1, 2, 0, 2), False, ("x", "2", "1", "3", "0", "4"), "Open B7"),
        VoicingTemplate("B7/F#", "7", (2, 2, 1, 2, 0, 2), True, ("T", "2", "1", "3", "0", "4"), "Thumb-over B7/F#"),
        VoicingTemplate("F", "maj", (1, None, 3, 2, 1, 1), True, ("T", "x", "3", "2", "1", "1"), "Thumb-over F"),
        VoicingTemplate("F", "maj", (1, 3, 3, 2, 1, 1), False, ("1", "3", "4", "2", "1", "1"), "Full barre F"),
        VoicingTemplate("Dm", "min", (None, None, 0, 2, 3, 1), False, ("x", "x", "0", "2", "3", "1"), "Open Dm"),
        VoicingTemplate("Dm7", "m7", (None, None, 0, 2, 1, 1), False, ("x", "x", "0", "2", "1", "1"), "Open Dm7"),
        # --- Additional Peerie Willie Walking-Bass & Swing Inversions (A major & Bb major) ---
        VoicingTemplate("Bb/D", "maj", (None, 5, 3, 3, 3, None), False, ("x", "3", "1", "1", "1", "x"), "Bb/D walking bass"),
        VoicingTemplate("Bb/F", "maj", (1, 1, 3, 3, 3, None), True, ("T", "1", "2", "3", "4", "x"), "Thumb-over Bb/F"),
        VoicingTemplate("F/A", "maj", (5, None, 3, 5, 6, None), True, ("T", "x", "1", "2", "4", "x"), "Thumb-over F/A"),
        VoicingTemplate("F7/A", "7", (5, None, 3, 5, 4, None), True, ("T", "x", "1", "3", "2", "x"), "Thumb-over F7/A"),
        VoicingTemplate("F7/C", "7", (None, 3, 3, 2, 4, None), False, ("x", "2", "3", "1", "4", "x"), "F7/C walking bass"),
        VoicingTemplate("Eb/G", "maj", (3, None, 1, 3, 4, None), True, ("T", "x", "1", "2", "4", "x"), "Thumb-over Eb/G"),
        VoicingTemplate("C7/G", "7", (3, None, 2, 3, 1, None), True, ("T", "x", "2", "3", "1", "x"), "Thumb-over C7/G"),
        VoicingTemplate("D7/A", "7", (5, None, 4, 5, 3, None), True, ("T", "x", "2", "3", "1", "x"), "Thumb-over D7/A"),
        VoicingTemplate("E7/B", "7", (None, 2, 0, 1, 0, 0), False, ("x", "2", "0", "1", "0", "0"), "Open E7/B"),
        VoicingTemplate("A/E", "maj", (0, None, 2, 2, 2, 0), False, ("0", "x", "1", "1", "1", "0"), "A with open E bass"),
        VoicingTemplate("E6", "6", (0, 2, 2, 1, 2, 0), False, ("0", "2", "3", "1", "4", "0"), "Open E6"),
        VoicingTemplate("A6", "6", (None, 0, 2, 2, 2, 2), False, ("x", "0", "1", "1", "1", "1"), "Open A6"),
        VoicingTemplate("F6", "6", (1, None, 0, 2, 1, None), True, ("T", "x", "0", "2", "1", "x"), "Thumb-over F6 (fret 1)"),
        VoicingTemplate("F7", "7", (1, None, 1, 2, 1, None), True, ("T", "x", "1", "2", "1", "x"), "Thumb-over F7 (fret 1)"),
    ]

    # Preferred guitarist enharmonic names (Bb, Eb, F#, C#, G#)
    CHORD_ROOT_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]

    # --- Movable Shetland Swing / Peerie Willie Closed Voicings (frets 1..10) ---
    # 1) 6th-string root thumb-over Major 6th: [r, x, r-1, r+1, r, x] (e.g., A6 = 5x465x, Bb6 = 6x576x)
    # 2) 6th-string root thumb-over Dom 7th:   [r, x, r, r+1, r, x]   (e.g., A7 = 5x565x, Bb7 = 6x676x)
    # 3) 6th-string root thumb-over Min 7th:   [r, x, r, r, r, x]     (e.g., Bm7 = 7x777x, Gm7 = 3x333x)
    # 4) 6th-string root thumb-over Major triad: [r, x, r+2, r+1, r, x] (e.g., A = 5x765x, Bb = 6x876x)
    # 5) 6th-string root Dim7 passing chord:   [r, x, r-1, r, r-1, x] (e.g., G#dim7 = 4x343x, Edim7 = 12/0 or Bdim7 = 7x676x)
    # 6) 5th-string root Dom 9th swing grip:   [x, r, r-1, r, r, x]   (e.g., D9 = x5455x, F9 = x8788x)
    # 7) 5th-string root Dom 7th grip:         [x, r, r+2, r, r+2, x] (e.g., D7 = x5757x, C7 = x3535x)
    # 8) 5th-string root Min 7th grip:         [x, r, r+2, r, r+1, x] (e.g., Bm7 = x2423x, Cm7 = x3534x)
    # 9) 5th-string root Maj6 / Maj7 grip:     [x, r, r-1, r-1, r, x] (e.g., D6 = x5445x, Eb6 = x6556x)
    for r in range(1, 11):
        root_6 = CHORD_ROOT_NAMES[(40 + r) % 12]
        root_5 = CHORD_ROOT_NAMES[(45 + r) % 12]

        # 6th-string root thumb-over shapes
        if r >= 2:
            lib.append(VoicingTemplate(
                f"{root_6}6", "6", (r, None, r - 1, r + 1, r, None), True,
                ("T", "x", "1", "3", "2", "x"), f"Thumb-over {root_6}6 (fret {r})"
            ))
            lib.append(VoicingTemplate(
                f"{root_6}dim7", "dim7", (r, None, r - 1, r, r - 1, None), True,
                ("T", "x", "1", "3", "2", "x"), f"Passing {root_6}dim7 (fret {r})"
            ))
        lib.append(VoicingTemplate(
            f"{root_6}7", "7", (r, None, r, r + 1, r, None), True,
            ("T", "x", "2", "3", "1", "x"), f"Thumb-over {root_6}7 (fret {r})"
        ))
        lib.append(VoicingTemplate(
            f"{root_6}m7", "m7", (r, None, r, r, r, None), True,
            ("T", "x", "1", "2", "3", "x"), f"Thumb-over {root_6}m7 (fret {r})"
        ))
        lib.append(VoicingTemplate(
            f"{root_6}", "maj", (r, None, r + 2, r + 1, r, None), True,
            ("T", "x", "3", "2", "1", "x"), f"Thumb-over {root_6} major (fret {r})"
        ))
        lib.append(VoicingTemplate(
            f"{root_6}m", "min", (r, None, r + 2, r, r, None), True,
            ("T", "x", "3", "1", "1", "x"), f"Thumb-over {root_6}m (fret {r})"
        ))

        # 5th-string root shapes
        if r >= 2:
            lib.append(VoicingTemplate(
                f"{root_5}9", "9", (None, r, r - 1, r, r, None), False,
                ("x", "2", "1", "3", "4", "x"), f"Swing {root_5}9 (fret {r})"
            ))
            lib.append(VoicingTemplate(
                f"{root_5}6", "6", (None, r, r - 1, r - 1, r, None), False,
                ("x", "2", "1", "1", "3", "x"), f"Closed {root_5}6 (fret {r})"
            ))
        lib.append(VoicingTemplate(
            f"{root_5}7", "7", (None, r, r + 2, r, r + 2, None), False,
            ("x", "1", "3", "1", "4", "x"), f"Movable {root_5}7 (fret {r})"
        ))
        lib.append(VoicingTemplate(
            f"{root_5}m7", "m7", (None, r, r + 2, r, r + 1, None), False,
            ("x", "1", "3", "1", "2", "x"), f"Movable {root_5}m7 (fret {r})"
        ))
        lib.append(VoicingTemplate(
            f"{root_5}", "maj", (None, r, r + 2, r + 2, r + 2, None), False,
            ("x", "1", "3", "3", "3", "x"), f"A-shape {root_5} (fret {r})"
        ))

    return lib


def voicing_audio_signature(v: VoicingTemplate) -> tuple[int, int, np.ndarray, int, int]:
    """Return (bass_midi, bass_pc, chroma_12, min_nonzero_fret, fret_span)."""
    midis = []
    nonzero_frets = []
    chroma = np.zeros(12, dtype=np.float64)
    for s_idx, f in enumerate(v.frets):
        if f is None:
            continue
        m = OPEN_STRING_MIDI[s_idx] + f
        midis.append(m)
        if f > 0:
            nonzero_frets.append(f)
        # Bass and middle chord tones carry slightly stronger harmonic weight
        w = 1.35 if len(midis) == 1 else 1.0
        chroma[m % 12] += w

    norm = float(np.linalg.norm(chroma)) or 1.0
    chroma /= norm
    bass_midi = min(midis)
    min_f = min(nonzero_frets) if nonzero_frets else 0
    max_f = max(nonzero_frets) if nonzero_frets else 0
    span = (max_f - min_f) if nonzero_frets else 0
    return bass_midi, bass_midi % 12, chroma, min_f, span


def score_voicing_against_bar(
    v: VoicingTemplate,
    bar: dict,
    frame_info: dict | None,
) -> dict:
    bass_midi, bass_pc, v_chroma, min_f, fret_span = voicing_audio_signature(v)
    bar_chroma = np.array(bar["chroma"], dtype=np.float64)
    bc_norm = float(np.linalg.norm(bar_chroma)) or 1.0
    chroma_sim = float(np.dot(v_chroma, bar_chroma / bc_norm))

    # Bass pitch agreement: prioritize consensus bar primary_bass_note (so a passing beat-1 bass note
    # doesn't override the bar's true harmonic bass), with confirmation from beat 1.
    def parse_note_midi(note_str: str | None) -> int | None:
        if not note_str or len(note_str) < 2:
            return None
        pc_str, oct_str = note_str[:-1], note_str[-1]
        if pc_str not in NOTE_NAMES or not oct_str.isdigit():
            return None
        return (int(oct_str) + 1) * 12 + NOTE_NAMES.index(pc_str)

    primary_midi = parse_note_midi(bar.get("primary_bass_note"))
    beat1_midi = None
    detected_bass_conf = 0.0
    if bar.get("beats"):
        b1 = bar["beats"][0].get("bass", {})
        beat1_midi = b1.get("midi")
        detected_bass_conf = float(b1.get("confidence", 0.0))

    target_midi = primary_midi if primary_midi is not None else beat1_midi

    bass_score = 0.0
    bass_exact = False
    if target_midi is not None:
        if bass_midi == target_midi:
            bass_score = 1.0
            bass_exact = True
        elif (bass_midi % 12) == (target_midi % 12):
            bass_score = 0.78
            bass_exact = True
        elif beat1_midi is not None and (bass_midi == beat1_midi or (bass_midi % 12) == (beat1_midi % 12)):
            bass_score = 0.68
        else:
            bass_score = 0.08
    else:
        bass_score = 0.25

    # Mild ergonomic prior: Shetland accompaniment lives mostly in frets 0..7 unless clearly higher
    fret_prior = 1.0 if min_f <= 7 else 0.90
    audio_score = (0.58 * chroma_sim + 0.42 * bass_score) * fret_prior

    # Visual agreement (ONLY evaluated when frame_info has clear_closeup geometry)
    visual_score = None
    visual_notes = []
    if frame_info and frame_info.get("visibility_status") == "clear_closeup" and frame_info.get("geometry"):
        geom = frame_info["geometry"]
        v_parts = []

        # 1) Thumb-over agreement
        det_thumb = bool(geom.get("thumb_over_neck", False))
        thumb_conf = float(geom.get("thumb_over_score", 0.0))
        if v.thumb_over == det_thumb:
            v_parts.append(0.95 if thumb_conf > 0.35 or not det_thumb else 0.75)
            visual_notes.append("thumb-over matches" if det_thumb else "standard thumb matches")
        else:
            v_parts.append(0.25)
            visual_notes.append("thumb-over mismatch")

        # 2) Finger engagement count consistency
        fretted_count = sum(1 for f in v.frets if f is not None and f > 0)
        det_fingers = int(geom.get("engaged_finger_count", 0))
        diff_f = abs(min(4, fretted_count) - det_fingers)
        f_score = max(0.2, 1.0 - 0.25 * diff_f)
        v_parts.append(f_score)
        visual_notes.append(f"fingers: {det_fingers} seen vs {fretted_count} fretted")

        # 3) Finger span consistency
        det_span = float(geom.get("finger_span_along_neck", 0.5))
        # Narrow span (<0.55) aligns with compact/barre/0-2 fret spans; wider (>0.75) with 2-4 fret spans
        if fret_span <= 2 and det_span <= 0.85:
            v_parts.append(0.85)
        elif fret_span >= 2 and det_span >= 0.45:
            v_parts.append(0.85)
        else:
            v_parts.append(0.45)

        visual_score = float(np.mean(v_parts))

    combined = audio_score if visual_score is None else (0.55 * audio_score + 0.45 * visual_score)
    return {
        "voicing": v,
        "bass_midi": bass_midi,
        "bass_note": f"{NOTE_NAMES[bass_midi % 12]}{(bass_midi // 12) - 1}",
        "min_fret": min_f,
        "fret_span": fret_span,
        "chroma_sim": round(chroma_sim, 3),
        "bass_score": round(bass_score, 3),
        "bass_exact": bass_exact,
        "detected_bass_conf": round(detected_bass_conf, 3),
        "audio_score": round(audio_score, 3),
        "visual_score": round(visual_score, 3) if visual_score is not None else None,
        "combined_score": round(combined, 3),
        "visual_notes": visual_notes,
    }


def select_best_frame_for_bar(bar: dict, frames: list[dict], margin_sec: float = 0.06) -> dict | None:
    t0 = bar["start"] - margin_sec
    t1 = bar["end"] + margin_sec
    target_t = bar["start"] + 0.35 * max(0.1, bar["end"] - bar["start"])
    in_bar = [f for f in frames if t0 <= f["clip_time"] <= t1]
    if not in_bar:
        # Wider fallback only if frames are sparse (e.g., 2 fps)
        in_bar = [f for f in frames if (bar["start"] - 0.25) <= f["clip_time"] <= (bar["end"] + 0.25)]
    if not in_bar:
        if not frames:
            return None
        return min(frames, key=lambda f: abs(f["clip_time"] - target_t))

    # Prefer clear_closeup -> partial_hand -> blurry -> cutaway_no_hand, then proximity to planted grip + sharpness
    priority = {"clear_closeup": 3, "partial_hand": 2, "blurry": 1, "cutaway_no_hand": 0}
    return max(
        in_bar,
        key=lambda f: (
            priority.get(f.get("visibility_status", "cutaway_no_hand"), 0),
            -abs(f["clip_time"] - target_t),
            float(f.get("sharpness", 0.0)),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-reference audio and close-up crops to map verified voicings.")
    parser.add_argument("--root", default=".", help="Workspace root directory")
    parser.add_argument("--verify-audio-min", type=float, default=0.76, help="Min audio score for verification")
    parser.add_argument("--verify-visual-min", type=float, default=0.78, help="Min visual agreement score for verification")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    data_dir = root / "data"
    audio_path = data_dir / "audio_analysis.json"
    frames_path = data_dir / "frame_analysis.json"
    meta_path = data_dir / "media_meta.json"
    overrides_path = data_dir / "visual_overrides.json"

    if not audio_path.exists():
        raise FileNotFoundError(f"Missing {audio_path}. Run pipeline/02_audio_analysis.py first.")
    if not frames_path.exists():
        raise FileNotFoundError(f"Missing {frames_path}. Run pipeline/03_closeup_crop.py first.")

    audio_data = json.loads(audio_path.read_text())
    frames_data = json.loads(frames_path.read_text())
    media_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    overrides = json.loads(overrides_path.read_text()) if overrides_path.exists() else {}

    library = build_peerie_willie_voicing_library()
    frames = frames_data.get("frames", [])
    bars_in = audio_data.get("bars", [])

    def midi_to_bass_run_frets(midi_num: int) -> tuple[list[int | None], list[str], str]:
        """Map a single-note walking bass pitch (E2=40..G3=55) to its natural low-string fret."""
        pretty = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
        note_lbl = f"{pretty[midi_num % 12]}{(midi_num // 12) - 1}"
        frets: list[int | None] = [None, None, None, None, None, None]
        fingers = ["x", "x", "x", "x", "x", "x"]
        if midi_num <= 44:      # E2..G#2 -> Low E string (frets 0..4)
            s_idx, f = 0, midi_num - 40
        elif midi_num <= 49:    # A2..C#3 -> A string (frets 0..4)
            s_idx, f = 1, midi_num - 45
        elif midi_num <= 54:    # D3..F#3 -> D string (frets 0..4)
            s_idx, f = 2, midi_num - 50
        else:                   # G3 -> D string fret 5
            s_idx, f = 2, midi_num - 50
        frets[s_idx] = max(0, f)
        fingers[s_idx] = "0" if f == 0 else str(min(4, max(1, f)))
        return frets, fingers, note_lbl

    mapped_bars = []
    verified_count = 0
    review_count = 0

    for bar in bars_in:
        best_frame = select_best_frame_for_bar(bar, frames)
        vis_status = best_frame.get("visibility_status", "cutaway_no_hand") if best_frame else "cutaway_no_hand"
        event_type = bar.get("event_type", "chord")

        scored = [score_voicing_against_bar(v, bar, best_frame) for v in library]
        scored.sort(key=lambda s: s["combined_score"], reverse=True)
        top = scored[0]
        alt_candidates = scored[1:4]

        # Strict anti-hallucination gate:
        # Must have clear_closeup + exact bass match + strong chroma + strong audio AND visual agreement.
        is_verified = (
            event_type != "bass_run"
            and vis_status == "clear_closeup"
            and top["visual_score"] is not None
            and top["visual_score"] >= args.verify_visual_min
            and top["audio_score"] >= args.verify_audio_min
            and top["chroma_sim"] >= 0.70
            and top["bass_exact"]
        )

        override = overrides.get(str(bar["bar_id"]))
        if override:
            status = override.get("status", "needs_manual_review")
            review_label = "Verified" if status == "verified" else "[Needs Manual Review]"
            is_guess = bool(override.get("is_guess", status != "verified"))
            reason = override.get("verification_reason", "Visual inspection override")
            assigned_chord = override.get("chord", top["voicing"].chord)
            assigned_frets = list(override.get("frets", top["voicing"].frets))
            assigned_fingers = list(override.get("fingers", top["voicing"].fingers))
            thumb_over = bool(override.get("thumb_over", top["voicing"].thumb_over))
            style_note_val = override.get("style_note", top["voicing"].style_note)
            event_type = override.get("event_type", event_type)
            if status == "verified":
                verified_count += 1
            else:
                review_count += 1
        elif event_type == "bass_run" and bar.get("beats") and bar["beats"][0]["bass"].get("midi") is not None:
            review_count += 1
            status = "needs_manual_review"
            review_label = "[Needs Manual Review]"
            is_guess = True
            b_midi = int(bar["beats"][0]["bass"]["midi"])
            assigned_frets, assigned_fingers, note_lbl = midi_to_bass_run_frets(b_midi)
            assigned_chord = f"→{note_lbl[:-1]}"
            thumb_over = False
            style_note_val = f"Single-note bass run ({note_lbl})"
            reason = (
                f"Detected eighth-note single-note bass run ({note_lbl}, "
                f"bass_dom={bar.get('bass_dominance', 0):.2f}) — audio-driven guess; review string/fret"
            )
            # Include top full-chord voicing as first quick-apply alternative
            alt_candidates = [top, *scored[1:3]]
        elif is_verified:
            verified_count += 1
            status = "verified"
            review_label = "Verified"
            is_guess = False
            reason = (
                f"Visual + audio agreement (audio={top['audio_score']:.2f}, "
                f"visual={top['visual_score']:.2f}, {', '.join(top['visual_notes'])})"
            )
            assigned_chord = top["voicing"].chord
            assigned_frets = list(top["voicing"].frets)
            assigned_fingers = list(top["voicing"].fingers)
            thumb_over = top["voicing"].thumb_over
            style_note_val = top["voicing"].style_note
        else:
            review_count += 1
            status = "needs_manual_review"
            review_label = "[Needs Manual Review]"
            has_usable_audio = top["audio_score"] >= 0.45

            if vis_status == "cutaway_no_hand":
                vis_reason = "Camera cutaway (fretting hand not visible)"
            elif vis_status == "blurry":
                vis_reason = f"Fretting hand blurry (sharpness={best_frame.get('sharpness', 0):.1f})"
            elif vis_status == "partial_hand":
                vis_reason = "Fretting hand partially visible / low detection confidence"
            else:
                vis_reason = (
                    f"Visual/audio evidence below verification threshold "
                    f"(audio={top['audio_score']:.2f}, visual={top['visual_score']})"
                )

            if has_usable_audio:
                is_guess = True
                reason = f"{vis_reason} — audio-driven best guess (unverified)"
                assigned_chord = top["voicing"].chord
                assigned_frets = list(top["voicing"].frets)
                assigned_fingers = list(top["voicing"].fingers)
                thumb_over = top["voicing"].thumb_over
                style_note_val = top["voicing"].style_note
            else:
                is_guess = True
                reason = f"{vis_reason} — weak audio signal; no reliable guess"
                assigned_chord = "?"
                assigned_frets = [None, None, None, None, None, None]
                assigned_fingers = ["x", "x", "x", "x", "x", "x"]
                thumb_over = False
                style_note_val = "Unassigned"

        mapped_bars.append({
            "bar_id": bar["bar_id"],
            "section": bar["section"],
            "section_bar_num": bar["section_bar_num"],
            "measure_num": bar.get("measure_num", bar["section_bar_num"]),
            "sub_in_measure": bar.get("sub_in_measure", 1),
            "slots_per_measure": bar.get("slots_per_measure", 1),
            "sub_label": bar.get("sub_label", "1"),
            "is_offbeat": bool(bar.get("is_offbeat", False)),
            "event_type": event_type,
            "beats_per_bar": bar["beats_per_bar"],
            "start": bar["start"],
            "end": bar["end"],
            "duration": bar["duration"],
            "status": status,
            "review_label": review_label,
            "is_guess": is_guess,
            "verification_reason": reason,
            "chord": assigned_chord,
            "frets": assigned_frets,
            "fingers": assigned_fingers,
            "thumb_over": thumb_over,
            "style_note": style_note_val,
            "audio": {
                "primary_bass_note": bar["primary_bass_note"],
                "beat1_bass_note": bar["beat1_bass_note"],
                "bass_line": bar["bass_line"],
                "chroma": bar["chroma"],
                "top_pitch_classes": bar["top_pitch_classes"],
                "audio_score": top["audio_score"],
                "chroma_sim": top["chroma_sim"],
                "bass_score": top["bass_score"],
            },
            "visual": {
                "visibility_status": vis_status,
                "frame_path": best_frame["frame_path"] if best_frame else None,
                "crop_path": best_frame["crop_path"] if best_frame else None,
                "frame_clip_time": best_frame["clip_time"] if best_frame else None,
                "frame_source_time": best_frame["source_time"] if best_frame else None,
                "sharpness": best_frame.get("sharpness", 0.0) if best_frame else 0.0,
                "hand_confidence": best_frame.get("hand_confidence", 0.0) if best_frame else 0.0,
                "thumb_over_detected": (
                    best_frame["geometry"]["thumb_over_neck"]
                    if (best_frame and best_frame.get("geometry"))
                    else None
                ),
                "visual_score": top["visual_score"],
                "visual_notes": top["visual_notes"],
            },
            "alternatives": [
                {
                    "chord": a["voicing"].chord,
                    "frets": list(a["voicing"].frets),
                    "fingers": list(a["voicing"].fingers),
                    "thumb_over": a["voicing"].thumb_over,
                    "style_note": a["voicing"].style_note,
                    "score": a["combined_score"],
                }
                for a in alt_candidates
            ],
            "reviewer_notes": "",
        })

    output = {
        "project": "Peerie Willie Johnson — March, Strathspey & Reel Voicing Transcription",
        "video_url": media_meta.get("video_url", "https://youtu.be/oMvqwl6N-s8"),
        "video_title": media_meta.get("video_title", "Peerie Willie Johnson and Margaret Robertson"),
        "source_range": {
            "start_hms": media_meta.get("source_start_hms", "00:05:14"),
            "end_hms": media_meta.get("source_end_hms", "00:09:27"),
            "start_sec": media_meta.get("source_start_sec", 314.0),
            "end_sec": media_meta.get("source_end_sec", 567.0),
        },
        "media": {
            "audio_mp3": media_meta.get("files", {}).get("audio_mp3", "media/segment.mp3"),
            "audio_wav": media_meta.get("files", {}).get("audio_wav", "media/segment.wav"),
            "segment_mp4": media_meta.get("files", {}).get("segment_mp4", "media/segment.mp4"),
            "guitar_stem": (
                "media/stems/guitar_isolated.mp3"
                if (root / "media" / "stems" / "guitar_isolated.mp3").exists()
                else audio_data.get("guitar_stem_path")
            ),
        },
        "tuning": ["E2", "A2", "D3", "G3", "B3", "E4"],
        "guitar_isolation": audio_data.get("guitar_isolation"),
        "sections": audio_data.get("sections", []),
        "summary": {
            "total_bars": len(mapped_bars),
            "verified_bars": verified_count,
            "needs_manual_review_bars": review_count,
            "frame_visibility_counts": frames_data.get("summary_counts", {}),
        },
        "bars": mapped_bars,
    }

    json_out = data_dir / "transcription.json"
    js_out = data_dir / "transcription_data.js"
    json_str = json.dumps(output, indent=2)
    json_out.write_text(json_str)
    js_out.write_text(f"window.TRANSCRIPTION_DATA = {json_str};\n")
    print(
        f"[step4] Done! Saved {json_out} & {js_out}\n"
        f"        Total bars: {len(mapped_bars)} | Verified: {verified_count} | [Needs Manual Review]: {review_count}"
    )


if __name__ == "__main__":
    main()
