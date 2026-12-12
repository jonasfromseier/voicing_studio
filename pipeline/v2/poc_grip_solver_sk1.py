"""WiLoR Finger-Fret Skeleton + Playable Guitar Voicing Dictionary + Audio Bayesian Grip Solver
Proof-of-Concept on 6 frames of sk1 ONLY.

Does NOT touch anything in /home/antigravity/voicing-studio/.
"""
import os

import json, math, os, sys
import cv2
import numpy as np
import torch
import librosa
from scipy.optimize import linear_sum_assignment
from wilor_mini.models.wilor import WiLor
from wilor_mini.utils import utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebuild_fullneck_ai import uOf, pl, H_from_row, apply_H_pts, poly_fill_mask

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
WILOR_DIR = "/tmp/wilor_poc/pretrained_models/"

OPEN_MIDI = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4
STR_NAMES = ["E6", "A5", "D4", "G3", "B2", "e1"]
STR_V = np.linspace(0.08, 0.92, 6)
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

FINGERS = [
    ("T", 4,  (0, 165, 255)),
    ("1", 8,  (110, 255, 70)),
    ("2", 12, (255, 215, 60)),
    ("3", 16, (245, 95, 245)),
    ("4", 20, (80, 240, 255)),
]

TARGET_BEATS = [
    ("M25 2& CHIK", 50,  "chik", 59.037, 59.350),
    ("M26 4  BOOM", 279, "boom", 68.034, 68.290),
    ("M26 4& CHIK", 283, "chik", 68.290, 68.580),
    ("M27 1  BOOM", 289, "boom", 68.580, 68.859),
    ("M27 3  BOOM", 312, "boom", 69.462, 69.764),
    ("M27 3& CHIK", 322, "chik", 69.764, 70.020),
]


def u_to_fret(u):
    if u <= 0.0:
        return 0.0
    if u >= 0.90:
        return 22.0
    return -12.0 * math.log2(max(1e-4, 1.0 - u))


def build_playable_grip_dictionary():
    """Generate comprehensive deduplicated dictionary of physically playable 6-string guitar grips."""
    grips = {}

    def add_grip(frets, fingers, root_s, quality, family, prior=0.0, root_pc_override=None):
        # Validate fret bounds (fretted in 1..15, muted -1, open 0)
        if any(f < -1 or f > 15 for f in frets):
            return
        pos_f = [f for f in frets if f > 0]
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
        bass_s, bass_midi = min(sounding, key=lambda x: x[1])
        bass_pc = bass_midi % 12
        name = NOTE_NAMES[root_pc] + quality
        if bass_pc != root_pc and quality != "dim7":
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
            if prior > grips[key]["prior"]:
                grips[key]["fingers"] = fg_copy
                grips[key]["name"] = name
                grips[key]["quality"] = quality
                grips[key]["root_pc"] = root_pc
                grips[key]["family"] = family
                grips[key]["prior"] = float(prior)

    def add_transposed(offsets, fingers, root_s, quality, family, prior, r):
        frets = []
        for off in offsets:
            if off is None:
                frets.append(-1)
            else:
                f = r + off
                if f < 1 or f > 15:
                    return
                frets.append(f)
        add_grip(frets, fingers, root_s, quality, family, prior)

    # Open Shetland/acoustic chords (compete fairly at frets 1..3; filtered out up-neck)
    open_chords = [
        ([-1, 0, 2, 2, 2, 0],  [None, None, "1", "2", "3", None], 1, "",     "open", 0.18),
        ([-1, 0, 2, 2, 2, 0],  [None, None, "2", "3", "4", None], 1, "",     "open", 0.16),
        ([-1, 0, 2, 0, 2, 0],  [None, None, "2", None, "3", None], 1, "7",   "open", 0.18),
        ([-1, 0, 2, 0, 2, 0],  [None, None, "1", None, "2", None], 1, "7",   "open", 0.18),
        ([-1, 0, 2, 0, 2, 3],  [None, None, "1", None, "2", "4"],  1, "7",   "open", 0.16),
        ([-1, 0, 2, 1, 2, 0],  [None, None, "2", "1", "3", None], 1, "maj7", "open", 0.14),
        ([-1, 0, 2, 2, 1, 0],  [None, None, "2", "3", "1", None], 1, "m",    "open", 0.18),
        ([-1, 0, 2, 0, 1, 0],  [None, None, "2", None, "1", None], 1, "m7",  "open", 0.16),
        ([-1, 4, 2, 2, 2, -1], [None, "3", "1", "1", "1", None],  3, "",     "open_slash", 0.18),
        ([-1, 4, 2, 2, 2, 3],  [None, "3", "1", "1", "1", "2"],   3, "7",    "open_slash", 0.16),
        ([-1, -1, 0, 2, 3, 2], [None, None, None, "1", "3", "2"], 2, "",     "open", 0.20),
        ([-1, 0, 0, 2, 3, 2],  [None, None, None, "1", "3", "2"], 2, "",     "open", 0.18),
        ([-1, -1, 0, 2, 1, 2], [None, None, None, "2", "1", "3"], 2, "7",    "open", 0.18),
        ([-1, -1, 0, 2, 2, 2], [None, None, None, "1", "2", "3"], 2, "maj7", "open", 0.15),
        ([-1, -1, 0, 2, 0, 2], [None, None, None, "1", None, "2"],2, "6",    "open", 0.15),
        ([-1, -1, 0, 2, 3, 1], [None, None, None, "2", "3", "1"], 2, "m",    "open", 0.20),
        ([-1, 0, 0, 2, 3, 1],  [None, None, None, "2", "3", "1"], 2, "m",    "open", 0.18),
        ([-1, -1, 0, 2, 1, 1], [None, None, None, "2", "1", "1"], 2, "m7",   "open", 0.18),
        ([0, 2, 2, 1, 0, 0],   [None, "2", "3", "1", None, None], 0, "",     "open", 0.18),
        ([0, 2, 0, 1, 0, 0],   [None, "2", None, "1", None, None],0, "7",    "open", 0.18),
        ([0, 2, 2, 0, 0, 0],   [None, "2", "3", None, None, None],0, "m",    "open", 0.18),
        ([0, 2, 2, 0, 0, -1],  [None, "2", "3", None, None, None],0, "m",    "open", 0.16),
        ([0, 2, 0, 0, 0, 0],   [None, "2", None, None, None, None],0,"m7",   "open", 0.16),
        ([0, 2, 2, 0, 3, 0],   [None, "1", "2", None, "4", None], 0, "m7",   "open", 0.16),
        ([3, 2, 0, 0, 0, 3],   ["2", "1", None, None, None, "3"], 0, "",     "open", 0.20),
        ([3, 2, 0, 0, 3, 3],   ["2", "1", None, None, "3", "4"],  0, "",     "open", 0.18),
        ([3, 2, 0, 0, 0, -1],  ["2", "1", None, None, None, None],0, "",     "open", 0.16),
        ([3, 2, 0, 0, 0, 1],   ["3", "2", None, None, None, "1"], 0, "7",    "open", 0.18),
        ([3, 2, 0, 0, 0, 0],   ["2", "1", None, None, None, None],0, "6",    "open", 0.14),
        ([-1, 2, 0, 0, 0, 3],  [None, "1", None, None, None, "3"],3, "",     "open_slash", 0.16),
        ([-1, 2, 0, 0, 3, 3],  [None, "1", None, None, "3", "4"], 3, "",     "open_slash", 0.16),
        ([-1, 3, 2, 0, 1, 0],  [None, "3", "2", None, "1", None], 1, "",     "open", 0.18),
        ([-1, 3, 2, 0, 1, -1], [None, "3", "2", None, "1", None], 1, "",     "open", 0.16),
        ([-1, 3, 2, 3, 1, -1], [None, "3", "2", "4", "1", None],  1, "7",    "open", 0.20),
        ([-1, 3, 2, 3, 1, 0],  [None, "3", "2", "4", "1", None],  1, "7",    "open", 0.18),
        ([-1, 2, 1, 2, 0, 2],  [None, "2", "1", "3", None, "4"],  1, "7",    "open", 0.18),
        ([-1, 2, 1, 2, 0, -1], [None, "2", "1", "3", None, None], 1, "7",    "open", 0.16),
        ([-1, 2, 0, 2, 0, 2],  [None, "1", None, "2", None, "3"], 1, "m7",   "open", 0.15),
        ([-1, -1, 3, 2, 1, 1], [None, None, "3", "2", "1", "1"],  2, "",     "open", 0.18),
        ([1, 3, 3, 2, 1, 1],   ["1", "3", "4", "2", "1", "1"],    0, "",     "bar",  0.18),
        ([-1, 2, 4, 2, 3, -1], [None, "1", "3", "1", "2", None],  1, "m7",   "bar",  0.14),
        ([2, -1, 2, 2, 2, -1], ["T", None, "1", "2", "3", None],  0, "m7",   "thumb",0.18),
        ([2, -1, 0, 2, 3, 2],  ["1", None, None, "2", "4", "3"],  2, "",     "open_slash", 0.18),
        # Open walking-bass inversions & swing staples
        ([0, 0, 2, 2, 2, 0],   [None, None, "1", "2", "3", None], 1, "",     "open_slash", 0.16),  # A/E
        ([3, 0, 2, 0, 2, 0],   ["3", None, "1", None, "2", None], 1, "7",    "open_slash", 0.18),  # A7/G
        ([-1, 2, 2, 1, 0, 0],  [None, "2", "3", "1", None, None], 5, "",     "open_slash", 0.16),  # E/B
        ([-1, 2, 0, 1, 0, 0],  [None, "2", None, "1", None, None],5, "7",    "open_slash", 0.16),  # E7/B
        ([3, 3, 2, 0, 1, 0],   ["3", "4", "2", None, "1", None],  1, "",     "open_slash", 0.16),  # C/G
        ([2, -1, 0, 2, 1, 2],  ["T", None, None, "2", "1", "3"],  2, "7",    "open_slash", 0.18),  # D7/F#
        ([-1, 0, 0, 2, 1, 2],  [None, None, None, "2", "1", "3"], 2, "7",    "open_slash", 0.16),  # D7/A
        ([-1, 0, 2, 2, 1, 2],  [None, None, "2", "3", "1", "4"],  1, "m6",   "open",       0.16),  # Am6
        ([-1, -1, 0, 2, 0, 1], [None, None, None, "2", None, "1"],2, "m6",   "open",       0.16),  # Dm6
        ([0, 2, 2, 0, 2, 0],   [None, "1", "2", None, "3", None], 0, "m6",   "open",       0.15),  # Em6
        ([-1, 3, 2, 2, 1, 0],  [None, "4", "2", "3", "1", None],  1, "6",    "open",       0.16),  # C6
        ([-1, 3, 2, 0, 0, 0],  [None, "3", "2", None, None, None],1, "maj7", "open",       0.14),  # Cmaj7
        ([3, 2, 0, 0, 0, 2],   ["3", "2", None, None, None, "1"], 0, "maj7", "open",       0.14),  # Gmaj7
        ([0, 2, 2, 1, 2, 0],   [None, "2", "3", "1", "4", None],  0, "6",    "open",       0.15),  # E6
        ([-1, 0, 2, 2, 2, 2],  [None, None, "1", "1", "1", "1"],  1, "6",    "open",       0.16),  # A6
        ([1, -1, 0, 2, 1, 1],  ["T", None, None, "2", "1", "1"],  0, "6",    "open",       0.16),  # F6
        ([-1, -1, 3, 2, 1, 0], [None, None, "3", "2", "1", None], 2, "maj7", "open",       0.14),  # Fmaj7
        ([0, 3, 2, 1, 1, 0],   [None, "4", "3", "1", "2", None],  0, "aug",  "open",       0.08),  # E+
    ]
    for fr, fg, rs, q, fam, pr in open_chords:
        add_grip(fr, fg, rs, q, fam, pr)

    # Transposable shapes across base fret r in 1..14
    for r in range(1, 15):
        # 1) C-form movable (exact E7 x-7-6-7-5-x at r=5!)
        add_transposed([None, 2, 1, 2, 0, None],   [None, "3", "2", "4", "1", None], 1, "7",     "c_form",  0.25, r)
        add_transposed([None, 3, 2, 0, 1, None],   [None, "4", "3", "1", "2", None], 1, "",      "c_form",  0.22, r)
        add_transposed([None, 3, 2, 0, 0, None],   [None, "4", "3", "1", "1", None], 1, "maj7",  "c_form",  0.14, r)
        add_transposed([None, 2, 1, 2, 2, None],   [None, "2", "1", "3", "4", None], 1, "9",     "c_9",     0.18, r)
        add_transposed([None, 2, 0, 2, 0, None],   [None, "2", "1", "3", "1", None], 1, "m7",    "c_m7",    0.14, r)
        add_transposed([None, 2, 0, 1, 0, None],   [None, "3", "1", "2", "1", None], 1, "m6",    "c_m6",    0.14, r)

        # D-form 4-string & 3-string (high treble & D-bass)
        add_transposed([None, None, 0, 2, 3, 2],   [None, None, "1", "2", "4", "3"], 2, "",      "d_form",  0.14, r)
        add_transposed([None, None, 0, 2, 1, 2],   [None, None, "1", "3", "2", "4"], 2, "7",     "d_form",  0.16, r)
        add_transposed([None, None, 0, 2, 3, 1],   [None, None, "1", "3", "4", "2"], 2, "m",     "d_form",  0.14, r)
        add_transposed([None, None, 0, 2, 1, 1],   [None, None, "1", "3", "2", "2"], 2, "m7",    "d_form",  0.14, r)
        add_transposed([None, None, 0, 2, 2, 2],   [None, None, "1", "2", "3", "4"], 2, "maj7",  "d_form",  0.12, r)
        add_transposed([None, None, 0, 2, 0, 2],   [None, None, "1", "3", "1", "4"], 2, "6",     "d_form",  0.10, r)
        add_transposed([None, None, 0, 2, 0, 1],   [None, None, "1", "3", "1", "2"], 2, "m6",    "d_form",  0.12, r)
        # 3-note D-G-B compact voicings (exact D4-root intervals)
        add_transposed([None, None, 0, -1, -2, None], [None, None, "3", "2", "1", None], 2, "",      "d_tri",   0.06, r)
        add_transposed([None, None, 0, -2, -2, None], [None, None, "3", "1", "1", None], 2, "m",     "d_tri",   0.06, r)
        add_transposed([None, None, 0, -1,  1, None], [None, None, "2", "1", "3", None], 2, "7",     "d_tri",   0.06, r)
        add_transposed([None, None, 0, -1,  2, None], [None, None, "2", "1", "4", None], 2, "maj7",  "d_tri",   0.05, r)
        add_transposed([None, None, 0, -2,  1, None], [None, None, "2", "1", "4", None], 2, "m7",    "d_tri",   0.06, r)

        # 2) A-form movable (root on A5)
        add_transposed([None, 0, 2, 2, 2, None],   [None, "1", "2", "3", "4", None], 1, "",      "a_form",  0.22, r)
        add_transposed([None, 0, 2, 2, 2, None],   [None, "1", "3", "3", "3", None], 1, "",      "a_form",  0.22, r)
        add_transposed([None, 0, 2, 2, 2, None],   [None, "1", "2", "3", "3", None], 1, "",      "a_form",  0.20, r)
        add_transposed([None, 0, 2, 0, 2, None],   [None, "1", "3", "1", "4", None], 1, "7",     "a_form",  0.22, r)
        add_transposed([None, 0, 2, 2, 1, None],   [None, "1", "3", "4", "2", None], 1, "m",     "a_form",  0.22, r)
        add_transposed([None, 0, 2, 0, 1, None],   [None, "1", "3", "1", "2", None], 1, "m7",    "a_form",  0.24, r)
        add_transposed([None, 0, 2, 1, 2, None],   [None, "1", "3", "2", "4", None], 1, "maj7",  "a_form",  0.20, r)
        add_transposed([None, 0, 1, 0, 1, None],   [None, "1", "3", "2", "4", None], 1, "m7b5",  "a_form",  0.16, r)
        add_transposed([None, 0, -1, -1, -2, None],[None, "3", "2", "2", "1", None], 1, "6",     "a_6",     0.16, r)
        add_transposed([None, 0, 2, 2, 2, 2],      [None, "1", "3", "3", "3", "3"],  1, "6",     "a_6",     0.14, r)
        add_transposed([None, 0, -1, -1,  0, None],[None, "2", "1", "1", "3", None], 1, "6/9",   "a_6",     0.18, r)
        # 3-note A-root shells
        add_transposed([None, 0, -1, 0, None, None], [None, "2", "1", "3", None, None], 1, "7",    "a_shell", 0.08, r)
        add_transposed([None, 0, -2, 0, None, None], [None, "3", "1", "4", None, None], 1, "m7",   "a_shell", 0.06, r)
        add_transposed([None, 0, -1, 1, None, None], [None, "2", "1", "3", None, None], 1, "maj7", "a_shell", 0.06, r)

        # 3) E-form & Peerie Willie Thumb-Over (root on E6)
        add_transposed([0, None, 2, 1, 0, None],   ["T", None, "3", "2", "1", None], 0, "",      "e_thumb", 0.25, r)
        add_transposed([0, 2, 2, 1, 0, None],      ["T", "3", "4", "2", "1", None],  0, "",      "e_thumb", 0.20, r)
        add_transposed([0, None, 0, 1, 0, None],   ["T", None, "2", "3", "1", None], 0, "7",     "e_thumb", 0.28, r)
        add_transposed([0, 2, 0, 1, 0, None],      ["T", "4", "2", "3", "1", None],  0, "7",     "e_thumb", 0.18, r)
        add_transposed([0, None, 0, 1, 2, None],   ["T", None, "1", "2", "4", None], 0, "13",    "e_thumb", 0.22, r)
        add_transposed([0, None, 0, 0, 0, None],   ["T", None, "1", "2", "3", None], 0, "m7",    "e_thumb", 0.26, r)
        add_transposed([0, None, 2, 0, 0, None],   ["T", None, "3", "1", "2", None], 0, "m",     "e_thumb", 0.22, r)
        add_transposed([0, 2, 2, 0, 0, None],      ["T", "3", "4", "1", "1", None],  0, "m",     "e_thumb", 0.18, r)
        add_transposed([0, None, -1, 1, 0, None],  ["T", None, "1", "3", "2", None], 0, "6",     "e_thumb", 0.26, r)
        add_transposed([0, None, 1, 1, 0, None],   ["T", None, "2", "3", "1", None], 0, "maj7",  "e_thumb", 0.22, r)
        add_transposed([0, None, 0, 0, -1, None],  ["T", None, "2", "3", "1", None], 0, "m7b5",  "e_thumb", 0.20, r)
        add_transposed([0, None, -1, 0, 0, None],  ["T", None, "1", "2", "3", None], 0, "m6",    "e_thumb", 0.20, r)
        add_transposed([0, None, 0, 0, None, None],  ["T", None, "2", "3", None, None], 0, "m7",  "e_shell", 0.10, r)
        add_transposed([0, None, 0, 1, None, None],  ["T", None, "2", "3", None, None], 0, "7",   "e_shell", 0.12, r)
        add_transposed([0, None, -1, 1, None, None], ["T", None, "1", "3", None, None], 0, "6",   "e_shell", 0.12, r)
        add_transposed([0, None, 1, 1, None, None],  ["T", None, "2", "3", None, None], 0, "maj7","e_shell", 0.10, r)

        # Same E-shapes played with Index/Middle (essential above fret 7 where thumb stays behind neck!)
        add_transposed([0, 2, 2, 1, 0, None],      ["1", "3", "4", "2", "1", None],  0, "",      "e_barre", 0.24, r)
        add_transposed([0, None, 2, 1, 0, None],   ["1", None, "3", "2", "1", None], 0, "",      "e_barre", 0.24, r)
        add_transposed([0, None, 2, 1, 0, None],   ["2", None, "4", "3", "1", None], 0, "",      "e_barre", 0.24, r)
        add_transposed([0, None, 0, 1, 0, None],   ["1", None, "1", "2", "1", None], 0, "7",     "e_noT",   0.22, r)
        add_transposed([0, None, 0, 1, 0, None],   ["2", None, "3", "4", "1", None], 0, "7",     "e_noT",   0.22, r)
        add_transposed([0, None, 0, 0, 0, None],   ["2", None, "3", "3", "4", None], 0, "m7",    "e_noT",   0.24, r)
        add_transposed([0, None, 0, 0, 0, None],   ["1", None, "2", "3", "4", None], 0, "m7",    "e_noT",   0.24, r)
        add_transposed([0, None, 2, 0, 0, None],   ["1", None, "3", "1", "1", None], 0, "m",     "e_barre", 0.20, r)
        add_transposed([0, 2, 2, 0, 0, None],      ["1", "3", "4", "1", "1", None],  0, "m",     "e_barre", 0.20, r)
        add_transposed([0, None, -1, 1, 0, None],  ["2", None, "1", "4", "3", None], 0, "6",     "e_noT",   0.18, r)
        add_transposed([0, None, 0, 1, 2, None],   ["1", None, "2", "3", "4", None], 0, "13",    "e_noT",   0.16, r)
        add_transposed([0, None, 1, 1, 0, None],   ["1", None, "3", "4", "2", None], 0, "maj7",  "e_noT",   0.16, r)
        add_transposed([0, None, 0, 0, -1, None],  ["2", None, "3", "4", "1", None], 0, "m7b5",  "e_noT",   0.20, r)
        add_transposed([0, None, -1, 0, 0, None],  ["2", None, "1", "3", "4", None], 0, "m6",    "e_noT",   0.20, r)

        # 3b) La Pompe / Gypsy-Swing repertoire (canonical unique shapes, no redundant +e1 twins)
        add_transposed([0, 2, 2, 1, 2, 2],         ["T", "3", "4", "2", "4", "4"],   0, "6/9",   "pompe_69", 0.16, r)  # Django 6/9 w/ thumb (e1 carries 9th)
        add_transposed([None, 2, 2, 1, 2, 2],      [None, "2", "3", "1", "4", "4"],  2, "6/9",   "pompe_69", 0.12, r)  # Django 6/9 sans pouce
        add_transposed([0, -1, -1, -1, 0, None],   ["2", "1", "1", "1", "3", None],  0, "6/9",   "pompe_69", 0.18, r)  # E-root compact 6/9 (3-2-2-2-3-x)
        add_transposed([0, 0, -1, -1, 0, None],    ["2", "2", "1", "1", "3", None],  1, "6/9",   "pompe_69", 0.16, r)  # A-root 6/9 w/ 5th bass (5-5-4-4-5-x)
        add_transposed([None, 1, 0, 2, 1, None],   [None, "2", "1", "4", "3", None], 1, "maj9",  "pompe_m9", 0.12, r)  # A-root maj9 (x-5-4-6-5-x)
        add_transposed([3, 2, 0, 0, 0, None],      ["4", "3", "1", "1", "1", None],  0, "",      "g_form",   0.18, r)  # G-form major (5-4-2-2-2-x)

        add_transposed([0, -2, -1, -1, 0, None],   ["T", "1", "2", "2", "3", None],  0, "m6/9",  "pompe_m6", 0.16, r)  # E-root Django m6/9 (5-3-4-4-5-x)
        add_transposed([None, 0, -2, -1, 0, None], [None, "3", "1", "2", "4", None], 1, "m6/9",  "pompe_m6", 0.16, r)  # A-root Django m6/9 (x-5-3-4-5-x)
        add_transposed([0, 0, -2, -1, 0, None],    ["2", "2", "1", "3", "4", None],  1, "m6/9",  "pompe_m6", 0.14, r)  # m6/9 w/ 5th bass (5-5-3-4-5-x)
        add_transposed([2, 2, 0, 1, 0, None],      ["2", "2", "1", "3", "1", None],  1, "m6",    "pompe_m6", 0.16, r)  # A-root m6 w/ 5th bass (5-5-3-4-3-x)
        add_transposed([None, 0, 2, 2, 1, 2],      [None, "1", "3", "3", "2", "4"],  1, "m6",    "pompe_m6", 0.12, r)
        add_transposed([None, 0, -2, 0, 0, None],  [None, "2", "1", "3", "4", None], 1, "m9",    "pompe_m9", 0.16, r)  # A-root m9 (x-5-3-5-5-x)

        add_transposed([1, 1, 0, 1, 1, None],      ["2", "2", "1", "3", "3", None],  1, "9",     "pompe_9",  0.16, r)  # La pompe 9/5 (5-5-4-5-5-x)
        add_transposed([1, 0, 1, 0, 1, None],      ["T", "1", "3", "2", "4", None],  0, "9",     "pompe_9",  0.16, r)  # E-root 9 (3-2-3-2-3-x)
        add_transposed([None, 1, 0, 1, 0, None],   [None, "2", "1", "3", "1", None], 1, "7b9",   "pompe_alt",0.14, r)  # A-root 7b9 (x-5-4-5-4-x)
        add_transposed([0, None, 0, 1, 0, 1],      ["T", None, "1", "3", "2", "4"],  0, "7b9",   "pompe_alt",0.10, r)  # E-root 7b9
        add_transposed([None, 1, 0, 1, 2, None],   [None, "2", "1", "3", "4", None], 1, "7#9",   "pompe_alt",0.12, r)  # A-root 7#9 (x-7-6-7-8-x)
        add_transposed([0, None, 0, 1, 1, None],   ["1", None, "2", "3", "4", None], 0, "7#5",   "pompe_alt",0.12, r)  # E-root 7#5 / 7b13
        add_transposed([1, None, 1, 2, 0, None],   ["2", None, "3", "4", "1", None], 0, "7b5",   "pompe_alt",0.10, r)  # E-root 7b5
        add_transposed([1, None, 1, 2, 0, None],   ["T", None, "2", "3", "1", None], 0, "7b5",   "pompe_alt",0.12, r)  # Peerie Willie thumb 7b5 (5-x-5-6-4-x)
        add_transposed([None, 0, 1, 0, 2, None],   [None, "1", "3", "2", "4", None], 1, "7b5",   "pompe_alt",0.10, r)  # A-root 7b5
        add_transposed([None, 0, -1, 0, 0, 2],     [None, "2", "1", "3", "3", "4"],  1, "13",    "pompe_13", 0.14, r)  # A-root 13 (x-5-4-5-5-7)
        add_transposed([None, 2, 1, 0, 0, None],   [None, "4", "3", "1", "1", None], 1, "aug",   "pompe_aug",0.05, r)  # Augmented triad (x-3-2-1-1-x)

        # 4) Diminished 7th chords (including Peerie Willie 3-note thumb passing dim7 shell: 4-x-3-4-x-x!)
        add_transposed([0, None, -1, 0, -1, None], ["T", None, "1", "3", "2", None], 0, "dim7",  "dim_th",  0.18, r)
        add_transposed([0, None, -1, 0, -1, None], ["2", None, "1", "3", "1", None], 0, "dim7",  "dim",     0.16, r)
        add_transposed([0, None, -1, 0, -1, 0],    ["2", None, "1", "3", "1", "4"],  0, "dim7",  "dim_5",   0.16, r)
        add_transposed([0, None, -1, 0, None, None], ["T", None, "1", "2", None, None], 0, "dim7", "dim_th3", 0.14, r)  # 3-note thumb dim7 (4-x-3-4-x-x)
        add_transposed([0, None, -1, 0, None, None], ["2", None, "1", "3", None, None], 0, "dim7", "dim_th3", 0.12, r)
        add_transposed([None, 0, 1, -1, 1, None],  [None, "2", "3", "1", "4", None], 1, "dim7",  "dim_a",   0.18, r)
        add_transposed([None, None, 0, 1, 0, 1],   [None, None, "1", "3", "2", "4"], 2, "dim7",  "dim_d",   0.16, r)

        # 5) Walking-bass slash chords & inversions (I/3, I/5, m/5, m/b3, 7/3, 7/5, 7/b7)
        add_transposed([0, 1, None, 0, 1, None],     ["1", "3", None, "2", "4", None], 4, "7", "slash_7_3", 0.16, r)
        add_transposed([0, None, -2, 0, -1, None],   ["3", None, "1", "4", "2", None], 2, "7", "slash_7_3", 0.16, r)
        add_transposed([0, None, -2, 0, -1, None],   ["T", None, "1", "3", "2", None], 2, "7", "slash_7_3", 0.18, r)  # Peerie Willie thumb E7/G# (4-x-2-4-3-x)
        add_transposed([0, 1, -2, 0, None, None],    ["2", "4", "1", "3", None, None], 2, "7", "slash_7_3", 0.14, r)
        if 1 <= r <= 11:
            # 1st-inversion dominant on A-string (e.g. A7/C# = x-4-5-6-5-x, rootless 3-b7-3-5)
            add_grip([-1, r, r + 1, r + 2, r + 1, -1], [None, "1", "2", "4", "3", None], None, "7", "slash_7_3_rl", 0.15, root_pc_override=(OPEN_MIDI[1] + r - 4) % 12)
        add_transposed([0, None, -2, 0, 1, None],    ["2", None, "1", "3", "4", None], 2, "",  "slash_inv", 0.22, r)
        add_transposed([0, None, -2, 0, 1, None],    ["3", None, "1", "2", "4", None], 2, "",  "slash_inv", 0.22, r)
        add_transposed([0, None, 2, 0, 1, None],     ["1", None, "4", "2", "3", None], 4, "",  "slash_inv", 0.22, r)
        add_transposed([0, None, 2, 0, 1, None],     ["T", None, "4", "1", "2", None], 4, "",  "slash_inv", 0.22, r)
        add_transposed([0, None, -2, 0, None, None], ["2", None, "1", "3", None, None],2, "",  "slash_inv", 0.12, r)
        add_transposed([2, None, 1, 2, 0, None],     ["3", None, "2", "4", "1", None], 4, "7", "slash_7_5", 0.18, r)
        add_transposed([2, 2, 1, 2, 0, None],        ["T", "3", "2", "4", "1", None],  1, "7", "slash_7_5", 0.16, r)  # C7/G, E7/B w/ thumb
        add_transposed([1, None, 0, 0, 0, None],     ["2", None, "1", "1", "1", None], 3, "7", "slash_7_7", 0.18, r)  # V7/b7 (A7/G = 3-x-2-2-2-x!)
        add_transposed([None, 1, 2, 0, 1, None],     [None, "2", "4", "1", "3", None], 4, "7", "slash_7_7", 0.16, r)  # V7/b7 (D7/C = x-3-4-2-3-x!)
        add_transposed([None, 0, -2, -2, -2, None],  [None, "4", "1", "2", "3", None], 3, "",  "slash_inv", 0.18, r)
        add_transposed([0, 0, 2, 2, 2, None],        ["1", "1", "2", "3", "4", None],  3, "",  "slash_5",   0.14, r)
        add_transposed([None, 2, 2, 1, 0, None],     [None, "3", "4", "2", "1", None], 2, "",  "slash_5",   0.14, r)  # A/E = x-7-7-6-5-x
        add_transposed([0, 0, 2, 2, 1, None],        ["1", "1", "3", "4", "2", None],  1, "m", "slash_min", 0.16, r)  # Bm/F# = 2-2-4-4-3-x
        add_transposed([0, None, 2, 2, 1, None],     ["1", None, "3", "4", "2", None], 3, "m", "slash_min", 0.14, r)  # Bm/F# = 2-x-4-4-3-x
        add_transposed([3, None, 2, 0, 0, None],     ["4", None, "3", "1", "1", None], 2, "m", "slash_min", 0.14, r)  # F#m/A = 5-x-4-2-2-x

        # 6) Peerie Willie parallel tenths (2-voice stride counterpoint on strings 6-3 and 5-2)
        # Conservative prior (-0.85) ensures 2-note tenths only win when both hand & audio clearly lack a 3rd chord tone.
        add_transposed([0, None, None, 1, None, None], ["T", None, None, "2", None, None], 0, "",  "tenth", -0.85, r)  # 6-3 maj 10th (3-x-x-4-x-x)
        add_transposed([0, None, None, 1, None, None], ["1", None, None, "2", None, None], 0, "",  "tenth", -0.85, r)
        add_transposed([0, None, None, 0, None, None], ["T", None, None, "2", None, None], 0, "m", "tenth", -0.85, r)  # 6-3 min 10th (5-x-x-5-x-x)
        add_transposed([0, None, None, 0, None, None], ["1", None, None, "2", None, None], 0, "m", "tenth", -0.85, r)
        add_transposed([None, 0, None, None, 2, None], [None, "1", None, None, "3", None], 1, "",  "tenth", -0.85, r)  # 5-2 maj 10th (x-5-x-x-7-x)
        add_transposed([None, 0, None, None, 1, None], [None, "1", None, None, "2", None], 1, "m", "tenth", -0.85, r)  # 5-2 min 10th (x-7-x-x-8-x)

    # Special Shetland classic open-hybrid grips: D/F# (2-x-0-2-3-2) and open Em6 (0-x-2-0-2-x)
    add_grip([2, -1, 0, 2, 3, 2], ["T", None, None, "1", "3", "2"], 2, "",   "open_slash", 0.20)
    add_grip([2,  0, 0, 2, 3, 2], ["T", None, None, "1", "3", "2"], 2, "",   "open_slash", 0.18)
    add_grip([0, -1, 2, 0, 2, -1], [None, None, "1", None, "2", None], 0, "m6", "open_swing", 0.16)

    # Strict interval validation across every generated grip
    EXPECTED_IVS = {
        "":     {0, 4, 7},
        "m":    {0, 3, 7},
        "aug":  {0, 4, 8},
        "7":    {0, 4, 7, 10},
        "maj7": {0, 4, 7, 11},
        "m7":   {0, 3, 7, 10},
        "6":    {0, 4, 7, 9},
        "m6":   {0, 3, 7, 9},
        "6/9":  {0, 2, 4, 9},
        "m6/9": {0, 2, 3, 9},
        "9":    {0, 2, 4, 10},
        "m9":   {0, 2, 3, 10},
        "maj9": {0, 2, 4, 11},
        "13":   {0, 4, 9, 10},
        "7b9":  {0, 1, 4, 10},
        "7#9":  {0, 3, 4, 10},
        "7#5":  {0, 4, 8, 10},
        "7b5":  {0, 4, 6, 10},
        "m7b5": {0, 3, 6, 10},
        "dim7": {0, 3, 6, 9},
    }
    out = list(grips.values())
    for g in out:
        q = g["quality"]
        fam = g["family"]
        ivs = {(m - g["root_pc"]) % 12 for m in g["midi"]}
        exp = EXPECTED_IVS[q]
        if fam == "tenth":
            ok = ivs == ({0, 4} if q == "" else {0, 3})
        elif fam == "slash_7_3_rl":
            ok = ivs == {4, 7, 10}
        elif q in ("7", "maj7", "m7", "6", "m6"):
            ok = ivs.issubset(exp) and (exp - {7}).issubset(ivs)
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

    required = [
        ((-1, 7, 6, 7, 5, -1), "E7"),
        ((10, 12, 12, 11, 10, -1), "D"),
        ((10, -1, 12, 11, 10, -1), "D"),
        ((9, -1, 7, 9, 10, -1), "A/C#"),
        ((9, -1, 11, 9, 10, -1), "A/C#"),
        ((9, -1, 9, 9, 8, -1), "C#m7b5"),
    ]
    for rk, rnm in required:
        assert rk in grips and grips[rk]["name"] == rnm, f"Missing/mislabeled {rk} -> {rnm}"
    return out


def apply_peerie_willie_style_bias(grips, boost=0.35, barre_pen=-0.20):
    """Apply a gentle tie-breaking prior favoring all transposed versions of Peerie Willie's
    documented swing vocabulary (6-4-3 thumb shells, 3-note thumb passing dim7, A-string dim7,
    thumb 13 / 7b5 / muted-A thumb grips, walking 1st-inversion dominants, D/F#, open Em6)
    while nudging down stiff 5/6-string movable barres. Used ONLY on Peerie Willie clips
    (benchmarks stay neutral).
    """
    out = []
    for g in grips:
        g2 = dict(g)
        fr = g["frets"]
        fam = g["family"]
        q = g["quality"]
        n_snd = sum(1 for f in fr if f >= 0)
        is_pw_doc = (
            fam in ("e_shell", "dim_th3", "dim_a", "slash_7_3", "slash_7_3_rl", "open_swing")
            or (fam == "e_thumb" and fr[1] == -1 and q in ("13", "6", "7", "maj7", "m7", "m6"))
            or (fam == "pompe_alt" and q == "7b5" and fr[0] > 0 and fr[1] == -1)
            or (fam == "open_slash" and tuple(fr) in ((2, -1, 0, 2, 3, 2), (2, -1, 0, 2, 1, 2)))
            or (fam == "dim_th" and fr[1] == -1)
        )
        is_5str_barre = (n_snd >= 5 and fr[0] > 0 and fr[1] > 0 and fam in ("e_barre", "e_thumb", "bar", "pompe_69"))
        if is_pw_doc:
            g2["prior"] = float(g["prior"]) + float(boost)
        elif is_5str_barre:
            g2["prior"] = float(g["prior"]) + float(barre_pen)
        out.append(g2)
    return out


def decode_mask(polys):
    m = np.zeros((540, 960), np.uint8)
    for d in (polys or []):
        pts = []; x, y = d[0], d[1]; pts.append([x, y])
        for i in range(2, len(d), 2):
            x += d[i]; y += d[i + 1]; pts.append([x, y])
        cv2.fillPoly(m, [np.array(pts, np.int32)], 255)
    return m > 0


def hand_bbox_from_frame(hm, neck_core):
    ext = (hm & (~neck_core)).astype(np.uint8)
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(ext)
    comps = [(c, stats[c, cv2.CC_STAT_AREA], stats[c, :4]) for c in range(1, n_cc) if stats[c, cv2.CC_STAT_AREA] >= 350]
    if not comps:
        ys_hm, xs_hm = np.where(hm)
        if len(xs_hm):
            return [int(xs_hm.min()), int(ys_hm.min()), int(xs_hm.max()), int(ys_hm.max())]
        return [300, 150, 660, 420]
    comps.sort(key=lambda z: -z[1])
    x0, y0, w0, h0 = comps[0][2]
    xs, ys = [x0, x0 + w0], [y0, y0 + h0]
    for c, ar, (xc, yc, wc, hc) in comps[1:]:
        if not (xc > x0 + w0 + 20 or xc + wc < x0 - 20):
            xs.extend([xc, xc + wc]); ys.extend([yc, yc + hc])
    return [min(xs), min(ys), max(xs), max(ys)]


def run_wilor_2d(model, fr, bbox):
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    bsize = 1.65 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    patch, _ = utils.generate_image_patch_cv2(fr, cx, cy, bsize, bsize, 256, 256, True, 1.0, 0, border_mode=cv2.BORDER_CONSTANT)
    inp = torch.from_numpy(patch[None].astype(np.float32))
    with torch.no_grad():
        wo = {k: v.cpu().float().numpy() for k, v in model(inp).items()}
    wo["pred_cam"][:, 1] = -wo["pred_cam"][:, 1]
    kp3d = wo["pred_keypoints_3d"][0].copy()
    kp3d[:, 0] = -kp3d[:, 0]
    img_sz = np.array([[960.0, 540.0]])
    s_fl = 5000.0 / 256.0 * 960.0
    cam_t = utils.cam_crop_to_full(wo["pred_cam"], np.array([[cx, cy]]), np.array([bsize]), img_sz, s_fl)
    kp2d = utils.perspective_projection(kp3d[None], translation=cam_t, focal_length=np.array([[s_fl, s_fl]]), camera_center=img_sz / 2)[0]
    return kp2d


FINGER_JOINTS = {"T": (2, 3, 4), "1": (5, 6, 8), "2": (9, 10, 12), "3": (13, 14, 16), "4": (17, 18, 20)}


def extract_wilor_skeleton(kp2d, H_inv, wN, w12):
    def _to_fv(pt):
        pt_p = cv2.perspectiveTransform(pt.reshape(1, 1, 2).astype(np.float64), H_inv)[0, 0]
        u = float(pt_p[0])
        w_u = wN + (w12 - wN) * (u / 0.5)
        v = float(0.5 + pt_p[1] / w_u)
        return u_to_fret(u), v

    skel = {}
    for fn, tj, col_bgr in FINGERS:
        jm, jp, jt = FINGER_JOINTS[fn]
        fc, vt = _to_fv(kp2d[jt])
        fp, vp = _to_fv(kp2d[jp])
        _, vm = _to_fv(kp2d[jm])
        # Shaft fret where the finger crosses the middle of the fretboard (v = 0.45)
        if abs(vp - vt) > 1e-3:
            t_mid = float(np.clip((0.45 - vt) / (vp - vt), 0.0, 1.0))
            f_mid = fc + t_mid * (fp - fc)
        else:
            f_mid = fp
        fb = int(max(1, min(17, math.floor(fc + 0.08) + 1)))
        on_b = (max(vt, vp) >= 0.02 and min(vt, vp) <= 0.94) or (-0.25 <= vt <= 0.94)
        # Camera-invariant dropped-off-bottom guard (knuckle/PIP well below fretboard and tip low)
        if vp > 1.26 and vt > 0.30:
            on_b = False
        skel[fn] = {
            "f_c": fc,
            "f_pip": fp,
            "f_mid": f_mid,
            "f_bay": fb,
            "v": vt,
            "v_pip": vp,
            "v_mcp": vm,
            "is_flat": bool(vp < 0.85 and (vm - vt) > 0.65),
            "on_board": bool(on_b),
            "px": kp2d[tj],
            "bgr": col_bgr,
        }
    # Camera-invariant hovering F2 guard: middle finger sticking straight up well above curled F3/F4
    v2, vm2 = skel["2"]["v"], skel["2"]["v_mcp"]
    v34_min = min(skel["3"]["v"], skel["4"]["v"])
    if v2 < 0.02 and (vm2 - v2) > 1.32 and (v2 < v34_min - 0.28):
        skel["2"]["on_board"] = False

    f_vals = [skel[fn]["f_c"] for fn in ["1", "2", "3", "4"]]
    f_win_lo = max(1, int(math.floor(min(f_vals) - 1.5)))
    f_win_hi = min(15, int(math.ceil(max(f_vals) + 1.5)))
    return skel, f_win_lo, f_win_hi


def key_harmonic_prior(g, key_pc=9, is_minor=False):
    """General Shetland/swing major or minor harmonic prior (None -> 0.0)."""
    if key_pc is None:
        return 0.0
    rel_r = (g["root_pc"] - key_pc) % 12
    rel_b = (g["bass_midi"] % 12 - key_pc) % 12
    q = g["quality"]
    is_slash = (rel_b != rel_r)

    DOM_CORE = ("7", "9", "13")
    DOM_ALT = ("7b9", "7#9", "7#5", "7b5")
    MIN_CORE = ("m", "m6", "m7", "m6/9", "m9")

    if is_minor:
        # Tier 1: Core minor Shetland/swing staples (i, iv, V7/V, bVII, bIII, bVI, ii°/m7b5, v)
        if rel_r == 0 and q in MIN_CORE:
            return 1.35 if (not is_slash or rel_b in (3, 7)) else 0.65
        if rel_r == 5 and q in MIN_CORE:
            return 1.30 if (not is_slash or rel_b in (8, 0)) else 0.60
        if rel_r == 7 and q in (*DOM_CORE, ""):
            return 1.35 if (not is_slash or rel_b in (11, 2, 5)) else 0.65
        if rel_r == 7 and q in (*DOM_ALT, "aug"):
            return 0.90 if not is_slash else 0.45
        if rel_r == 10 and q in ("", "6", "6/9", *DOM_CORE):
            return 1.30 if (not is_slash or rel_b in (2, 5, 8)) else 0.60
        if rel_r == 3 and q in ("", "6", "6/9"):
            return 1.25 if (not is_slash or rel_b in (7, 10)) else 0.55
        if rel_r == 8 and q in ("", "6", "6/9"):
            return 1.20 if (not is_slash or rel_b in (0, 3)) else 0.50
        if rel_r == 2 and q in ("m7b5", *MIN_CORE):
            return 1.10 if not is_slash else 0.50
        if rel_r == 7 and q in MIN_CORE:
            return 0.95 if (not is_slash or rel_b in (10, 2)) else 0.45

        # Tier 1b: Relative major / bVI maj7/maj9
        if rel_r in (3, 8) and q in ("maj7", "maj9"):
            return 0.80 if not is_slash else 0.25

        # Tier 2: Secondary dominants (V/iv, V/V, V/bVI), altered secondary doms, passing dim7s, Picardy I, Dorian IV
        if rel_r in (0, 2, 3, 5) and q in DOM_CORE:
            return 0.95 if not is_slash else 0.80
        if rel_r in (0, 2, 3, 5) and q in DOM_ALT:
            return 0.65 if not is_slash else 0.30
        if rel_r == 5 and q in ("", "6", "6/9"):
            return 0.35 if not is_slash else 0.15
        if q == "dim7":
            return 0.85
        if rel_r in (9, 11) and q in ("m7b5", "m6"):
            return 0.80
        if rel_r == 0 and q in ("", "6", "6/9"):
            return 0.55

        # Tier 3: Chromatic/tritone-sub approaches
        if rel_r in (1, 6, 8) and q in (*DOM_CORE, *DOM_ALT):
            return 0.15 if not is_slash else -1.05

        # Tier 4: Out-of-key strangers
        return -1.25

    # Tier 1: Core diatonic Shetland/archtop swing staples (I, IV, V7/V, ii, vi, iii)
    if rel_r == 0 and q in ("", "6", "6/9"):
        return 1.35 if (not is_slash or rel_b in (4, 7)) else 0.65
    if rel_r == 5 and q in ("", "6", "6/9"):
        return 1.30 if (not is_slash or rel_b in (9, 0)) else 0.60
    if rel_r == 7 and q in (*DOM_CORE, ""):
        return 1.35 if (not is_slash or rel_b in (11, 2, 5)) else 0.65
    if rel_r == 7 and q in (*DOM_ALT, "aug"):
        return 0.90 if not is_slash else 0.45
    if rel_r == 2 and q in MIN_CORE:
        return 1.25 if (not is_slash or rel_b in (5, 9)) else 0.55
    if rel_r == 9 and q in MIN_CORE:
        return 1.20 if (not is_slash or rel_b in (0, 4)) else 0.50
    if rel_r == 4 and q in ("m", "m7", "m9"):
        return 1.05 if (not is_slash or rel_b in (7, 11)) else 0.45

    # Tier 1b: Diatonic maj7 / maj9 (I, IV) - less common than triad/6th in Peerie Willie swing
    if rel_r in (0, 5) and q in ("maj7", "maj9"):
        return 0.75 if not is_slash else 0.25

    # Tier 2: Secondary dominants (incl. walking I7/b7 e.g. A7/G!), Scottish bVII, borrowed iv, m7b5/m6, passing dim7s
    if rel_r in (0, 2, 4, 9) and q in DOM_CORE:
        return 1.05 if not is_slash else 0.95
    if rel_r in (0, 2, 4, 9) and q in DOM_ALT:
        return 0.65 if not is_slash else 0.30
    if rel_r == 10 and q in ("", "6", "6/9"):
        return 0.80 if not is_slash else 0.30
    if rel_r == 5 and q in MIN_CORE:
        return 0.85 if not is_slash else 0.35
    if rel_r in (4, 6, 11) and q in ("m7b5", "m6"):
        return 0.85
    if q == "dim7":
        return 0.75

    # Tier 3: Chromatic/tritone-sub approaches & major II/VI
    if rel_r in (1, 8, 10) and q in (*DOM_CORE, *DOM_ALT):
        return 0.15 if not is_slash else -1.05
    if rel_r in (2, 9) and q in ("", "6", "6/9"):
        return 0.30

    # Tier 4: Out-of-key strangers
    return -1.25


def extract_resonance_cancelled_cqt(audio_path, beats, clip_t0=57.0, clip_t1=85.0):
    load_t0 = max(0.0, clip_t0 - 1.0)
    load_dur = (clip_t1 - load_t0) + 1.5
    y, sr = librosa.load(audio_path, sr=22050, mono=True, offset=load_t0, duration=load_dur)
    # Concert pitch 0c with +-33c bin max across 3 bins/semitone handles +19c guitar cleanly
    fmin = librosa.midi_to_hz(36)
    hop = 256
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=49 * 3, bins_per_octave=36))
    C_semi = np.array([np.max(C[max(0, 3 * m - 1):min(C.shape[0], 3 * m + 2)], axis=0) for m in range(49)], dtype=np.float64)
    times = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop) + load_t0

    # Cancel static Gibson archtop wooden body resonance (185-220 Hz F#3/G3)
    c_idx = np.where((times >= clip_t0) & (times <= clip_t1))[0]
    med = np.percentile(C_semi[:, c_idx], 55, axis=1, keepdims=True) + 1e-4
    Z_all = np.maximum(0.0, C_semi / med - 1.0)

    aud = {}
    for _, fi, _, t0, t1 in beats:
        idx = np.where((times >= t0 + 0.012) & (times <= min(t1, t0 + 0.22)))[0]
        if len(idx) == 0:
            idx = [int(np.argmin(np.abs(times - 0.5 * (t0 + t1))))]
        z_raw = np.percentile(Z_all[:, idx], 80, axis=1)
        # Soft harmonic discount ONLY (0.25 at +12st, 0.15 at +19st) preserves real octave chord notes
        rem = z_raw.copy()
        sal = np.zeros_like(rem)
        for m in range(49):
            e = rem[m]
            if e <= 0:
                continue
            sal[m] = e
            if m + 12 < 49:
                rem[m + 12] = max(0.0, rem[m + 12] - 0.25 * e)
            if m + 19 < 49:
                rem[m + 19] = max(0.0, rem[m + 19] - 0.15 * e)

        bass_scale = max(1.6, float(np.max(sal[4:21])))  # MIDI 40..56 (E2..G#3)
        full_scale = max(1.8, float(np.max(sal[4:41])))  # MIDI 40..76 (E2..E5)
        Z_bass = np.zeros(49, dtype=np.float64)
        Z_bass[4:21] = np.clip(sal[4:21] / bass_scale, 0.0, 1.0)
        Z_full = np.zeros(49, dtype=np.float64)
        Z_full[4:41] = np.clip(sal[4:41] / full_scale, 0.0, 1.0)
        PC_bass = np.zeros(12, dtype=np.float64)
        for m in range(4, 21):
            PC_bass[(36 + m) % 12] = max(PC_bass[(36 + m) % 12], Z_bass[m])
        PC_full = np.zeros(12, dtype=np.float64)
        for m in range(4, 41):
            PC_full[(36 + m) % 12] = max(PC_full[(36 + m) % 12], Z_full[m])

        aud[fi] = {
            "sal": sal,
            "Z_bass": Z_bass,
            "Z_full": Z_full,
            "PC_bass": PC_bass,
            "PC_full": PC_full,
            "S_beat": Z_full,
            "PC_beat": PC_full,
        }
    return aud


extract_soft_audio_cqt = extract_resonance_cancelled_cqt


def _seg_dv(v_s, v_lo, v_hi):
    if v_s < v_lo:
        return v_s - v_lo
    if v_s > v_hi:
        return v_s - v_hi
    return 0.0


def _dv_pen(dv, sig_up=0.15, c_down=0.45, scale_down=0.32):
    if dv < 0.0:
        return -0.5 * (dv / sig_up) ** 2
    return -c_down * math.log1p((dv / scale_down) ** 2)


def _df_pen(df, sig=0.58, cap_c=1.35):
    return -cap_c * math.log1p((df / sig) ** 2)


V_PADS = {"1": 0.06, "2": 0.09, "3": 0.18, "4": 0.18}
F_OFF_VIS = 0.40


def _dv_pen_finger(v_s, fk, vis):
    """String-axis log-likelihood centered on the fingertip contact pad (v + V_PADS[fk]),
    correcting universal upward WiLoR nail-tip curl parallax measured on UT-Austin (-1.05 str)
    and Peerie Willie sk1 (-1.42 str)."""
    dv = v_s - (vis["v"] + V_PADS[fk])
    if dv < 0.0:
        return -0.65 * math.log1p((dv / 0.19) ** 2)
    return -0.45 * math.log1p((dv / 0.30) ** 2)


def _pairwise_rel_fret_score(fg_fret_map, skel, vis_fg_fret=None):
    """Pure violation-only pairwise >1-fret ahead/behind constraint (global shift cancels out):
    - Consistent finger pairs incur ZERO penalty (0.0), so valid 3/4-finger voicings are never
      taxed into 3-string shells.
    - Penalizes ONLY clear ordering / >1-fret separation violations in either direction:
      (a) visually >1.25 frets apart while candidate puts them on the same fret or reversed,
      (b) visually >=1.85 frets apart while candidate puts them <1.5 frets apart,
      (c) candidate puts two fingers >=2 frets apart while visually they are same-fret or reversed.
    """
    keys = [fk for fk in ("1", "2", "3", "4") if fk in fg_fret_map]
    if len(keys) < 2:
        return 0.0
    hard_pen = 0.0
    for i in range(len(keys)):
        ka = keys[i]
        va_f = vis_fg_fret[ka] if (vis_fg_fret is not None and ka in vis_fg_fret) else (skel[ka]["f_c"] + F_OFF_VIS)
        ga_f = fg_fret_map[ka]
        for j in range(i + 1, len(keys)):
            kb = keys[j]
            vb_f = vis_fg_fret[kb] if (vis_fg_fret is not None and kb in vis_fg_fret) else (skel[kb]["f_c"] + F_OFF_VIS)
            gb_f = fg_fret_map[kb]
            dv_f = vb_f - va_f
            dg_f = gb_f - ga_f

            # Visual >1-fret ahead/behind violated by candidate
            if dv_f >= 1.25:
                if dg_f <= 0.0:
                    hard_pen -= 2.4 if dv_f >= 1.75 else 1.6
                elif dv_f >= 1.85 and dg_f < 1.5:
                    hard_pen -= 0.55
            elif dv_f <= -1.25:
                if dg_f >= 0.0:
                    hard_pen -= 2.4 if dv_f <= -1.75 else 1.6
                elif dv_f <= -1.85 and dg_f > -1.5:
                    hard_pen -= 0.55

            # Candidate >=2 frets apart contradicted by visual ordering
            if dg_f >= 2.0 and dv_f <= 0.25:
                hard_pen -= 1.6
            elif dg_f <= -2.0 and dv_f >= -0.25:
                hard_pen -= 1.6

    return float(hard_pen)


def _score_single_fingering(frets, fg, skel, use_pairwise=True):
    front_notes = [(s, frets[s], fg[s]) for s in range(6) if frets[s] > 0 and fg[s] != "T"]
    if not front_notes and not (frets[0] > 0 and fg[0] == "T"):
        return -50.0

    if front_notes:
        by_fg = {}
        for s, f, fk in front_notes:
            if fk in ("1", "2", "3", "4"):
                by_fg.setdefault(fk, []).append((s, f))

        s_named = 0.0
        matched_fingers = set(by_fg.keys())
        named_fg_fret = {}
        vis_fg_fret = {}
        for fk, items in by_fg.items():
            vis = skel[fk]
            f_gt_mean = float(np.mean([f for _, f in items]))
            named_fg_fret[fk] = f_gt_mean
            # Use shaft fret (f_mid) + [v_tip..v_mcp] for flat barres, including single-listed index barres (e.g. muted-e1 A-forms)
            use_shaft = vis["is_flat"] and (len(items) >= 2 or fk == "1")
            if use_shaft:
                f_ref = vis.get("f_mid", vis["f_c"]) + F_OFF_VIS
                vis_fg_fret[fk] = f_ref
                df = f_gt_mean - f_ref
                s_named += _df_pen(df, sig=0.68, cap_c=1.35)
                v_lo = min(vis["v"], vis["v_mcp"])
                v_hi = max(vis["v"], vis["v_mcp"])
                for s, _ in items:
                    dv = _seg_dv(float(STR_V[s]), v_lo, v_hi)
                    s_named += _dv_pen(dv, sig_up=0.16)
            elif len(items) >= 2:
                # Non-flat / curled partial barre
                f_ref = vis["f_c"] + F_OFF_VIS
                vis_fg_fret[fk] = f_ref
                for s, f in items:
                    df = f - f_ref
                    s_named += _df_pen(df) + _dv_pen_finger(float(STR_V[s]), fk, vis)
            else:
                s, f = items[0]
                f_ref = vis["f_c"] + F_OFF_VIS
                vis_fg_fret[fk] = f_ref
                df = f - f_ref
                v_s = float(STR_V[s])
                if vis["on_board"] and vis["v"] < 0.0 and vis["v_pip"] < 0.85:
                    dv = _seg_dv(v_s, min(vis["v"], vis["v_pip"]), max(vis["v"], vis["v_pip"]))
                    s_named += _df_pen(df) + _dv_pen(dv)
                else:
                    s_named += _df_pen(df) + _dv_pen_finger(v_s, fk, vis)

        if use_pairwise:
            s_named += _pairwise_rel_fret_score(named_fg_fret, skel, vis_fg_fret=vis_fg_fret)

        s_named += 0.35 * len(matched_fingers)
        for fk in ("1", "2", "3", "4"):
            if fk not in matched_fingers and skel[fk]["on_board"]:
                s_named -= 0.95

        # 2) Finger-ID permutation fallback via Hungarian assignment
        cand_ks = ["1", "2", "3", "4"]
        s_perm = -999.0
        if len(front_notes) <= 4:
            cost = np.zeros((len(front_notes), 4), dtype=np.float64)
            for i, (s, f, _) in enumerate(front_notes):
                v_s = float(STR_V[s])
                for j, kj in enumerate(cand_ks):
                    vis = skel[kj]
                    df = f - (vis["f_c"] + F_OFF_VIS)
                    cost[i, j] = -_df_pen(df) - _dv_pen_finger(v_s, kj, vis)
            ri_idx, ci_idx = linear_sum_assignment(cost)
            perm_matched = {cand_ks[j] for j in ci_idx}
            s_perm = -float(cost[ri_idx, ci_idx].sum()) + 0.35 * len(ri_idx)
            if use_pairwise:
                perm_fg_fret = {cand_ks[j]: float(front_notes[i][1]) for i, j in zip(ri_idx, ci_idx)}
                s_perm += _pairwise_rel_fret_score(perm_fg_fret, skel)
            for fk in ("1", "2", "3", "4"):
                if fk not in perm_matched and skel[fk]["on_board"]:
                    s_perm -= 0.95
        else:
            s_perm = s_named - 0.5

        vis_sc = max(s_named, s_perm - 0.7)
    else:
        vis_sc = 0.0

    # 3) Thumb rule on E6 with pad offset (+0.85 fret from nail tip)
    if frets[0] > 0 and fg[0] == "T":
        vis_t = skel["T"]
        if vis_t["v"] >= 0.20:
            vis_sc -= 4.0
        else:
            df_t = frets[0] - (vis_t["f_c"] + 0.85)
            t_bonus = 0.28 if (-0.65 <= vis_t["v"] <= 0.15) else 0.12
            vis_sc += _df_pen(df_t, sig=0.90, cap_c=1.20) + t_bonus

    return float(vis_sc)


def score_grip_vision_detail(g, skel):
    """Score playable grip g against raw Z=0 WiLoR skeleton across all valid fingerings."""
    frets = g["frets"]
    fgs = g.get("fingerings") or [g["fingers"]]
    best_sc = -9999.0
    best_fg = fgs[0]
    for fg in fgs:
        sc = _score_single_fingering(frets, fg, skel)
        if sc > best_sc:
            best_sc = sc
            best_fg = fg

    # 4) Open string rule (V6): only penalize an open string if an UNASSIGNED (or flat-barre)
    # finger clearly on the fretboard past the nut (f_c >= 0.55) sits right on that string.
    assigned_fks = {fk for s, fk in enumerate(best_fg) if frets[s] > 0 and fk in ("1", "2", "3", "4")}
    open_pen = 0.0
    for s in range(6):
        if frets[s] == 0:
            for fk in ("1", "2", "3", "4"):
                vis = skel[fk]
                if not vis["on_board"] or vis["f_c"] < 0.55:
                    continue
                if fk in assigned_fks and not vis.get("is_flat", False):
                    continue
                if abs((vis["v"] + V_PADS[fk]) - STR_V[s]) < 0.07:
                    open_pen -= 0.75
                    break
    best_sc += max(-1.50, open_pen)

    return float(best_sc), best_fg


def best_fingering_for_grip(g, skel):
    return score_grip_vision_detail(g, skel)[1]


def score_grip_vision(g, skel):
    return score_grip_vision_detail(g, skel)[0]


def score_grip_audio(g, aud_item, role):
    Zb, Zf = aud_item["Z_bass"], aud_item["Z_full"]
    PCb, PCf = aud_item["PC_bass"], aud_item["PC_full"]

    midi_notes = [m for m in g["midi"] if 40 <= m <= 76]
    if not midi_notes:
        return -5.0

    # 1) Exact bass-note match in low register (MIDI 40..56) after resonance cancellation
    bm = g["bass_midi"]
    bass_exact = float(Zb[bm - 36]) if 40 <= bm <= 56 else 0.0
    bass_pc_m = float(PCb[bm % 12])
    low_chord_hit = max([float(Zb[m - 36]) for m in midi_notes if 40 <= m <= 56] or [0.0])
    bass_sc = 0.70 * max(bass_exact, 0.75 * bass_pc_m) + 0.30 * low_chord_hit

    # 2) Top-2 sounding chord-tone evidence in full band
    tone_ev = sorted(
        [max(float(Zf[m - 36]), 0.65 * float(PCf[m % 12])) for m in midi_notes],
        reverse=True,
    )
    top2_ev = float(np.mean(tone_ev[:min(2, len(tone_ev))]))

    # 3) Positive explanation across strong bass (MIDI 40..56) and full (MIDI 40..76) bins
    strong_b = [m for m in range(4, 21) if Zb[m] >= 0.45]
    if strong_b:
        exp_b = sum(float(Zb[m]) for m in strong_b if (36 + m) % 12 in g["pcs"]) / sum(float(Zb[m]) for m in strong_b)
    else:
        exp_b = 0.0
    strong_f = [m for m in range(4, 41) if Zf[m] >= 0.38]
    if strong_f:
        exp_f = sum(float(Zf[m]) for m in strong_f if (36 + m) % 12 in g["pcs"]) / sum(float(Zf[m]) for m in strong_f)
    else:
        exp_f = 0.0

    w_bass = 1.60 if role == "boom" else 1.05
    return float(w_bass * bass_sc + 0.85 * top2_ev + 0.70 * exp_b + 1.15 * exp_f)


def _finalize_candidates(cands, temp=1.2, keep_n=60):
    cands.sort(key=lambda z: -z[0])
    top_c = cands[:keep_n]
    sc_arr = np.array([z[0] for z in top_c], dtype=np.float64)
    sc_arr = np.exp((sc_arr - np.max(sc_arr)) / temp)
    probs = sc_arr / np.sum(sc_arr)

    ranked = []
    for i in range(len(top_c)):
        tot_i, sv_i, sa_i, kp_i, g_i, fg_i = top_c[i]
        g_copy = dict(g_i)
        g_copy["fingers"] = list(fg_i)
        g_copy["kp"] = float(kp_i)
        g_copy["tot"] = float(tot_i)
        ranked.append((float(probs[i]), float(sv_i), float(sa_i), g_copy))

    marg = np.zeros((6, 18), dtype=np.float64)
    p_mute = np.zeros(6, dtype=np.float64)
    for pr, _, _, g in ranked:
        for s in range(6):
            f = g["frets"][s]
            if f < 0:
                p_mute[s] += pr
            elif f < 18:
                marg[s, f] += pr

    return ranked, marg, p_mute


def solve_frame(grips, skel, f_win_lo, f_win_hi, aud_item, role, aud_weight=1.40, key_pc=9, is_minor=False, return_raw=False):
    min_v = min(skel[k]["v"] for k in ("1", "2", "3", "4"))
    vis_w = max(0.25, 1.0 - 5.0 * max(0.0, -0.45 - min_v)) if aud_weight > 0.0 else 1.0
    cands = []
    for g in grips:
        pos_f = [f for f in g["frets"] if f > 0]
        if not pos_f:
            continue
        if min(pos_f) < f_win_lo - 3 or max(pos_f) > f_win_hi + 3:
            continue
        if f_win_lo >= 5 and (0 in g["frets"]):
            continue
        sv, best_fg = score_grip_vision_detail(g, skel)
        kp = key_harmonic_prior(g, key_pc, is_minor=is_minor)
        if aud_weight == 0.0 or aud_item is None:
            sa = 0.0
        elif "P_midi" in aud_item:
            from neural_amt import score_grip_neural_amt
            sa = score_grip_neural_amt(g, aud_item, role)
        else:
            sa = score_grip_audio(g, aud_item, role)
        tot = vis_w * sv + kp + aud_weight * sa + g["prior"]
        cands.append((tot, sv, sa, kp, g, best_fg))

    if return_raw:
        return cands
    return _finalize_candidates(cands)


def _measure_beat_base(bname):
    parts = bname.split()
    if len(parts) >= 2:
        return parts[0], parts[1].rstrip("&")
    return bname, ""


def compute_boom_chik_stillness(frames_gray, hdata_f, neck_band, beat_frames):
    """Measure visual left-hand stillness between each same-beat BOOM -> CHIK pair.
    Returns dict mapping chik_idx -> (s_still in [0, 1], p90_flow_px, max_df, med_df).
    Uses fretboard-band DIS optical flow + WiLoR finger-fret displacement so wrist wobble
    below the neck and chunk-seam exposure shifts never masquerade as chord changes.
    Supports both canonical (list frames + poly masks + static neck_band) and gimbaled
    (dict frames/masks/neck_band keyed by frame index).
    """
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    pair_motion = {}
    for idx in range(1, len(beat_frames)):
        b0, f0, r0, s0, _, _ = beat_frames[idx - 1]
        b1, f1, r1, s1, _, _ = beat_frames[idx]
        if r0 != "boom" or r1 != "chik" or _measure_beat_base(b0) != _measure_beat_base(b1):
            continue
        raw0 = hdata_f[f0]
        raw1 = hdata_f[f1]
        hm0 = (raw0 > 0) if isinstance(raw0, np.ndarray) else (decode_mask(raw0) > 0)
        hm1 = (raw1 > 0) if isinstance(raw1, np.ndarray) else (decode_mask(raw1) > 0)
        nb = (neck_band[f0] | neck_band[f1]) if isinstance(neck_band, dict) else neck_band
        hm_b = (hm0 | hm1) & nb
        if hm_b.sum() > 80:
            fl = dis.calc(frames_gray[f0], frames_gray[f1], None)
            p90_fl = float(np.percentile(np.hypot(fl[..., 0], fl[..., 1])[hm_b], 90))
        else:
            p90_fl = 0.0
        dfs = [abs(s1[fk]["f_c"] - s0[fk]["f_c"]) for fk in ("1", "2", "3", "4")]
        max_df = float(max(dfs))
        med_df = float(np.median(dfs))
        s_fl = float(np.clip((32.0 - p90_fl) / (32.0 - 8.0), 0.0, 1.0))
        s_mx = float(np.clip((0.90 - max_df) / (0.90 - 0.30), 0.0, 1.0))
        s_md = float(np.clip((0.60 - med_df) / (0.60 - 0.15), 0.0, 1.0))
        s_still = float((0.55 * s_fl + 0.45 * s_md) * (0.35 + 0.65 * s_mx))
        pair_motion[idx] = (s_still, p90_fl, max_df, med_df)
    return pair_motion


def compute_inter_beat_motion(frames_gray, hdata_f, neck_band, beat_frames):
    """Measure visual left-hand stillness between EVERY consecutive beat (idx-1 -> idx),
    including across beat & bar boundaries (e.g. Beat 1& -> Beat 2, Beat 4& -> next bar Beat 1).
    Returns dict mapping idx -> (s_still in [0, 1], p90_flow_px, max_df, med_df).
    """
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    edge_motion = {}
    for idx in range(1, len(beat_frames)):
        _, f0, _, s0, _, _ = beat_frames[idx - 1]
        _, f1, _, s1, _, _ = beat_frames[idx]
        raw0 = hdata_f[f0]
        raw1 = hdata_f[f1]
        hm0 = (raw0 > 0) if isinstance(raw0, np.ndarray) else (decode_mask(raw0) > 0)
        hm1 = (raw1 > 0) if isinstance(raw1, np.ndarray) else (decode_mask(raw1) > 0)
        nb = (neck_band[f0] | neck_band[f1]) if isinstance(neck_band, dict) else neck_band
        hm_b = (hm0 | hm1) & nb
        if hm_b.sum() > 80 and f0 != f1:
            fl = dis.calc(frames_gray[f0], frames_gray[f1], None)
            p90_fl = float(np.percentile(np.hypot(fl[..., 0], fl[..., 1])[hm_b], 90))
        else:
            p90_fl = 0.0
        dfs = [abs(s1[fk]["f_c"] - s0[fk]["f_c"]) for fk in ("1", "2", "3", "4")]
        max_df = float(max(dfs))
        med_df = float(np.median(dfs))
        s_fl = float(np.clip((32.0 - p90_fl) / (32.0 - 8.0), 0.0, 1.0))
        s_mx = float(np.clip((0.90 - max_df) / (0.90 - 0.30), 0.0, 1.0))
        s_md = float(np.clip((0.60 - med_df) / (0.60 - 0.15), 0.0, 1.0))
        s_still = float((0.55 * s_fl + 0.45 * s_md) * (0.35 + 0.65 * s_mx))
        edge_motion[idx] = (s_still, p90_fl, max_df, med_df)
    return edge_motion


_DOM_QUALS = {"7", "9", "13", "7b9", "7#9", "7#5", "7b5", "aug"}
_DIM_QUALS = {"dim7", "m7b5"}
_MIN_QUALS = {"m", "m7", "m6", "m9", "m6/9"}
_MAJ_QUALS = {"", "6", "6/9", "maj7", "maj9"}


def _chord_transition_bonus(ga, gb, s_still=None, med_df=None):
    """GuitarSet-validated chord-to-chord musical flow + cross-beat hand continuity bonus.
    Combines: (1) visual hand stillness across beat boundaries, (2) stepwise walking bass &
    fourth/fifth bass motion, and (3) classic swing/folk harmonic resolutions (V7->I, dim7->I, ii->V7).
    """
    sc = 0.0
    fa = tuple(ga["frets"])
    fb = tuple(gb["frets"])
    ra, qa = ga["root_pc"], ga["quality"]
    rb, qb = gb["root_pc"], gb["quality"]

    # 1) Visual hand continuity across beat boundaries
    if s_still is not None:
        if s_still >= 0.45:
            if fa == fb:
                sc += 1.90 * s_still
            elif ra == rb and qa == qb:
                sc += 1.05 * s_still
            elif ra == rb:
                sc += 0.45 * s_still
        elif s_still >= 0.15:
            if fa == fb:
                sc += 0.90 * s_still
            elif ra == rb and qa == qb:
                sc += 0.45 * s_still
        elif med_df is not None and med_df >= 1.8 and fa == fb:
            sc -= 0.80
    else:
        if fa == fb:
            sc += 0.55
        elif ra == rb and qa == qb:
            sc += 0.35
        elif ra == rb:
            sc += 0.20

    # 2) Walking bass & smooth bass voice-leading
    db = abs(gb["bass_midi"] - ga["bass_midi"])
    if db == 0:
        if ra == rb:
            sc += 0.15
    elif db == 1:
        sc += 0.38  # chromatic half-step walking bass (e.g. D -> C#, G -> G# -> A)
    elif db == 2:
        sc += 0.30  # diatonic whole-step walking bass (e.g. C# -> B -> A)
    elif db in (5, 7):
        sc += 0.28  # 4th / 5th bass motion (E -> A, A -> D, D -> G)
    elif db >= 9 and (s_still is None or s_still > 0.25):
        sc -= 0.18

    # 3) Classic swing / folk harmonic resolutions
    if ra != rb:
        d_root = (rb - ra) % 12
        if d_root == 5 and qa in _DOM_QUALS:
            sc += 0.48  # V7 -> I / i (E7 -> A, A7 -> D, B7 -> E7)
        elif d_root == 1 and qa in _DIM_QUALS:
            sc += 0.48  # dim7 -> I up a half-step (G#dim7 -> A)
        elif d_root == 1 and qb in _DIM_QUALS and qa in (_MAJ_QUALS | _MIN_QUALS | _DOM_QUALS):
            sc += 0.30  # diatonic -> chromatic passing dim7 up a half-step (G6 -> G#dim7, A7 -> A#dim7)
        elif d_root == 11 and qa in _DOM_QUALS:
            sc += 0.32  # tritone-sub dominant down a half-step (Bb7 -> A)
        elif d_root == 5 and qa in _MIN_QUALS:
            sc += 0.30  # ii -> V7, vi -> ii (Bm -> E7, F#m -> Bm)
        elif d_root == 2 and qa in _MAJ_QUALS and qb in _DOM_QUALS:
            sc += 0.25  # IV -> V7 (D -> E7, G -> A7)
        elif d_root in (5, 7) and qa in _MAJ_QUALS and qb in (_MAJ_QUALS | _DOM_QUALS):
            sc += 0.15  # I -> IV, I -> V
    return sc


def _forward_backward_flow(node_cands_list, edge_motions, temp=1.2, top_k=24, trans_scale=0.85):
    """Exact log-space Forward-Backward (sum-product) smoothing across an entire clip's beat chain.
    Preserves full calibrated marginal probabilities for top-K runner-ups while resolving blurry/noisy
    beats using visual hand continuity, walking bass lines, and harmonic flow.
    """
    T = len(node_cands_list)
    if T <= 1 or trans_scale <= 0.0:
        return node_cands_list

    nodes = [sorted(c, key=lambda x: -x[0])[:top_k] for c in node_cands_list]
    em = [np.array([x[0] / temp for x in nd], dtype=np.float64) for nd in nodes]

    Ms = []
    for t in range(1, T):
        prev_nd = nodes[t - 1]
        cur_nd = nodes[t]
        mot = edge_motions[t] if (edge_motions is not None and t < len(edge_motions)) else None
        s_st = mot[0] if mot is not None else None
        m_df = mot[3] if (mot is not None and len(mot) > 3) else None
        M = np.zeros((len(prev_nd), len(cur_nd)), dtype=np.float64)
        for i, xa in enumerate(prev_nd):
            ga = xa[4]
            for j, xb in enumerate(cur_nd):
                M[i, j] = (trans_scale / temp) * _chord_transition_bonus(ga, xb[4], s_still=s_st, med_df=m_df)
        Ms.append(M)

    alpha = [em[0].copy()]
    for t in range(1, T):
        prev = alpha[t - 1][:, None] + Ms[t - 1]
        mx = np.max(prev, axis=0)
        a_t = em[t] + mx + np.log(np.sum(np.exp(prev - mx[None, :]), axis=0) + 1e-30)
        a_t -= np.max(a_t)
        alpha.append(a_t)

    beta = [None] * T
    beta[T - 1] = np.zeros(len(nodes[T - 1]), dtype=np.float64)
    for t in range(T - 2, -1, -1):
        nxt = Ms[t] + (em[t + 1] + beta[t + 1])[None, :]
        mx = np.max(nxt, axis=1)
        b_t = mx + np.log(np.sum(np.exp(nxt - mx[:, None]), axis=1) + 1e-30)
        b_t -= np.max(b_t)
        beta[t] = b_t

    out = []
    for t in range(T):
        post = temp * (alpha[t] + beta[t])
        post -= float(np.max(post)) - float(nodes[t][0][0])
        out.append([(float(post[j]), x[1], x[2], x[3], x[4], x[5]) for j, x in enumerate(nodes[t])])
    return out


def solve_sequence(grips, beat_frames, aud, key_pc=9, is_minor=False, key_specs=None, aud_weight=1.40, pair_motion=None, inter_motion=None, use_flow=True, skeleton_bias_fns=None):
    """Solve all beats jointly in two stages:
    Stage 1 (Intra-beat BOOM <-> CHIK):
      - When hand is STILL between BOOM and CHIK (s_still >= 0.50), fuse BOOM bass + CHIK treble
        into ONE shared chord node.
      - When hand shifts slightly (0.15 <= s_still < 0.50), apply soft bidirectional message passing.
    Stage 2 (Clip-wide Chord-to-Chord Musical Flow):
      - Exact Forward-Backward inference across all consecutive beats/bars using cross-beat hand
        stillness, walking bass voice-leading, and classic swing/folk harmonic resolutions.
    """
    temp = 1.2
    raw_all = []
    for i_bf, (bname, fi, role, skel, fw_lo, fw_hi) in enumerate(beat_frames):
        aud_item = None if (aud_weight == 0.0 or aud is None) else aud[fi]
        kp_i, im_i = key_specs[i_bf] if key_specs is not None else (key_pc, is_minor)
        raw_cands = solve_frame(grips, skel, fw_lo, fw_hi, aud_item, role, aud_weight=aud_weight, key_pc=kp_i, is_minor=im_i, return_raw=True)
        if skeleton_bias_fns is not None and i_bf < len(skeleton_bias_fns) and skeleton_bias_fns[i_bf] is not None:
            sfn = skeleton_bias_fns[i_bf]
            raw_cands = [(tot + (sb := sfn(g)), sv, sa, kp + sb, g, fg) for (tot, sv, sa, kp, g, fg) in raw_cands]
        raw_all.append(raw_cands)

    # Stage 1: build logical chord nodes (held BOOM+CHIK pairs share one node; others stay individual)
    # Each node entry: {"beats": [idx,...], "cands_list": [cands_for_first_beat, ...], "start_idx": idx0, "end_idx": idx1}
    chain_nodes = []
    idx = 0
    while idx < len(beat_frames):
        is_pair = (
            aud_weight > 0.0
            and idx + 1 < len(beat_frames)
            and beat_frames[idx][2] == "boom"
            and beat_frames[idx + 1][2] == "chik"
            and _measure_beat_base(beat_frames[idx][0]) == _measure_beat_base(beat_frames[idx + 1][0])
        )
        if is_pair:
            if pair_motion is not None and (idx + 1) in pair_motion:
                s_still, p90_fl, max_df, med_df = pair_motion[idx + 1]
            else:
                s_still, p90_fl, max_df, med_df = 0.35, 18.0, 0.5, 0.25

            cands_b = sorted(raw_all[idx], key=lambda x: x[0], reverse=True)
            cands_c = sorted(raw_all[idx + 1], key=lambda x: x[0], reverse=True)

            if s_still >= 0.50:
                map_b = {tuple(x[4]["frets"]): x for x in cands_b}
                map_c = {tuple(x[4]["frets"]): x for x in cands_c}
                common = set(map_b.keys()) & set(map_c.keys())
                if common:
                    fi_b = beat_frames[idx][1]
                    fi_c = beat_frames[idx + 1][1]
                    aud_b = aud[fi_b] if aud is not None else None
                    aud_c = aud[fi_c] if aud is not None else None
                    use_fused_amt = (
                        aud_b is not None and aud_c is not None
                        and "P_midi" in aud_b and "P_midi" in aud_c
                    )
                    if use_fused_amt:
                        from neural_amt import fuse_boom_chik_amt, score_grip_neural_amt
                        aud_fused = fuse_boom_chik_amt(aud_b, aud_c)
                        min_vb = min(beat_frames[idx][3][k]["v"] for k in ("1", "2", "3", "4"))
                        min_vc = min(beat_frames[idx + 1][3][k]["v"] for k in ("1", "2", "3", "4"))
                        vw_b = max(0.25, 1.0 - 5.0 * max(0.0, -0.45 - min_vb))
                        vw_c = max(0.25, 1.0 - 5.0 * max(0.0, -0.45 - min_vc))
                    joint_b, joint_c = [], []
                    for fk in common:
                        tb, svb, sab, kpb, gb, fgb = map_b[fk]
                        tc, svc, sac, kpc, gc, fgc = map_c[fk]
                        if use_fused_amt:
                            sa_f = score_grip_neural_amt(gb, aud_fused, "fused")
                            sv_avg = 0.5 * (vw_b * svb + vw_c * svc)
                            j_tot = 1.20 * sv_avg + 1.45 * aud_weight * sa_f + kpb + gb["prior"]
                            joint_b.append((j_tot, svb, sa_f, kpb, gb, fgb))
                            joint_c.append((j_tot, svc, sa_f, kpc, gc, fgc))
                        else:
                            j_tot = 0.5 * (tb + tc) + 0.35 * (tb + tc - 2.0 * (kpb + gb["prior"]))
                            joint_b.append((j_tot, svb, sab, kpb, gb, fgb))
                            joint_c.append((j_tot, svc, sac, kpc, gc, fgc))
                    # Held pair is ONE shared logical node in Stage 2 so boom & chik stay locked!
                    chain_nodes.append({
                        "shared": True,
                        "beats": [idx, idx + 1],
                        "cands": joint_b,
                        "cands_pair_c": {tuple(x[4]["frets"]): x for x in joint_c},
                        "start_idx": idx,
                        "end_idx": idx + 1,
                    })
                    idx += 2
                    continue

            rb_same = 2.40 * s_still if s_still >= 0.15 else 0.0
            rb_chord = 1.20 * s_still if s_still >= 0.15 else 0.0
            if s_still < 0.05 and med_df >= 1.5:
                rb_same = -1.20

            top_b = cands_b[:30]
            top_c = cands_c[:30]

            if abs(rb_same) > 1e-4 or abs(rb_chord) > 1e-4:
                def msg_pass(src_cands, nbr_top):
                    m_nbr = nbr_top[0][0]
                    nbr_info = [
                        (math.exp((nt[0] - m_nbr) / temp), tuple(nt[4]["frets"]), (nt[4]["root_pc"], nt[4]["quality"]))
                        for nt in nbr_top
                    ]
                    out_cands = []
                    for tot, sv, sa, kp, g, best_fg in src_cands:
                        fk = tuple(g["frets"])
                        rq = (g["root_pc"], g["quality"])
                        acc = 0.0
                        for w_n, fk_n, rq_n in nbr_info:
                            if fk_n == fk:
                                rb = rb_same
                            elif rq_n == rq:
                                rb = rb_chord
                            else:
                                rb = 0.0
                            acc += w_n * math.exp(rb / temp)
                        t_bonus = temp * math.log(max(1e-12, acc))
                        out_cands.append((tot + t_bonus, sv, sa, kp, g, best_fg))
                    return out_cands

                marg_b = msg_pass(cands_b, top_c)
                marg_c = msg_pass(cands_c, top_b)
            else:
                marg_b, marg_c = cands_b, cands_c

            chain_nodes.append({"shared": False, "beats": [idx], "cands": marg_b, "start_idx": idx, "end_idx": idx})
            chain_nodes.append({"shared": False, "beats": [idx + 1], "cands": marg_c, "start_idx": idx + 1, "end_idx": idx + 1})
            idx += 2
        else:
            chain_nodes.append({"shared": False, "beats": [idx], "cands": raw_all[idx], "start_idx": idx, "end_idx": idx})
            idx += 1

    # Stage 2: Clip-wide Exact Forward-Backward Chord-to-Chord Musical Flow
    node_cands = [nd["cands"] for nd in chain_nodes]
    if use_flow and aud_weight > 0.0 and len(chain_nodes) > 1:
        edge_motions = [None] * len(chain_nodes)
        for t in range(1, len(chain_nodes)):
            b_prev = chain_nodes[t - 1]["end_idx"]
            b_cur = chain_nodes[t]["start_idx"]
            if inter_motion is not None and b_cur in inter_motion and b_cur == b_prev + 1:
                edge_motions[t] = inter_motion[b_cur]
            else:
                # Fallback: WiLoR finger-fret displacement directly from beat_frames
                s0 = beat_frames[b_prev][3]
                s1 = beat_frames[b_cur][3]
                dfs = [abs(s1[fk]["f_c"] - s0[fk]["f_c"]) for fk in ("1", "2", "3", "4")]
                max_df = float(max(dfs))
                med_df = float(np.median(dfs))
                s_mx = float(np.clip((0.90 - max_df) / (0.90 - 0.30), 0.0, 1.0))
                s_md = float(np.clip((0.60 - med_df) / (0.60 - 0.15), 0.0, 1.0))
                edge_motions[t] = (float(s_md * (0.35 + 0.65 * s_mx)), 0.0, max_df, med_df)
        node_cands = _forward_backward_flow(node_cands, edge_motions, temp=temp, top_k=24, trans_scale=0.85)

    results = [None] * len(beat_frames)
    for nd, smoothed in zip(chain_nodes, node_cands):
        if nd["shared"]:
            ib, ic = nd["beats"]
            results[ib] = _finalize_candidates(smoothed, temp=temp)
            # Re-attach CHIK's own visual sv & fingering while sharing the exact smoothed joint score
            map_c = nd["cands_pair_c"]
            smoothed_c = []
            for tot, svb, saf, kpb, gb, fgb in smoothed:
                fk = tuple(gb["frets"])
                if fk in map_c:
                    _, svc, _, kpc, gc, fgc = map_c[fk]
                    smoothed_c.append((tot, svc, saf, kpc, gc, fgc))
                else:
                    smoothed_c.append((tot, svb, saf, kpb, gb, fgb))
            results[ic] = _finalize_candidates(smoothed_c, temp=temp)
        else:
            results[nd["beats"][0]] = _finalize_candidates(smoothed, temp=temp)
    return results


def draw_panel1_skeleton(fr, skel, bt, H_canon, tw=380, th=180):
    vis = fr.copy()
    wN, w12 = bt["wNut"], bt["w12"]
    for s in range(6):
        pa = apply_H_pts(H_canon, np.float32([pl(0.0, STR_V[s], wN, w12)]))[0]
        pb = apply_H_pts(H_canon, np.float32([pl(float(uOf(16)), STR_V[s], wN, w12)]))[0]
        cv2.line(vis, tuple(pa.astype(int)), tuple(pb.astype(int)), (255, 220, 140), 1, cv2.LINE_AA)
    for fn, _, _ in FINGERS:
        info = skel[fn]
        pt = tuple(info["px"].astype(int))
        cv2.circle(vis, pt, 7, info["bgr"], -1, cv2.LINE_AA)
        cv2.circle(vis, pt, 7, (10, 10, 10), 1, cv2.LINE_AA)
        cv2.putText(vis, fn, (pt[0] - 4, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 10, 10), 2, cv2.LINE_AA)
    return cv2.resize(vis[110:440, 140:910], (tw, th), interpolation=cv2.INTER_AREA)


def draw_panel2_prob_tab(ranked, marg, p_mute, role, tw=330, th=180, vision_only=False):
    """Standard Tab Probability Diagram (Nut LEFT, High e1 TOP -> Low E6 BOTTOM)."""
    im = np.full((th, tw, 3), (18, 20, 25), np.uint8)
    top_g = ranked[0][3]
    active_fs = [f for s in range(6) for f in range(1, 17) if marg[s, f] >= 0.12]
    f_lo = 0 if (not active_fs or min(active_fs) <= 3) else max(1, min(active_fs) - 1)
    f_hi = min(15, max(f_lo + 5, (max(active_fs) + 1) if active_fs else 6))
    n_f = max(1, f_hi - f_lo)

    xL, xR, yT, yB = 34, tw - 16, 28, th - 24
    cv2.rectangle(im, (xL, yT), (xR, yB), (36, 44, 60), -1)
    cv2.rectangle(im, (xL, yT), (xR, yB), (130, 145, 165), 1)
    fx = lambda fv: int(round(xL + (fv - f_lo) / n_f * (xR - xL)))
    sy = lambda s: int(round(yT + (0.08 + 0.84 * ((5 - s) / 5.0)) * (yB - yT)))  # e1 TOP -> E6 BOTTOM

    for f in range(f_lo, f_hi + 1):
        x = fx(f)
        cv2.line(im, (x, yT), (x, yB), (235, 240, 245) if f == 0 else (115, 122, 130), 3 if f == 0 else 1)
        if f > f_lo:
            xm = int(round(0.5 * (fx(f - 1) + x)))
            if f in (3, 5, 7, 9, 12, 15):
                cv2.circle(im, (xm, (yT + yB) // 2), 3, (140, 148, 160), -1, cv2.LINE_AA)
            cv2.putText(im, str(f), (xm - 5, th - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 180, 190), 1, cv2.LINE_AA)

    for s in range(6):
        y = sy(s)
        cv2.line(im, (xL, y), (xR, y), (165, 175, 190), 2 if s <= 1 else 1)
        cv2.putText(im, STR_NAMES[s][0], (10, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 180, 190), 1, cv2.LINE_AA)
        if p_mute[s] >= 0.50:
            cv2.putText(im, "x", (xL - 12, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 130, 240), 1, cv2.LINE_AA)

    col = (70, 200, 255) if role == "boom" else (110, 255, 175)
    for s in range(6):
        for f in range(17):
            p = float(marg[s, f])
            if p < 0.12:
                continue
            py = sy(s)
            if f == 0:
                px = xL - 8
                r = int(round(4 + 4 * p))
                ov = im.copy(); cv2.circle(ov, (px, py), r, col, 2, cv2.LINE_AA)
                im = cv2.addWeighted(ov, min(0.95, 0.25 + 0.75 * p), im, max(0.05, 0.75 - 0.75 * p), 0)
            elif f_lo < f <= f_hi:
                px = int(round(0.5 * (fx(f - 1) + fx(f))))
                r = int(round(5 + 6 * p))
                ov = im.copy(); cv2.circle(ov, (px, py), r + 4, col, -1, cv2.LINE_AA)
                im = cv2.addWeighted(ov, 0.28 * p, im, 1.0 - 0.28 * p, 0)
                ov2 = im.copy(); cv2.circle(ov2, (px, py), r, col, -1, cv2.LINE_AA)
                im = cv2.addWeighted(ov2, min(0.96, 0.20 + 0.80 * p), im, max(0.04, 0.80 - 0.80 * p), 0)
                fg_lbl = top_g["fingers"][s] if top_g["frets"][s] == f else ""
                if fg_lbl and p >= 0.32:
                    cv2.putText(im, fg_lbl, (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (10, 12, 16), 2, cv2.LINE_AA)

    p2_hdr = "VISION-ONLY PROBS" if vision_only else "MARGINAL PROBS"
    cv2.putText(im, f"{p2_hdr} | TOP: {top_g['name']} ({int(round(ranked[0][0]*100))}%)", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
    return im


def draw_panel3_scoreboard(bname, fi, role, ranked, aud_item, tw=440, th=180, vision_only=False):
    im = np.full((th, tw, 3), (18, 20, 25), np.uint8)
    cv2.putText(im, f"{bname} (f={fi}, {role.upper()}) TOP-4 GRIPS", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 250), 1, cv2.LINE_AA)
    y = 44
    for r_i, (pr, sv, sa, g) in enumerate(ranked[:4]):
        tab_str = "-".join("x" if x < 0 else str(x) for x in g["frets"])
        col = (110, 255, 175) if r_i == 0 else ((180, 210, 240) if r_i == 1 else (140, 150, 165))
        sc_txt = f"[vis={sv:+.2f}]" if vision_only else f"[v={sv:+.1f} a={sa:+.1f}]"
        line = f"#{r_i+1} {pr*100:4.1f}%  {g['name']:8s} {tab_str:13s} {sc_txt}"
        cv2.putText(im, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
        y += 24

    cv2.line(im, (10, th - 36), (tw - 10, th - 36), (50, 56, 68), 1)
    if vision_only or aud_item is None:
        aud_txt = "Audio: OFF (pure WiLoR skeleton + 660-grip dict)"
    else:
        S_b = aud_item["S_beat"]
        sub = S_b[4:42]
        top_m = np.argsort(sub)[::-1][:5]
        aud_txt = "Audio: " + " ".join(f"{NOTE_NAMES[(40+m)%12]}{(40+m)//12-1}({sub[m]:.2f})" for m in top_m)
    cv2.putText(im, aud_txt, (10, th - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 205, 255), 1, cv2.LINE_AA)
    return im


def main():
    vision_only = "--vision-only" in sys.argv
    grips = build_playable_grip_dictionary()
    print(f"Built playable guitar grip dictionary: {len(grips)} unique grips (incl. E7 x-7-6-7-5-x!) | vision_only={vision_only}", flush=True)

    raw = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])
    rec = recs[1]; clip = rec["hdClips"][0]; bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    H_canon = H_from_row(clip["aiCanonPose"], wN, w12)
    H_inv = np.linalg.inv(H_canon)
    neck_core = poly_fill_mask(H_canon, None, wN, w12, -0.04, float(uOf(20.5)), -0.13, 1.17) > 0

    aud = None if vision_only else extract_soft_audio_cqt(REPO + rec["audio"]["guitar"], TARGET_BEATS)

    model = WiLor(
        mano_model_path=WILOR_DIR + "MANO_RIGHT_clean.pkl",
        mano_mean_path=WILOR_DIR + "mano_mean_params.npz",
        focal_length=5000, image_size=256,
    )
    model.load_state_dict(torch.load(WILOR_DIR + "wilor_final.ckpt", map_location="cpu", weights_only=False)["state_dict"], strict=False)
    model.eval()

    cap = cv2.VideoCapture(REPO + clip["aiSrc"].split("?")[0])
    hdata = json.load(open(REPO + "data/hands/sk1_ai.json"))

    rows = []
    for bname, fi, role, t0, t1 in TARGET_BEATS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read(); assert ok
        hm = decode_mask(hdata["f"][fi])
        bb = hand_bbox_from_frame(hm, neck_core)
        kp2d = run_wilor_2d(model, fr, bb)
        skel, fw_lo, fw_hi = extract_wilor_skeleton(kp2d, H_inv, wN, w12)
        aud_item = None if vision_only else aud[fi]
        ranked, marg, p_mute = solve_frame(
            grips, skel, fw_lo, fw_hi, aud_item, role, aud_weight=0.0 if vision_only else 1.15
        )

        f_str = " ".join(f"{fn}:f{skel[fn]['f_bay']}({skel[fn]['v']:+.2f})" for fn, _, _ in FINGERS)
        print(f"\n=== {bname} (f={fi}, {role.upper()}) | WiLoR Z=0: {f_str} | win=[{fw_lo}..{fw_hi}] ===", flush=True)
        for ri, (pr, sv, sa, g) in enumerate(ranked[:5]):
            tab_str = "-".join("x" if x < 0 else str(x) for x in g["frets"])
            print(f"  #{ri+1} {pr*100:5.1f}%  {g['name']:9s} {tab_str:14s} (vis={sv:+5.2f}, aud={sa:+5.2f}, fam={g['family']})", flush=True)
        if fi == 283:
            e7_hits = [(ri+1, pr, sv, sa, g) for ri, (pr, sv, sa, g) in enumerate(ranked) if g["frets"] == [-1, 7, 6, 7, 5, -1]]
            print(f"  [SANITY CHECK f=283 E7 x-7-6-7-5-x]: {e7_hits}", flush=True)

        p1 = draw_panel1_skeleton(fr, skel, bt, H_canon)
        p2 = draw_panel2_prob_tab(ranked, marg, p_mute, role, vision_only=vision_only)
        p3 = draw_panel3_scoreboard(bname, fi, role, ranked, aud_item, vision_only=vision_only)
        cv2.rectangle(p1, (0, 0), (p1.shape[1], 22), (18, 20, 25), -1)
        cv2.putText(p1, f"{bname} (f={fi}) WiLoR Z=0 Skeleton", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack([p1, p2, p3]))
    cap.release()

    out_name = "sk1_grip_solver_vision_only.jpg" if vision_only else "sk1_grip_solver_poc.jpg"
    out_p = f"{ART}/{out_name}"
    cv2.imwrite(out_p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
    print("\nSaved", out_p, flush=True)


if __name__ == "__main__":
    main()
