#!/usr/bin/env python3
"""
Step 7: Audio-Only Fiddle + Guitar Voicing Pipeline
- Runs Guitab E25 (danmor/guitab) + ChordNet (chord_model.safetensors) on the
  Demucs htdemucs_6s isolated guitar stem.
- Maps polyphonic guitar notes + ChordNet harmony onto an authentic Swing /
  Gypsy-Jazz / Shetland 12-key guitar voicing library (movable 6th, m6, 7th,
  9th, m7, dim7, m7b5, thumb-over & open shapes) plus literal Guitab raw frets.
- Builds a self-contained mobile-ready HTML artifact with 3-stem Demucs switcher
  (Original Mix / Demucs Guitar / Demucs Violin), Audio-Consensus Wave Scrubber,
  interactive SVG fingerboard, 8th-note TAB, and Detected Grip Library.
"""

import base64
import json
import subprocess
import time
import wave as _wave
from pathlib import Path

import librosa
import numpy as np
from guitab.chords import suggest_chords
from guitab.inference import transcribe_file
from guitab.paths import DEFAULT_CHECKPOINT

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
OPEN_MIDI = [40, 45, 50, 55, 59, 64]

TEMPLATE_PATH = Path("/home/antigravity/pipeline/audio_only_template.html")
ARTIFACT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce"
)


def build_12key_swing_voicing_lib() -> list[tuple[str, list, bool, str]]:
    """Generate authentic movable Django/Gypsy-Jazz & Shetland swing voicings across all 12 keys."""
    lib = [
        # Open cowboy / folk-swing staples
        ("G",    [3, None, 0, 0, 0, 3],    False, "Open G"),
        ("G6",   [3, None, 2, 0, 0, 0],    False, "Open G6"),
        ("C",    [None, 3, 2, 0, 1, 0],    False, "Open C"),
        ("C6",   [None, 3, 2, 2, 1, 0],    False, "Open C6"),
        ("C7",   [None, 3, 2, 3, 1, None], False, "Open C7"),
        ("D",    [None, None, 0, 2, 3, 2], False, "Open D"),
        ("D7",   [None, None, 0, 2, 1, 2], False, "Open D7"),
        ("D/F#", [2, None, 0, 2, 3, None], True,  "Thumb-over D/F#"),
        ("A",    [None, 0, 2, 2, 2, 0],    False, "Open A"),
        ("A7",   [None, 0, 2, 0, 2, 0],    False, "Open A7"),
        ("Am",   [None, 0, 2, 2, 1, 0],    False, "Open Am"),
        ("Am7",  [None, 0, 2, 0, 1, 0],    False, "Open Am7"),
        ("E",    [0, 2, 2, 1, 0, None],    False, "Open E"),
        ("E7",   [0, 2, 0, 1, 0, None],    False, "Open E7"),
        ("Em",   [0, 2, 2, 0, 0, None],    False, "Open Em"),
        ("B7",   [None, 2, 1, 2, 0, None], False, "Open B7"),
    ]

    # Movable 6th-string root Django / Peerie Willie thumb-over shapes (frets 1..10)
    # E-string pitch at fret f: (40 + f) % 12
    for f in range(1, 11):
        r = NOTE_NAMES[(40 + f) % 12]
        # Movable Major (thumb over E): [f, None, f+2, f+1, f, None]
        lib.append((f"{r}",     [f, None, f + 2, f + 1, f, None], True,  f"Fret-{f} thumb-over {r}"))
        # Movable 6th (classic Django/Peerie Willie!): [f, None, f-1, f+1, f, None] (when f>=2)
        if f >= 2:
            lib.append((f"{r}6",  [f, None, f - 1, f + 1, f, None], True, f"Fret-{f} thumb-over {r}6"))
            lib.append((f"{r}m6", [f, None, f - 1, f, f, None],     True, f"Fret-{f} Django {r}m6"))
        # Movable 7th (thumb over E): [f, None, f, f+1, f, None]
        lib.append((f"{r}7",    [f, None, f, f + 1, f, None],     True,  f"Fret-{f} thumb-over {r}7"))
        # Movable Minor / m7: [f, None, f+2, f, f, None] & [f, None, f, f, f, None]
        lib.append((f"{r}m",    [f, None, f + 2, f, f, None],     True,  f"Fret-{f} thumb-over {r}m"))
        lib.append((f"{r}m7",   [f, None, f, f, f, None],         True,  f"Fret-{f} thumb-over {r}m7"))
        # Movable dim7 (Django signature!): [f, None, f-1, f, f-1, None] (when f>=2)
        if f >= 2:
            lib.append((f"{r}dim7", [f, None, f - 1, f, f - 1, None], True, f"Fret-{f} Django {r}dim7"))
        # Movable 6/9 (Django classic!): [f, f-1, f-1, f-1, f, None] (when f>=2)
        if f >= 2:
            lib.append((f"{r}6/9", [f, f - 1, f - 1, f - 1, f, None], True, f"Fret-{f} Django {r}6/9"))

    # Movable 5th-string root Django 9th & 7th & m6 shapes (frets 2..9)
    for f in range(2, 10):
        r = NOTE_NAMES[(45 + f) % 12]
        lib.append((f"{r}9",    [None, f, f - 1, f, f, None],     False, f"Fret-{f} Django {r}9"))
        lib.append((f"{r}7",    [None, f, f - 1, f, f - 2, None], False, f"Fret-{f} C7-shape {r}7"))
        lib.append((f"{r}m6",   [None, f, f - 2, f - 1, f - 2, None], False, f"Fret-{f} {r}m6"))
        lib.append((f"{r}m7b5", [None, f, f + 1, f, f + 1, None], False, f"Fret-{f} {r}m7b5"))

    return lib


VOICING_LIB = build_12key_swing_voicing_lib()


def voicing_pcs_and_bass(frets: list) -> tuple[set[int], int | None]:
    pcs = set()
    low = None
    for s_idx, f in enumerate(frets):
        if f is None:
            continue
        m = OPEN_MIDI[s_idx] + f
        pcs.add(m % 12)
        if low is None or m < low:
            low = m
    return pcs, (low % 12 if low is not None else None)


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def chord_root_pc(chord_name: str | None) -> int | None:
    if not chord_name or chord_name in ("?", "N.C."):
        return None
    base = chord_name.split("/")[0]
    for tok in ("C#", "Eb", "F#", "G#", "Ab", "Bb", "C", "D", "E", "F", "G", "A", "B"):
        if base.startswith(tok):
            return NOTE_NAMES.index({"Ab": "G#"}.get(tok, tok))
    return None


def chord_family(ch: str | None) -> str:
    if not ch:
        return "other"
    b = ch.split("/")[0]
    if "dim" in b:
        return "dim"
    if "m" in b and "maj" not in b:
        return "min"
    return "maj"


def match_swing_voicing(
    heard_pcs: set[int],
    bass_pc: int | None,
    chordnet_label: str | None,
    avg_fret: float | None,
) -> list[tuple[float, str, list, bool, str]]:
    cn_root = chord_root_pc(chordnet_label)
    cn_fam = chord_family(chordnet_label)
    scored = []
    for name, frets, thumb, style in VOICING_LIB:
        v_pcs, v_bass = voicing_pcs_and_bass(frets)
        if not v_pcs:
            continue
        overlap = len(heard_pcs & v_pcs)
        recall = overlap / max(1, len(heard_pcs))
        precision = overlap / len(v_pcs)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        score = f1 * 0.52
        if bass_pc is not None and v_bass == bass_pc:
            score += 0.22
        elif bass_pc is not None and bass_pc in v_pcs:
            score += 0.08

        v_root = chord_root_pc(name)
        v_fam = chord_family(name)
        if cn_root is not None and v_root == cn_root and v_fam == cn_fam:
            score += 0.24
            if chordnet_label and name.split("/")[0] == chordnet_label.replace("Ab", "G#"):
                score += 0.05

        # Gentle preference for fret zone near Guitab's detected neck position
        if avg_fret is not None:
            pos = [f for f in frets if f is not None and f > 0]
            if pos:
                dist = abs(float(np.mean(pos)) - avg_fret)
                score += max(0.0, 0.06 - dist * 0.01)

        if thumb:
            score += 0.02

        scored.append((round(min(0.99, score), 3), name, frets, thumb, style))

    scored.sort(key=lambda x: x[0], reverse=True)
    # Deduplicate same chord name keeping highest-scoring grip
    out, seen = [], set()
    for item in scored:
        k = (item[1], tuple(item[2]))
        if k not in seen:
            seen.add(k)
            out.append(item)
        if len(out) >= 5:
            break
    return out


def encode_mp3_b64(wav_path: Path, bitrate: str = "28k", sr: int = 22050) -> str:
    tmp = Path("/tmp/_ao_audio.mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-ac", "1", "-ar", str(sr), "-b:a", bitrate, str(tmp), "-loglevel", "error"],
        check=True,
    )
    raw = tmp.read_bytes()
    tmp.unlink(missing_ok=True)
    return "data:audio/mpeg;base64," + base64.b64encode(raw).decode("ascii")


def build_wave(wav_path: Path, num_bins: int = 240) -> tuple[float, list[int]]:
    with _wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    dur = n_frames / float(sr)
    dtype = np.int16 if sw == 2 else np.int32
    arr = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    edges = np.linspace(0, arr.size, num_bins + 1, dtype=int)
    rms = np.array([
        float(np.sqrt(np.mean(arr[edges[i]:edges[i + 1]] ** 2))) if edges[i + 1] > edges[i] else 0.0
        for i in range(num_bins)
    ], dtype=np.float32)
    p98 = max(float(np.percentile(rms, 98)), 1e-6)
    norm = np.clip((rms / p98) ** 0.72, 0.0, 1.0)
    return dur, [int(round(v * 100)) for v in norm]


def main() -> None:
    base = Path("/home/antigravity/audio4")
    mix_wav = base / "media/segment.wav"
    gtr_wav = base / "media/stems/guitar_isolated.wav"
    vln_wav = base / "media/stems/violin_other.wav"

    # 1. Guitab E25 polyphonic guitar transcription on Demucs isolated guitar stem
    t0 = time.time()
    notes = transcribe_file(str(DEFAULT_CHECKPOINT), gtr_wav, "cpu", {}, music_lm=None)
    out_notes = [{k: (float(v) if hasattr(v, "item") else v) for k, v in n.items()} for n in notes]
    (base / "data/guitab_notes.json").write_text(json.dumps({"notes": out_notes}))
    print(f"[audio4] Guitab E25 extracted {len(out_notes)} notes in {time.time()-t0:.1f}s", flush=True)

    # 2. Beat tracking + CQT chroma + ChordNet Viterbi chords
    y, sr = librosa.load(str(gtr_wav), sr=22050, mono=True)
    dur = len(y) / float(sr)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    tempo_val = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    print(f"[audio4] Tempo: {tempo_val:.1f} BPM | {len(beat_times)} beats | dur={dur:.1f}s", flush=True)

    chord_spans = suggest_chords(out_notes, np.array(beat_times, dtype=np.float64), np.array(beat_times[::4], dtype=np.float64), capo=0)
    print(f"[audio4] ChordNet ({len(chord_spans)} spans):", flush=True)
    for s, e, nm in chord_spans[:20]:
        print(f"    {s:5.1f}s..{e:5.1f}s -> {nm}")

    def get_cn(t):
        for s, e, nm in chord_spans:
            if s <= t <= e:
                return nm
        return None

    cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=512, n_bins=84, bins_per_octave=12, fmin=librosa.note_to_hz("E2")))
    chroma = librosa.feature.chroma_cqt(C=cqt, sr=sr, hop_length=512)
    chroma_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=512)

    bars = []
    agree_cnt = 0
    run_cnt = 0
    for bi in range(len(beat_times)):
        t_b0 = beat_times[bi]
        t_b1 = beat_times[bi + 1] if bi + 1 < len(beat_times) else min(dur, t_b0 + 60.0 / max(60.0, tempo_val))
        t_mid_b = 0.5 * (t_b0 + t_b1)
        for sub_i, (s0, s1) in enumerate([(t_b0, t_mid_b), (t_mid_b, t_b1)]):
            t_mid = 0.5 * (s0 + s1)
            m_num = (bi // 4) + 1
            beat_in_m = (bi % 4) + 1
            sub_in_m = (beat_in_m - 1) * 2 + sub_i + 1
            sub_lbl = f"{beat_in_m}" if sub_i == 0 else f"{beat_in_m}&"

            mask = (chroma_times >= s0) & (chroma_times < s1)
            ch_vec = chroma[:, mask].mean(axis=1) if np.any(mask) else np.zeros(12)
            if ch_vec.max() > 0:
                ch_vec = ch_vec / ch_vec.max()

            cn_chord = get_cn(t_mid)
            slot_onsets = [n for n in out_notes if (s0 - 0.04) <= n["onset"] <= (s1 - 0.02) and n["score"] >= 0.45]
            slot_ring = [n for n in out_notes if n["onset"] <= t_mid and n["offset"] >= (s0 + 0.03) and n["score"] >= 0.50]
            active = slot_onsets if slot_onsets else slot_ring

            beat_notes = [n for n in out_notes if (s0 - 0.25) <= n["onset"] <= (s1 + 0.20) and n["score"] >= 0.48]
            beat_pcs = {int(n["pitch"]) % 12 for n in beat_notes}

            if active:
                raw_frets = [None] * 6
                raw_sc = [0.0] * 6
                for n in active:
                    si = 6 - int(n["string"])
                    if 0 <= si <= 5 and n["score"] > raw_sc[si]:
                        raw_frets[si] = int(n["fret"])
                        raw_sc[si] = float(n["score"])

                pitches = sorted({int(n["pitch"]) for n in active})
                low_p = pitches[0]
                pcs = {p % 12 for p in pitches}
                mean_sc = float(np.mean([n["score"] for n in active]))
                notes_str = " ".join(midi_to_name(p) for p in pitches[:5])
                pos_frets = [int(n["fret"]) for n in active if int(n["fret"]) > 0]
                avg_fret = float(np.mean(pos_frets)) if pos_frets else None

                # Blend chroma with Guitab
                gt_ch = [0.0] * 12
                for n in active:
                    gt_ch[int(n["pitch"]) % 12] = max(gt_ch[int(n["pitch"]) % 12], float(n["score"]))
                ch_out = [round(min(1.0, 0.65 * gt_ch[i] + 0.35 * float(ch_vec[i])), 1) for i in range(12)]

                # Single-note run (either bass walk OR Django single-string solo run!)
                is_single = (len(slot_onsets) >= 1 and len({int(n["pitch"]) % 12 for n in slot_onsets}) == 1)
                if is_single:
                    best_n = max(slot_onsets, key=lambda n: n["score"])
                    r_frets = [None] * 6
                    r_frets[6 - int(best_n["string"])] = int(best_n["fret"])
                    cands = match_swing_voicing(beat_pcs or pcs, low_p % 12, cn_chord, avg_fret)
                    alts = [{"chord": c[1], "frets": c[2], "thumb_over": c[3]} for c in cands[:2]]
                    bars.append({
                        "bar_id": len(bars) + 1,
                        "measure_num": m_num,
                        "sub_in_measure": sub_in_m,
                        "slots_per_measure": 8,
                        "sub_label": sub_lbl,
                        "start": round(s0, 2),
                        "end": round(s1, 2),
                        "event_type": "bass_run",
                        "chord": f"→{NOTE_NAMES[int(best_n['pitch']) % 12]}",
                        "frets": r_frets,
                        "thumb_over": False,
                        "agree": False,
                        "confirmed": False,
                        "audio": {
                            "primary_bass_note": midi_to_name(int(best_n["pitch"])),
                            "audio_score": round(float(best_n["score"]), 2),
                            "guitab_notes": notes_str,
                            "chordnet_label": cn_chord,
                            "chroma": ch_out,
                        },
                        "alternatives": alts,
                    })
                    run_cnt += 1
                    continue

                use_pcs = pcs if len(pcs) >= 3 else (pcs | beat_pcs)
                cands = match_swing_voicing(use_pcs, low_p % 12, cn_chord, avg_fret)
                top = cands[0]
                is_agree = bool(cn_chord and chord_root_pc(top[1]) == chord_root_pc(cn_chord) and chord_family(top[1]) == chord_family(cn_chord) and mean_sc >= 0.58)
                if is_agree:
                    agree_cnt += 1

                alts = [{"chord": "Guitab raw", "frets": raw_frets, "thumb_over": False}]
                for c in cands[1:3]:
                    alts.append({"chord": c[1], "frets": c[2], "thumb_over": c[3]})

                bars.append({
                    "bar_id": len(bars) + 1,
                    "measure_num": m_num,
                    "sub_in_measure": sub_in_m,
                    "slots_per_measure": 8,
                    "sub_label": sub_lbl,
                    "start": round(s0, 2),
                    "end": round(s1, 2),
                    "event_type": "chord",
                    "chord": top[1],
                    "frets": list(top[2]),
                    "thumb_over": bool(top[3]),
                    "agree": is_agree,
                    "confirmed": False,
                    "audio": {
                        "primary_bass_note": midi_to_name(low_p),
                        "audio_score": round(mean_sc, 2),
                        "guitab_notes": notes_str,
                        "chordnet_label": cn_chord,
                        "chroma": ch_out,
                    },
                    "alternatives": alts,
                })
            else:
                # Quiet/gap slot — fall back to ChordNet if confident
                ch_out = [round(float(x), 1) for x in ch_vec]
                if cn_chord:
                    cands = match_swing_voicing(set(), chord_root_pc(cn_chord), cn_chord, 4.0)
                    top = cands[0]
                    bars.append({
                        "bar_id": len(bars) + 1,
                        "measure_num": m_num,
                        "sub_in_measure": sub_in_m,
                        "slots_per_measure": 8,
                        "sub_label": sub_lbl,
                        "start": round(s0, 2),
                        "end": round(s1, 2),
                        "event_type": "chord",
                        "chord": top[1],
                        "frets": list(top[2]),
                        "thumb_over": bool(top[3]),
                        "agree": False,
                        "confirmed": False,
                        "audio": {
                            "primary_bass_note": "?",
                            "audio_score": 0.45,
                            "guitab_notes": "",
                            "chordnet_label": cn_chord,
                            "chroma": ch_out,
                        },
                        "alternatives": [{"chord": c[1], "frets": c[2], "thumb_over": c[3]} for c in cands[1:3]],
                    })
                else:
                    bars.append({
                        "bar_id": len(bars) + 1,
                        "measure_num": m_num,
                        "sub_in_measure": sub_in_m,
                        "slots_per_measure": 8,
                        "sub_label": sub_lbl,
                        "start": round(s0, 2),
                        "end": round(s1, 2),
                        "event_type": "chord",
                        "chord": "?",
                        "frets": [None] * 6,
                        "thumb_over": False,
                        "agree": False,
                        "confirmed": False,
                        "audio": {"primary_bass_note": "?", "audio_score": 0.0, "guitab_notes": "", "chordnet_label": None, "chroma": ch_out},
                        "alternatives": [],
                    })

    (base / "data/transcription.json").write_text(json.dumps({"tempo_bpm": round(tempo_val, 1), "bars": bars}, indent=2))
    print(f"[audio4] Built {len(bars)} 1/8th slots | {agree_cnt} high-consensus | {run_cnt} single-note runs", flush=True)

    # 3. Build Audio-Consensus Timeline Wave
    num_bins = 240
    wav_dur, wave_bins = build_wave(gtr_wav, num_bins=num_bins)
    conf_bins = [0] * num_bins
    state_bins = [0] * num_bins  # 2=agree, 1=run, 0=guess
    bin_w = wav_dur / num_bins
    for b in bars:
        mid = 0.5 * (b["start"] + b["end"])
        idx = max(0, min(num_bins - 1, int(mid / bin_w)))
        sc = int(round((b["audio"].get("audio_score") or 0.0) * 100))
        st = 2 if b["agree"] else (1 if b["event_type"] == "bass_run" else 0)
        if st > state_bins[idx] or (st == state_bins[idx] and sc > conf_bins[idx]):
            state_bins[idx] = st
            conf_bins[idx] = sc

    # 4. Encode crisp 24k mono MP3s for 3-way stem toggle (Mix / Guitar / Violin)
    mix_b64 = encode_mp3_b64(mix_wav, bitrate="24k", sr=22050)
    gtr_b64 = encode_mp3_b64(gtr_wav, bitrate="24k", sr=22050)
    vln_b64 = encode_mp3_b64(vln_wav, bitrate="20k", sr=22050)

    agree_pct = round(agree_cnt / max(1, len(bars) - run_cnt) * 100)
    bundle = {
        "id": "django_reinhardt_alabamy_bound",
        "title": "Django Reinhardt & Stéphane Grappelli — Alabamy Bound (Audio-Only)",
        "subtitle": f"Demucs 6-Stem Isolation · Guitab E25 ({len(out_notes)} notes) + ChordNet · {tempo_val:.0f} BPM · {agree_cnt} High-Consensus Chords · {run_cnt} Single-Note Runs",
        "waveBadge": f"{agree_pct}% chord consensus",
        "data": {"tempo_bpm": round(tempo_val, 1), "bars": bars},
        "audio": {"mix": mix_b64, "guitar": gtr_b64, "violin": vln_b64},
        "timeline": {
            "duration": round(wav_dur, 2),
            "bins": num_bins,
            "wave": wave_bins,
            "conf": conf_bins,
            "state": state_bins,
        },
    }

    tpl = TEMPLATE_PATH.read_text()
    html = tpl.replace(
        "/*__EMBEDDED_AUDIO_BUNDLE__*/",
        "window.__AUDIO_TRACK__ = " + json.dumps(bundle, separators=(",", ":")) + ";",
        1,
    )

    out_ws = Path("/home/antigravity/django_alabamy_bound_standalone.html")
    out_art = ARTIFACT_DIR / "django_alabamy_bound_transcriber.html"
    out_ws.write_text(html)
    out_art.write_text(html)
    print(f"[audio4] Built audio-only standalone visualizer: {len(html)/1024/1024:.2f} MB ({len(html)} bytes)")
    print(f"  Audio sizes: mix={len(mix_b64)//1024}KB guitar={len(gtr_b64)//1024}KB violin={len(vln_b64)//1024}KB")


if __name__ == "__main__":
    main()
