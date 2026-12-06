#!/usr/bin/env python3
"""
Builds a compact (< 3.8 MiB), self-contained interactive 30-second Lab HTML artifact
for Margaret Set 1 (00:57.0 .. 01:27.0) with:
  - 1s-GOP 480x368 H.264 video + 0ms Canvas PiP (using exact per-frame neck keyframes)
  - 3-stem BS-RoFormer Dedicated Violin audio switcher (Mix / Clean Guitar / Violin)
  - Boom-Chik (dum+chik) + real Bass-Run transcription from lab_transcription_v2.json
"""
import base64
import json
import subprocess
from pathlib import Path

import librosa
import numpy as np

LAB = Path("/home/antigravity/lab_m1_30s")
TEMPLATE = Path("/home/antigravity/pipeline/standalone_template.html")
ARTIFACT_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce")
OUT_HTML = ARTIFACT_DIR / "margaret1_30s_lab.html"


def b64_data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    vid_web = LAB / "lab_web.mp4"
    mix_mp3 = LAB / "lab_mix.mp3"
    gtr_mp3 = LAB / "lab_guitar.mp3"
    vln_mp3 = LAB / "lab_violin.mp3"

    # Encode crisp 480x368 1s-GOP 25fps video (~1.1 MB for 30s so Canvas PiP stays sharp!)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(LAB / "clip.mp4"),
        "-an", "-vf", "scale=480:-2",
        "-c:v", "libx264", "-preset", "medium", "-crf", "26",
        "-g", "25", "-keyint_min", "25", "-sc_threshold", "0", "-bf", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(vid_web),
    ], check=True)

    # Encode 80k mono MP3 stems (~300 KB each -> 3 stems = ~900 KB)
    for src, dst in [(LAB / "clip.wav", mix_mp3), (LAB / "guitar_clean.wav", gtr_mp3), (LAB / "violin_clean.wav", vln_mp3)]:
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src), "-ar", "44100", "-ac", "1", "-b:a", "80k", str(dst),
        ], check=True)

    # Build waveform timeline from BS-RoFormer clean guitar stem
    y, sr = librosa.load(str(LAB / "guitar_clean.wav"), sr=16000, mono=True)
    dur = len(y) / sr
    n_bins = 150
    hop = max(1, len(y) // n_bins)
    rms = [float(np.sqrt(np.mean(y[i * hop : (i + 1) * hop] ** 2))) for i in range(n_bins)]
    rmax = max(rms) or 1.0
    wave = [round(r / rmax, 3) for r in rms]

    # 50 Hz 2-band envelope (Bass 75-210 Hz + Chik 700-4500 Hz) for zoomed Boom/Chik verification (~6 KB)
    hop2 = 320  # 16000 / 320 = 50 Hz (20 ms per sample)
    S2 = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop2))
    f2 = librosa.fft_frequencies(sr=sr, n_fft=1024)
    eb2 = np.sqrt((S2[(f2 >= 75) & (f2 <= 210)] ** 2).mean(axis=0))
    ec2 = np.sqrt((S2[(f2 >= 700) & (f2 <= 4500)] ** 2).mean(axis=0))
    eb2 = np.clip(eb2 / (float(np.percentile(eb2, 97)) + 1e-6), 0.0, 1.0)
    ec2 = np.clip(ec2 / (float(np.percentile(ec2, 97)) + 1e-6), 0.0, 1.0)
    wave2 = {
        "fps": 50,
        "bass": [int(round(v * 99)) for v in eb2],
        "chik": [int(round(v * 99)) for v in ec2],
    }

    # Active close-up window across the 30s (0..26.5s is clear whole-neck & macro!)
    windows = [[0.0, 26.5]]
    vis_bins = [2 if (i / n_bins) * dur <= 26.5 else 0 for i in range(n_bins)]

    # Smooth neck PiP keyframes tailored to 00:57..01:27 (t=0..30s)
    pip_keyframes = [
        [0.0,  [0.28, 0.34, 0.88, 0.80]],
        [4.5,  [0.24, 0.36, 0.99, 0.90]],
        [16.5, [0.24, 0.36, 0.99, 0.90]],
        [18.0, [0.06, 0.28, 0.99, 0.88]],  # macro zoom-in
        [23.5, [0.04, 0.26, 0.99, 0.88]],  # extreme macro
        [25.5, [0.24, 0.36, 0.96, 0.88]],  # zoom back out
        [30.0, [0.28, 0.34, 0.88, 0.80]],
    ]

    from build_standalone_artifact import pack_transcription_data

    lab_data = json.loads((LAB / "lab_transcription_v2.json").read_text())
    events = lab_data["events"]

    OPEN_MIDI = [40, 45, 50, 55, 59, 64]
    NOTE_MAP = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
    SUB_LABELS_8 = ["1", "1&", "2", "2&", "3", "3&", "4", "4&"]

    def parse_midi(name: str | None) -> int | None:
        if not name or name == "?":
            return None
        s = name.strip()
        if len(s) >= 2 and s[-1].isdigit():
            pc = NOTE_MAP.get(s[:-1])
            if pc is not None:
                return (int(s[-1]) + 1) * 12 + pc
        return None

    def bass_frets_for_ev(ev: dict) -> tuple[list, bool]:
        """Place the single BOOM bass note on the exact string/fret of the held grip (or nearest bass string)."""
        b_midi = parse_midi(ev.get("dum_bass") or ev.get("bass_note"))
        g_frets = ev.get("frets") or [None] * 6
        thumb = bool(ev.get("thumb_over"))
        if b_midi is not None:
            # 1. Exact match already fretted in the held grip (e.g., A2 on E6 f5 or E3 on A5 f7!)
            for s_i in (0, 1, 2):
                f_v = g_frets[s_i]
                if f_v is not None and OPEN_MIDI[s_i] + f_v == b_midi:
                    out = [None] * 6
                    out[s_i] = f_v
                    return out, (s_i == 0 and thumb)
            # 2. Nearest playable bass string (E6/A5/D4) to the grip's fret zone
            pos = [f for f in g_frets if f is not None and f > 0]
            f_ref = (sum(pos) / len(pos)) if pos else 3.0
            cands = []
            for s_i in (0, 1, 2):
                f_v = b_midi - OPEN_MIDI[s_i]
                if 0 <= f_v <= 12:
                    pen = (0.4 if f_v == 0 and f_ref <= 3.5 else abs(f_v - f_ref)) + 0.15 * s_i
                    cands.append((pen, s_i, f_v))
            if cands:
                cands.sort()
                _, s_i, f_v = cands[0]
                out = [None] * 6
                out[s_i] = f_v
                return out, (s_i == 0 and f_v > 0 and thumb)
        # Fallback: lowest fretted note of the grip
        for s_i, f_v in enumerate(g_frets):
            if f_v is not None:
                out = [None] * 6
                out[s_i] = f_v
                return out, (s_i == 0 and thumb)
        return [None] * 6, False

    def chik_frets_for_ev(ev: dict) -> tuple[list, bool]:
        """Upper chord notes for the CHIK strum (strips low E6 bass string when >= 3 upper strings remain)."""
        g_frets = list(ev.get("frets") or [None] * 6)
        thumb = bool(ev.get("thumb_over"))
        upper_cnt = sum(1 for f in g_frets[1:] if f is not None)
        if g_frets[0] is not None and upper_cnt >= 3:
            g_frets[0] = None
            thumb = False
        return g_frets, thumb

    bars = []
    cur_m = 1
    cur_sub = 1

    def push_slot(entry: dict, align_odd: bool = False):
        nonlocal cur_m, cur_sub
        if align_odd and (cur_sub % 2 == 0):
            cur_sub += 1
            if cur_sub > 8:
                cur_m += 1
                cur_sub = 1
        entry["bar_id"] = len(bars) + 1
        entry["section"] = "00:57–01:27 (A Maj · Boom-Chik Lab)"
        entry["measure_num"] = cur_m
        entry["sub_in_measure"] = cur_sub
        entry["slots_per_measure"] = 8
        entry["sub_label"] = SUB_LABELS_8[cur_sub - 1]
        bars.append(entry)
        cur_sub += 1
        if cur_sub > 8:
            cur_m += 1
            cur_sub = 1

    for ev in events:
        etype = ev["type"]
        st_time = f"{int(ev['site_t'])//60:02d}:{ev['site_t']%60:04.1f}"
        vis = ev["vis"]
        mtag = f" · {ev['motion']}" if ev.get("motion") else ""
        vpart = f"Frets [{vis['f_lo']:.1f}..{vis['f_hi']:.1f}]" + (f" T@{vis['f_thumb']:.1f}" if vis.get("thumb_over") else "") if vis.get("vis") else "Wide shot"

        if etype == "bass_run":
            push_slot({
                "start": round(ev["t"], 3),
                "end": round(ev["t_end"], 3),
                "event_type": "bass_run",
                "chord": f"→{ev['bass_note']}",
                "frets": ev["frets"],
                "thumb_over": False,
                "status": "needs_manual_review",
                "is_guess": True,
                "agree": True,
                "verification_reason": f"{st_time} · {ev['reason']}",
                "alternatives": [],
                "audio": {"primary_bass_note": ev["bass_note"], "audio_score": 0.8},
                "boom_chik": [round(float(ev["t"]), 3), None, "walk"],
            })
            continue

        sc = ev["scores"]
        bname = ev.get("dum_bass") or "?"
        brole = ev.get("bass_role") or ""
        role_lbl = f" [{brole}]" if brole and brole != "none" else ""
        alts = [{"chord": a["chord"], "frets": a["frets"], "thumb_over": bool(a["thumb_over"])} for a in ev.get("alts", [])]
        is_ver = (sc["bass_match"] >= 0.7 and vis.get("vis"))

        if etype == "boom_chik":
            dum_t = round(float(ev["dum_t"]), 3)
            chik_t = round(float(ev["chik_t"]), 3)
            end_t = round(float(ev["t_end"]), 3)

            # 1) Separate BOOM (single bass note) slot — always on an odd beat (1, 2, 3, 4)!
            b_frets, b_thumb = bass_frets_for_ev(ev)
            push_slot({
                "start": dum_t,
                "end": chik_t,
                "event_type": "bass_run",
                "chord": f"→{bname}",
                "frets": b_frets,
                "thumb_over": b_thumb,
                "status": "verified" if is_ver else "needs_manual_review",
                "is_guess": not is_ver,
                "agree": sc["bass_match"] >= 0.7,
                "verification_reason": f"{st_time} · BOOM{mtag} · Bass {bname}{role_lbl} ({int(sc['bass_match']*100)}%) under {ev['chord']} · {vpart}",
                "alternatives": [],
                "audio": {"primary_bass_note": bname, "audio_score": sc["bass_match"]},
                "boom_chik": [dum_t, None, brole],
            }, align_odd=True)

            # 2) Separate CHIK (upper chord strum) slot
            c_frets, c_thumb = chik_frets_for_ev(ev)
            push_slot({
                "start": chik_t,
                "end": end_t,
                "event_type": "chord",
                "chord": ev["chord"],
                "frets": c_frets,
                "thumb_over": c_thumb,
                "status": "verified" if is_ver else "needs_manual_review",
                "is_guess": not is_ver,
                "agree": sc["total"] >= 1.0,
                "verification_reason": f"{st_time} · CHIK{mtag} · {ev['chord']} over {bname}{role_lbl} · CHIK {int(sc['chik_cos']*100)}% · {vpart}",
                "alternatives": alts,
                "audio": {"primary_bass_note": bname, "audio_score": sc["chik_cos"]},
                "boom_chik": [None, chik_t, ""],
            })

        elif etype == "bass_beat":
            dum_t = round(float(ev["t"]), 3)
            end_t = round(float(ev["t_end"]), 3)
            b_frets, b_thumb = bass_frets_for_ev(ev)
            push_slot({
                "start": dum_t,
                "end": end_t,
                "event_type": "bass_run",
                "chord": f"→{bname}",
                "frets": b_frets,
                "thumb_over": b_thumb,
                "status": "verified" if is_ver else "needs_manual_review",
                "is_guess": not is_ver,
                "agree": sc["bass_match"] >= 0.7,
                "verification_reason": f"{st_time} · BOOM{mtag} · Bass {bname}{role_lbl} ({int(sc['bass_match']*100)}%) under {ev['chord']} · {vpart}",
                "alternatives": [],
                "audio": {"primary_bass_note": bname, "audio_score": sc["bass_match"]},
                "boom_chik": [dum_t, None, brole],
            })

        else:  # chord_stab (standalone CHIK)
            chik_t = round(float(ev["t"]), 3)
            end_t = round(float(ev["t_end"]), 3)
            c_frets, c_thumb = chik_frets_for_ev(ev)
            push_slot({
                "start": chik_t,
                "end": end_t,
                "event_type": "chord",
                "chord": ev["chord"],
                "frets": c_frets,
                "thumb_over": c_thumb,
                "status": "verified" if is_ver else "needs_manual_review",
                "is_guess": not is_ver,
                "agree": sc["total"] >= 1.0,
                "verification_reason": f"{st_time} · CHIK{mtag} · {ev['chord']} (bass {bname}{role_lbl}) · CHIK {int(sc['chik_cos']*100)}% · {vpart}",
                "alternatives": alts,
                "audio": {"primary_bass_note": bname, "audio_score": sc["chik_cos"]},
                "boom_chik": [None, chik_t, brole],
            })

    packed = pack_transcription_data(
        {
            "source_range": {"start_sec": 57.0, "end_sec": 87.0},
            "summary": {"total_bars": len(bars), "verified_bars": sum(1 for b in bars if b["status"] == "verified")},
            "bars": bars,
        },
        windows,
    )

    bt = json.loads((LAB / "board_tracks.json").read_text())
    vt_raw = json.loads((LAB / "vision_tracks.json").read_text())
    bt_w, bt_h = float(bt["w"]), float(bt["h"])
    bt_fps = float(bt["fps"])
    w_nut, w_12 = float(bt["W_NUT"]), float(bt["W_12"])

    # Compute smooth 16:9 hand-following crop box [x0, y0, x1, y1] (normalized 0..1) per frame
    raw_crops = []
    for k, tr in enumerate(bt["tracks"]):
        t_k = k / bt_fps
        # Nearest visual hand center f_mid (default fret 5.0 when wide shot)
        v_near = min(vt_raw, key=lambda x: abs(x["t"] - t_k)) if vt_raw else None
        f_mid = float(np.clip(v_near["f_mid"], 2.2, 8.8)) if (v_near and v_near.get("vis")) else 5.0
        u_c = 1.0 - (2.0 ** (-f_mid / 12.0))
        H_mat = np.array(tr["H"], dtype=np.float64)
        p_c = H_mat @ np.array([u_c, 0.0, 1.0])
        hx, hy = float(p_c[0] / p_c[2]), float(p_c[1] / p_c[2])
        l12 = float(tr.get("L12_px") or 200.0)
        # Keep ~7-9 frets comfortably framed in a 16:9 stage crop (no distortion, no black bars)
        cw = float(np.clip(1.15 * l12, 0.42 * bt_w, 0.94 * bt_w))
        ch = cw * (9.0 / 16.0)
        if ch > bt_h:
            ch = bt_h
            cw = ch * (16.0 / 9.0)
        x0 = float(np.clip(hx - 0.5 * cw, 0.0, bt_w - cw))
        y0 = float(np.clip(hy - 0.46 * ch, 0.0, bt_h - ch))
        raw_crops.append([x0 / bt_w, y0 / bt_h, (x0 + cw) / bt_w, (y0 + ch) / bt_h])

    # Silky gimbal smoothing (Gaussian kernel sigma=10 frames = 0.40s)
    arr_c = np.array(raw_crops, dtype=np.float64)
    rad = 24
    gk = np.exp(-0.5 * (np.arange(-rad, rad + 1) / 10.0) ** 2)
    gk /= gk.sum()
    pad_c = np.pad(arr_c, ((rad, rad), (0, 0)), mode="edge")
    sm_c = np.column_stack([np.convolve(pad_c[:, j], gk, mode="valid") for j in range(4)])

    board_tracks = {
        "fps": bt["fps"],
        "w": bt["w"],
        "h": bt["h"],
        "wNut": bt["W_NUT"],
        "w12": bt["W_12"],
        "p": [
            [round(x, 1) for pt in tr["corners"] for x in pt] + [round(tr["conf"], 2)]
            for tr in bt["tracks"]
        ],
        "crop": [[round(float(v), 3) for v in row] for row in sm_c],
    }

    rec = {
        "id": "margaret1_30s_lab",
        "shortTag": "Set 1 Lab (00:57–01:27)",
        "label": f"Margaret Set 1 Lab · 00:57–01:27 (BS-RoFormer + Boom-Chik · {len(events)} grips)",
        "subtitle": "30s Lab Clip · BS-RoFormer 3-Stem · Mic-EQ E2–E3 Bass + Boom-Chik + Inlay-Locked Vision",
        "data": packed,
        "video": b64_data_uri(vid_web, "video/mp4"),
        "pipKeyframes": pip_keyframes,
        "boardTracks": board_tracks,
        "audio": {
            "mix": b64_data_uri(mix_mp3, "audio/mpeg"),
            "guitar": b64_data_uri(gtr_mp3, "audio/mpeg"),
            "violin": b64_data_uri(vln_mp3, "audio/mpeg"),
        },
        "timeline": {
            "duration": round(dur, 2),
            "bins": n_bins,
            "wave": wave,
            "wave2": wave2,
            "vis": vis_bins,
            "windows": windows,
        },
    }

    tpl = TEMPLATE.read_text()
    tpl = tpl.replace(
        'django_reinhardt_alabamy_bound: "Django · Alabamy Bound (Audio)",',
        'django_reinhardt_alabamy_bound: "Django · Alabamy Bound (Audio)",\n        margaret1_30s_lab: "Margaret Set 1 Lab · 00:57–01:27 (BS-RoFormer + Boom-Chik)",',
    )
    bundle_js = "window.__PW_RECORDINGS__ = " + json.dumps([rec], separators=(",", ":")) + ";"
    out_html = tpl.replace("/*__EMBEDDED_MULTI_BUNDLE__*/", bundle_js, 1)
    OUT_HTML.write_text(out_html)
    sz = OUT_HTML.stat().st_size
    print(f"[lab30-html] Built {OUT_HTML}: {sz:,} bytes ({sz / 1024 / 1024:.2f} MiB)", flush=True)
    assert sz < 4 * 1024 * 1024, f"Exceeds 4 MiB cap: {sz}"


if __name__ == "__main__":
    main()
