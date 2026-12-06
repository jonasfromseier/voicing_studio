#!/usr/bin/env python3
"""
Builds ONE unified, self-contained 4-recording mobile- and desktop-ready HTML artifact
(peerie_willie_voicing_transcriber.html + peerie_willie_standalone.html)
comfortably under 4.00 MB:
  1. Tom Anderson — Auld Resting Chair (720p BBC, Video + 10fps whole-neck PiP)
  2. Margaret & Willie — Set 1 (05:25, Video + 8fps whole-neck PiP)
  3. Margaret & Willie — Set 2 (20:42, Video + 8fps whole-neck PiP + BS-RoFormer 3-Stem)
  4. Django Reinhardt & Stéphane Grappelli — Alabamy Bound (Audio-Only · BS-RoFormer 3-Stem)
"""

import base64
import json
import subprocess
import wave as _wave
from pathlib import Path
import numpy as np

TEMPLATE_PATH = Path("/home/antigravity/pipeline/standalone_template.html")
ARTIFACT_PATH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6352e34d-938d-43dc-90a3-c72468b85dce/peerie_willie_voicing_transcriber.html"
)
WORKSPACE_COPY = Path("/home/antigravity/peerie_willie_standalone.html")


def encode_mp3_b64(wav_path: Path, start_s: float, dur_s: float | None, bitrate: str = "14k", sr: int = 16000) -> str:
    tmp = Path("/tmp/_pw_audio_tmp.mp3")
    cmd = ["ffmpeg", "-y"]
    if start_s > 0:
        cmd += ["-ss", str(start_s)]
    if dur_s is not None:
        cmd += ["-t", str(dur_s)]
    cmd += ["-i", str(wav_path), "-ac", "1", "-ar", str(sr), "-b:a", bitrate, str(tmp), "-loglevel", "error"]
    subprocess.run(cmd, check=True)
    raw = tmp.read_bytes()
    tmp.unlink(missing_ok=True)
    return "data:audio/mpeg;base64," + base64.b64encode(raw).decode("ascii")


def encode_video_b64(mp4_path: Path) -> str:
    return "data:video/mp4;base64," + base64.b64encode(mp4_path.read_bytes()).decode("ascii")


def encode_compact_video(src_mp4: Path, start_s: float, dur_s: float, width: int, fps: int, crf: int) -> str:
    tmp = Path("/tmp/_pw_vid_tmp.mp4")
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_s), "-t", str(dur_s),
        "-i", str(src_mp4),
        "-an",
        "-vf", f"scale={width}:-2,fps={fps}",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp), "-loglevel", "error",
    ]
    subprocess.run(cmd, check=True)
    uri = encode_video_b64(tmp)
    tmp.unlink(missing_ok=True)
    return uri


def encode_compact_pip(pip_mp4: Path, width: int, crf: int) -> str:
    tmp = Path("/tmp/_pw_pip_tmp.mp4")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(pip_mp4),
        "-vf", f"scale={width}:-2",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp), "-loglevel", "error",
    ]
    subprocess.run(cmd, check=True)
    uri = encode_video_b64(tmp)
    tmp.unlink(missing_ok=True)
    return uri


def compute_wave_bins(wav_path: Path, offset_s: float, dur_s: float | None, num_bins: int) -> tuple[float, list[int]]:
    with _wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        start_f = max(0, min(n_frames, int(offset_s * sr)))
        count_f = (n_frames - start_f) if dur_s is None else max(1, min(n_frames - start_f, int(dur_s * sr)))
        wf.setpos(start_f)
        raw = wf.readframes(count_f)
    actual_dur = count_f / float(sr)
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
    return actual_dur, [int(round(v * 100)) for v in norm]


def build_timeline_profile(wav_path: Path, pip_timeline_path: Path, offset_s: float, dur_s: float, num_bins: int = 180) -> dict:
    _, wave_bins = compute_wave_bins(wav_path, offset_s, dur_s, num_bins)
    pip_meta = json.loads(pip_timeline_path.read_text())
    src_times = np.array(pip_meta["times"], dtype=np.float64)
    src_conf = np.array(pip_meta["conf"], dtype=np.float64)
    src_vis = np.array(pip_meta["vis"], dtype=np.int32)

    conf_bins = [0] * num_bins
    vis_bins = [0] * num_bins
    bin_w = dur_s / num_bins
    for i in range(num_bins):
        t0, t1 = i * bin_w, (i + 1) * bin_w
        m = (src_times >= t0) & (src_times < t1)
        if np.any(m):
            vis_bins[i] = int(src_vis[m].max())
            conf_bins[i] = int(round(float(src_conf[m].max())))

    return {
        "duration": round(dur_s, 2),
        "bins": num_bins,
        "wave": wave_bins,
        "conf": conf_bins,
        "vis": vis_bins,
        "windows": pip_meta.get("active_windows", []),
        "pip_fps": int(round(pip_meta.get("fps", 8))),
    }


def build_audio_only_timeline(wav_path: Path, bars: list[dict], num_bins: int = 200) -> dict:
    dur_s, wave_bins = compute_wave_bins(wav_path, 0.0, None, num_bins)
    conf_bins = [0] * num_bins
    vis_bins = [0] * num_bins  # 2=agree, 1=run, 0=guess
    bin_w = dur_s / num_bins
    for b in bars:
        mid = 0.5 * (b["start"] + b["end"])
        idx = max(0, min(num_bins - 1, int(mid / bin_w)))
        sc = int(round((b.get("audio", {}).get("audio_score") or 0.0) * 100))
        st = 2 if b.get("agree") else (1 if b.get("event_type") == "bass_run" else 0)
        if st > vis_bins[idx] or (st == vis_bins[idx] and sc > conf_bins[idx]):
            vis_bins[idx] = st
            conf_bins[idx] = sc
    return {
        "duration": round(dur_s, 2),
        "bins": num_bins,
        "wave": wave_bins,
        "conf": conf_bins,
        "vis": vis_bins,
        "windows": [],
        "pip_fps": 0,
    }


def apply_visual_ground_truth(data: dict, verified_windows: list[dict]) -> None:
    ver_n, rev_n = 0, 0
    for b in data["bars"]:
        mid = 0.5 * (b["start"] + b["end"])
        matched = None
        for w in verified_windows:
            if w["t0"] <= mid <= w["t1"] and b.get("event_type") != "bass_run":
                matched = w
                break
        if matched:
            b["status"] = "verified"
            b["review_label"] = "Verified"
            b["is_guess"] = False
            b["chord"] = matched["chord"]
            b["frets"] = list(matched["frets"])
            b["thumb_over"] = bool(matched["thumb_over"])
            b["style_note"] = matched["style_note"]
            b["verification_reason"] = matched["reason"]
            ver_n += 1
        else:
            b["status"] = "needs_manual_review"
            b["review_label"] = "[Needs Manual Review]"
            b["is_guess"] = True
            rev_n += 1
    data["summary"]["verified_bars"] = ver_n
    data["summary"]["needs_manual_review_bars"] = rev_n


def shift_timestamps(data: dict, offset_sec: float, orig_start_sec: float) -> None:
    data["source_range"] = {
        "start_sec": round(orig_start_sec + offset_sec, 2),
        "offset_applied": round(offset_sec, 2),
    }
    for b in data["bars"]:
        b["start"] = round(max(0.0, b["start"] - offset_sec), 2)
        b["end"] = round(max(0.08, b["end"] - offset_sec), 2)


def pack_transcription_data(data: dict, active_windows: list[list[float]]) -> dict:
    """
    Pack bars into ultra-compact tuples decoded by unpackRecBars() in standalone_template.html:
    [id, secIdx, mNum, subInM, slotsPerM, subLbl, start, end, chord, frets(-1=null), flags,
     bass, scorePct, gtNotes, cnLbl, alts, visConfPct, visSharp, reasonIfVerified]
    flags: 1=bass_run, 2=thumb_over, 4=verified, 8=in_closeup_win, 16=agree, 32=thumb_detected
    """
    sections = []
    sec_map = {}
    packed = []

    for b in data["bars"]:
        sec = b.get("section") or "Main"
        if sec not in sec_map:
            sec_map[sec] = len(sections)
            sections.append(sec)

        vis = b.get("visual") or {}
        aud = b.get("audio") or {}
        mid = 0.5 * (b["start"] + b["end"])
        in_win = any(w0 <= mid <= w1 for w0, w1 in active_windows)

        flg = 0
        if b.get("event_type") == "bass_run":
            flg |= 1
        if b.get("thumb_over"):
            flg |= 2
        if b.get("status") == "verified":
            flg |= 4
        if in_win:
            flg |= 8
        if b.get("agree"):
            flg |= 16
        if vis.get("thumb_over_detected"):
            flg |= 32

        frets = [-1 if f is None else int(f) for f in (b.get("frets") or [None] * 6)]
        alts = [
            [a.get("chord", "?"), [-1 if f is None else int(f) for f in (a.get("frets") or [None] * 6)], 1 if a.get("thumb_over") else 0]
            for a in (b.get("alternatives") or [])[:2]
        ]
        vis_conf = int(round(float(vis.get("hand_confidence") or (0.72 if in_win else 0.0)) * 100))
        vis_sharp = int(round(float(vis.get("sharpness") or 0)))
        bc = b.get("boom_chik")
        reason = b.get("verification_reason", "") if ((flg & 4) or bc is not None) else ""

        row = [
            b["bar_id"],
            sec_map[sec],
            b.get("measure_num", b.get("section_bar_num", 1)),
            b.get("sub_in_measure", 1),
            b.get("slots_per_measure", 8),
            b.get("sub_label", "1"),
            round(float(b["start"]), 2),
            round(float(b["end"]), 2),
            b.get("chord", "?"),
            frets,
            flg,
            aud.get("primary_bass_note", "?"),
            int(round(float(aud.get("audio_score") or 0.0) * 100)),
            aud.get("guitab_notes") or "",
            aud.get("chordnet_label") or "",
            alts,
            vis_conf,
            vis_sharp,
        ]
        if bc is not None:
            row.append(reason)
            row.append(bc)
        elif reason:
            row.append(reason)
        packed.append(row)

    return {
        "source_range": data.get("source_range", {}),
        "summary": data.get("summary", {}),
        "sections": sections,
        "bars": packed,
    }


def main() -> None:
    root = Path("/home/antigravity")

    # --- 1. Tom Anderson 720p BBC (D Major, Video + 10fps AI PiP) ---
    v2_root = root / "video2"
    v2_data = json.loads((v2_root / "data/transcription.json").read_text())
    # Step 10 vision-first physical fret tracker + analysis-by-synthesis already populated
    # exact finger-aligned shell voicings & honest visual+audio status for all 5 recordings!
    v2_data["summary"] = {
        "total_bars": len(v2_data["bars"]),
        "verified_bars": sum(1 for b in v2_data["bars"] if b.get("status") == "verified"),
    }
    v2_off, v2_dur = 108.0, 57.5
    shift_timestamps(v2_data, v2_off, 0.0)
    v2_mix = encode_mp3_b64(v2_root / "media/segment.wav", v2_off, v2_dur, bitrate="14k", sr=16000)
    v2_gtr = encode_mp3_b64(v2_root / "media/stems/guitar_isolated.wav", v2_off, v2_dur, bitrate="14k", sr=16000)
    v2_vid = encode_compact_video(v2_root / "media/segment.mp4", v2_off, v2_dur, width=256, fps=7, crf=36)
    v2_pip = encode_compact_pip(v2_root / "media/pip_ai_sharp.mp4", width=240, crf=35)
    v2_tl = build_timeline_profile(v2_root / "media/stems/guitar_isolated.wav", v2_root / "data/pip_timeline.json", v2_off, v2_dur, num_bins=160)
    v2_pack = pack_transcription_data(v2_data, v2_tl["windows"])

    # --- 2. Margaret & Willie — Set 1 (05:25, A/Bb Major, Video + 8fps whole-neck PiP) ---
    v1_data = json.loads((root / "data/transcription.json").read_text())
    v1_data["summary"] = {
        "total_bars": len(v1_data["bars"]),
        "verified_bars": sum(1 for b in v1_data["bars"] if b.get("status") == "verified"),
    }
    v1_off, v1_dur = 11.0, 184.5
    shift_timestamps(v1_data, v1_off, 314.0)
    v1_mix = encode_mp3_b64(root / "media/segment.wav", v1_off, v1_dur, bitrate="10k", sr=16000)
    v1_gtr = encode_mp3_b64(root / "media/stems/guitar_isolated.wav", v1_off, v1_dur, bitrate="10k", sr=16000)
    v1_vid = encode_compact_video(root / "media/segment.mp4", v1_off, v1_dur, width=176, fps=4, crf=41)
    v1_pip = encode_compact_pip(root / "media/pip_ai_sharp.mp4", width=224, crf=39)
    v1_tl = build_timeline_profile(root / "media/stems/guitar_isolated.wav", root / "data/pip_timeline.json", v1_off, v1_dur, num_bins=200)
    v1_pack = pack_transcription_data(v1_data, v1_tl["windows"])

    # --- 3. Margaret & Willie — Set 2 (20:42, A Maj / F#m, BS-RoFormer 3-Stem + whole-neck PiP) ---
    m2_root = root / "margaret2"
    m2_data = json.loads((m2_root / "data/transcription.json").read_text())
    m2_data["summary"] = {
        "total_bars": len(m2_data["bars"]),
        "verified_bars": sum(1 for b in m2_data["bars"] if b.get("status") == "verified"),
    }
    m2_off, m2_dur = 0.0, 119.0
    shift_timestamps(m2_data, 0.0, 1241.5)
    m2_mix = encode_mp3_b64(m2_root / "media/segment.wav", 0.0, m2_dur, bitrate="10k", sr=16000)
    m2_gtr = encode_mp3_b64(m2_root / "media/stems/guitar_isolated.wav", 0.0, m2_dur, bitrate="10k", sr=16000)
    m2_vln = encode_mp3_b64(m2_root / "media/stems/violin_other.wav", 0.0, m2_dur, bitrate="8k", sr=16000)
    m2_vid = encode_compact_video(m2_root / "media/segment.mp4", 0.0, m2_dur, width=192, fps=5, crf=39)
    m2_pip = encode_compact_pip(m2_root / "media/pip_ai_sharp.mp4", width=240, crf=36)
    m2_tl = build_timeline_profile(m2_root / "media/stems/guitar_isolated.wav", m2_root / "data/pip_timeline.json", 0.0, m2_dur, num_bins=190)
    m2_pack = pack_transcription_data(m2_data, m2_tl["windows"])

    # --- 4. Django Reinhardt & Stéphane Grappelli — Alabamy Bound (Audio-Only · 3 BS-RoFormer Stems) ---
    a4_root = root / "audio4"
    a4_raw = json.loads((a4_root / "data/transcription.json").read_text())
    a4_bars = a4_raw["bars"]
    for b in a4_bars:
        b["section"] = "Alabamy Bound (G Maj)"
    a4_data = {"source_range": {"start_sec": 0.0}, "summary": {"total_bars": len(a4_bars), "verified_bars": 0}, "bars": a4_bars}
    a4_mix = encode_mp3_b64(a4_root / "media/segment.wav", 0.0, None, bitrate="10k", sr=16000)
    a4_gtr = encode_mp3_b64(a4_root / "media/stems/guitar_isolated.wav", 0.0, None, bitrate="10k", sr=16000)
    a4_vln = encode_mp3_b64(a4_root / "media/stems/violin_other.wav", 0.0, None, bitrate="8k", sr=16000)
    a4_tl = build_audio_only_timeline(a4_root / "media/stems/guitar_isolated.wav", a4_bars, num_bins=200)
    a4_pack = pack_transcription_data(a4_data, [])

    def stats(d, tl):
        ver = d["summary"].get("verified_bars", 0)
        runs = sum(1 for b in d["bars"] if b.get("event_type") == "bass_run")
        cov = round(sum(1 for v in tl["vis"] if v > 0) / tl["bins"] * 100)
        return ver, runs, cov

    v2_ver, v2_runs, v2_cov = stats(v2_data, v2_tl)
    v1_ver, v1_runs, v1_cov = stats(v1_data, v1_tl)
    m2_ver, m2_runs, m2_cov = stats(m2_data, m2_tl)
    a4_hi = sum(1 for b in a4_bars if b.get("agree"))
    a4_runs = sum(1 for b in a4_bars if b.get("event_type") == "bass_run")

    recordings = [
        {
            "id": "tom_anderson_auld_resting_chair",
            "shortTag": "Tom 720p",
            "label": f"1. Tom Anderson — Auld Resting Chair, 720p BBC ({len(v2_data['bars'])} 1/8ths · {v2_cov}% PiP)",
            "subtitle": f"Tom Anderson & Peerie Willie (720p BBC · D Maj) · {v2_ver} Verified · {v2_runs} Runs",
            "data": v2_pack,
            "video": v2_vid,
            "pipVideo": v2_pip,
            "audio": {"mix": v2_mix, "guitar": v2_gtr},
            "timeline": v2_tl,
        },
        {
            "id": "margaret_robertson_msr",
            "shortTag": "Set 1 (05:25)",
            "label": f"2. Margaret & Willie — Set 1 (05:25, A/Bb Maj, {len(v1_data['bars'])} 1/8ths · {v1_cov}% PiP)",
            "subtitle": f"Peerie Willie & Margaret Robertson (1999 Set 1 · A/Bb Maj) · {v1_ver} Verified · {v1_runs} Runs",
            "data": v1_pack,
            "video": v1_vid,
            "pipVideo": v1_pip,
            "audio": {"mix": v1_mix, "guitar": v1_gtr},
            "timeline": v1_tl,
        },
        {
            "id": "margaret_robertson_set2",
            "shortTag": "Set 2 (20:42)",
            "label": f"3. Margaret & Willie — Set 2 (20:42, A Maj / F#m, {len(m2_data['bars'])} 1/8ths · BS-RoFormer 3-Stem)",
            "subtitle": f"Peerie Willie & Margaret Robertson (1999 Set 2 · A Maj / F#m · BS-RoFormer) · {m2_ver} Verified · {m2_runs} Runs",
            "data": m2_pack,
            "video": m2_vid,
            "pipVideo": m2_pip,
            "audio": {"mix": m2_mix, "guitar": m2_gtr, "violin": m2_vln},
            "timeline": m2_tl,
        },
        {
            "id": "django_reinhardt_alabamy_bound",
            "shortTag": "Django",
            "audioOnly": True,
            "label": f"4. Django Reinhardt — Alabamy Bound (Audio-Only · {a4_hi} High-Conf · {a4_runs} Runs)",
            "subtitle": f"Django Reinhardt & Stéphane Grappelli (Audio-Only · BS-RoFormer 3-Stem · 136 BPM)",
            "data": a4_pack,
            "audio": {"mix": a4_mix, "guitar": a4_gtr, "violin": a4_vln},
            "timeline": a4_tl,
        },
    ]

    tpl = TEMPLATE_PATH.read_text()
    bundle_js = "window.__PW_RECORDINGS__ = " + json.dumps(recordings, separators=(",", ":")) + ";"
    new_html = tpl.replace("/*__EMBEDDED_MULTI_BUNDLE__*/", bundle_js, 1)

    ARTIFACT_PATH.write_text(new_html)
    WORKSPACE_COPY.write_text(new_html)

    for r in recordings:
        v_kb = len(r.get("video", "")) / 1024
        p_kb = len(r.get("pipVideo", "")) / 1024
        a_kb = sum(len(v) for v in r["audio"].values()) / 1024
        d_kb = len(json.dumps(r["data"], separators=(",", ":"))) / 1024
        print(f"  {r['id']}: video={v_kb:.0f}KB pipAI={p_kb:.0f}KB audio={a_kb:.0f}KB data={d_kb:.0f}KB")
    print(f"[bundle] Built unified 4-recording mobile artifact: {len(new_html)/1024/1024:.2f} MB ({len(new_html)} bytes)")


if __name__ == "__main__":
    main()
