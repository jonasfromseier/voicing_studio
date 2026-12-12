"""Build data/boundaries.json for boundaries.html — interactive Boom-Chik Boundary Inspector.
Generates per-bar high-res mel-spectrograms, dual-band (bass vs strum) energy envelopes,
and both Original Grid and Spectrogram+AMT Snapped beat boundaries for Skinner (sk1) and Tom (tom1/tom2).
"""
import base64
import json
import os
import sys

import cv2
import librosa
import numpy as np

SCR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, SCR)

import neural_amt as NA


def snap_beats_precise(audio_path, beats_norm, ts_amt, op):
    """Freer, attack-foot-aware 5ms spectrogram + AMT onset snapper.
    Allows real human swing (+-85ms) without overly stiff grid anchoring,
    and walks back 1-2 frames (5-10ms) from the flux peak to the true pick-attack foot.
    """
    n = len(beats_norm)
    t_s = max(0.0, min(b["t"] for b in beats_norm) - 0.4)
    t_e = max(b["end"] for b in beats_norm) + 0.4
    y, sr = librosa.load(audio_path, sr=22050, offset=t_s, duration=max(0.5, t_e - t_s), mono=True)
    hop = 110  # ~5.0 ms
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    times = t_s + librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)

    low_S = np.log1p(18.0 * S[(freqs >= 65) & (freqs <= 320)])
    hi_S = np.log1p(18.0 * S[(freqs >= 340) & (freqs <= 3800)])
    low_flux = np.maximum(0.0, np.diff(low_S, axis=1, prepend=low_S[:, :1])).mean(axis=0)
    hi_flux = np.maximum(0.0, np.diff(hi_S, axis=1, prepend=hi_S[:, :1])).mean(axis=0)
    low_flux /= (np.percentile(low_flux, 98) + 1e-6)
    hi_flux /= (np.percentile(hi_flux, 98) + 1e-6)

    amt_low_o = np.interp(times, ts_amt, op[:, 19:37].max(axis=1))
    amt_hi_o = np.interp(times, ts_amt, op[:, 26:56].sum(axis=1))
    amt_low_o /= (np.percentile(amt_low_o, 98) + 1e-6)
    amt_hi_o /= (np.percentile(amt_hi_o, 98) + 1e-6)

    boom_sc = 0.60 * low_flux + 0.40 * amt_low_o
    chik_sc = 0.60 * hi_flux + 0.40 * amt_hi_o

    offs_ms = np.arange(-85, 86, 5)
    K = len(offs_ms)
    dp = np.full((n, K), -1e9)
    back = np.zeros((n, K), dtype=int)

    for i, b in enumerate(beats_norm):
        sc = boom_sc if b["role"] == "boom" else chik_sc
        for k, om in enumerate(offs_ms):
            t_c = b["t"] + om / 1000.0
            fi = int(np.clip(round((t_c - t_s) * sr / hop), 0, len(times) - 1))
            # Gentler grid prior so real +-45ms swing attacks aren't held back
            em = float(sc[fi]) - 0.055 * ((om / 55.0) ** 2)
            if i == 0:
                dp[i, k] = em
            else:
                prev_tg = beats_norm[i - 1]["t"]
                exp_dt = b["t"] - prev_tg
                if exp_dt > 0.8:
                    dp[i, k] = float(np.max(dp[i - 1])) + em
                    back[i, k] = int(np.argmax(dp[i - 1]))
                else:
                    best_v, best_p = -1e9, 0
                    for kp, omp in enumerate(offs_ms):
                        dt = t_c - (prev_tg + omp / 1000.0)
                        if dt < 0.125:
                            continue
                        v = dp[i - 1, kp] - 0.14 * (((dt - exp_dt) / 0.045) ** 2) + em
                        if v > best_v:
                            best_v, best_p = v, kp
                    dp[i, k] = best_v
                    back[i, k] = best_p

    best_k = int(np.argmax(dp[n - 1]))
    snapped_pk = [0.0] * n
    for i in range(n - 1, -1, -1):
        snapped_pk[i] = beats_norm[i]["t"] + offs_ms[best_k] / 1000.0
        best_k = int(back[i, best_k])

    # Walk back from flux peak to attack foot (5-15ms before peak where energy starts rising)
    snapped_foot = []
    for i, b in enumerate(beats_norm):
        fl = low_flux if b["role"] == "boom" else hi_flux
        fi = int(np.clip(round((snapped_pk[i] - t_s) * sr / hop), 0, len(times) - 1))
        pk_v = float(fl[fi])
        foot = fi
        while foot > 0 and (fi - foot) < 3 and fl[foot - 1] > 0.22 * pk_v:
            foot -= 1
        # Step back 1 extra 5ms frame to include the transient onset edge cleanly
        foot = max(0, foot - 1)
        snapped_foot.append(float(times[foot]))

    # Enforce clean non-overlapping stops (stop 20ms before next attack foot)
    out = []
    for i, b in enumerate(beats_norm):
        t0_s = snapped_foot[i]
        if i + 1 < n and (beats_norm[i + 1]["t"] - b["t"]) < 0.8:
            t_next = snapped_foot[i + 1]
        else:
            t_next = b["end"] + (t0_s - b["t"])
        t_stop = max(t0_s + 0.075, t_next - 0.020)
        out.append((t0_s, t_stop))
    return out


def render_bar_assets(audio_path, t0, dur, w=760, h=128):
    y, sr = librosa.load(audio_path, sr=22050, offset=t0, duration=dur, mono=True)
    hop = 110  # ~5ms
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)

    # Crisp mel-spectrogram (65..3800 Hz)
    M = librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=80, fmin=65, fmax=3800)
    db = librosa.power_to_db(M, ref=np.max)
    norm = np.clip((db + 60.0) / 60.0 * 255.0, 0, 255).astype(np.uint8)[::-1]
    rgb = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 78])
    assert ok
    spec_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    # Compact 180-point bass (65-320 Hz) and strum (350-3800 Hz) RMS envelopes (0..100 ints)
    low = np.sqrt(np.mean(S[(freqs >= 65) & (freqs <= 320)] ** 2, axis=0))
    hi = np.sqrt(np.mean(S[(freqs >= 350) & (freqs <= 3800)] ** 2, axis=0))
    low = low / (np.percentile(low, 99) + 1e-6)
    hi = hi / (np.percentile(hi, 99) + 1e-6)
    xs = np.linspace(0, len(low) - 1, 180)
    env_low = [int(round(np.clip(v, 0, 1) * 100)) for v in np.interp(xs, np.arange(len(low)), low)]
    env_hi = [int(round(np.clip(v, 0, 1) * 100)) for v in np.interp(xs, np.arange(len(hi)), hi)]
    return spec_b64, env_low, env_hi


def main():
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])

    bars_out = []
    configs = [
        ("sk1", "Skinner", 1, 0, "media/margaret1", 24, 36),
        ("tom1", "Tom", 0, 0, "media/tom", 5, 12),
        ("tom2", "Tom", 0, 1, "media/tom", 22, 27),
    ]

    for tag, song, rec_idx, clip_idx, media_prefix, m_lo, m_hi in configs:
        rec = recs[rec_idx]
        clip = rec["hdClips"][clip_idx]
        ap = os.path.join(REPO, rec["audio"]["guitar"].split("?")[0])
        amt = NA.get_or_run_amt_ensemble(tag, ap, float(clip["t0"]), float(clip["t1"]))
        ts_amt = amt["gaps"][0]
        op = 0.40 * amt["gaps"][2] + 0.50 * amt["fl"][2]
        bp_t, _, bp_o = amt["bp"]
        op = op + 0.10 * np.array([np.interp(ts_amt, bp_t, bp_o[:, k]) for k in range(88)]).T

        # Collect all beats in clip range
        beats_all = []
        for m in rec["measures"]:
            if m_lo <= m["num"] <= m_hi:
                for bi, b in enumerate(m["beats"]):
                    mid = 0.5 * (float(b["t"]) + float(b["end"]))
                    if float(clip["t0"]) <= mid <= float(clip["t1"]):
                        role = (b.get("role") or ("chik" if bi % 2 else "boom")).lower()
                        beats_all.append({
                            "m": int(m["num"]), "sub": b["sub"], "role": role,
                            "t": float(b["t"]), "end": float(b["end"]),
                        })

        bounds = snap_beats_precise(ap, beats_all, ts_amt, op)
        by_m = {}
        for b, (ts, te) in zip(beats_all, bounds):
            by_m.setdefault(b["m"], []).append({
                "sub": b["sub"],
                "role": b["role"],
                "gridStart": b["t"],
                "gridEnd": b["end"],
                "snapStart": ts,
                "snapEnd": te,
            })

        print(f"=== {tag} ({song}): {len(by_m)} bars ===", flush=True)
        for mnum in sorted(by_m.keys()):
            blist = by_m[mnum]
            if len(blist) < 2:
                continue
            bar_t0 = max(0.0, min(b["gridStart"] for b in blist) - 0.14)
            bar_t1 = max(b["gridEnd"] for b in blist) + 0.16
            dur = bar_t1 - bar_t0
            spec_b64, env_low, env_hi = render_bar_assets(ap, bar_t0, dur)
            beats_rel = []
            for b in blist:
                beats_rel.append({
                    "sub": b["sub"],
                    "role": b["role"],
                    "g0": round(b["gridStart"] - bar_t0, 4),
                    "g1": round(b["gridEnd"] - bar_t0, 4),
                    "s0": round(b["snapStart"] - bar_t0, 4),
                    "s1": round(b["snapEnd"] - bar_t0, 4),
                })
            bars_out.append({
                "id": f"{tag}_M{mnum}",
                "song": song,
                "clip": tag,
                "m": mnum,
                "t0": round(bar_t0, 4),
                "dur": round(dur, 4),
                "g100": f"{media_prefix}_guitar.mp3?v=2",
                "g50": f"{media_prefix}_guitar_50.mp3?v=2",
                "m100": f"{media_prefix}_mix.mp3?v=2",
                "m50": f"{media_prefix}_mix_50.mp3?v=2",
                "spec": spec_b64,
                "envLow": env_low,
                "envHi": env_hi,
                "beats": beats_rel,
            })

    out_p = os.path.join(REPO, "data/boundaries.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"bars": bars_out}, f, separators=(",", ":"))
    print(f"Saved {out_p} ({os.path.getsize(out_p)/1024:.1f} KB, {len(bars_out)} bars)", flush=True)


if __name__ == "__main__":
    main()
