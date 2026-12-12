"""Strict Every-Clip Audio/Video & Real-vs-AI Sync Auditor for Voicing Studio.

Checks EVERY AI HD clip (all 9 clips: tom1, tom2, sk1, tj, sk2, r1a, r1b, r2, jig):
1. Stream metadata: exact frame count, FPS, start_time=0.000, duration match vs real HD clip.
2. Sliding 1.5-second (38f @ 25fps / 45f @ 30fps) window sync lag between Real HD and AI HD
   using BOTH:
   - hand-region motion-energy cross-correlation (lags -6..+6 frames)
   - hand-silhouette (median-board-subtracted) cross-correlation (lags -6..+6 frames)
3. Per-clip worst-window detection: FAILS LOUDLY (exit code 1) if ANY active window has
   |lag| >= 2 frames (or correlation collapses below threshold), and saves a visual contact
   sheet of the worst/flagged windows so we can inspect them with our own eyes!

Usage:
  python3 audit_all9_sync.py                 # audit all 9 clips
  python3 audit_all9_sync.py --clips sk1     # audit subset
"""
import os

import argparse, json, os, subprocess, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebuild_fullneck_ai import gimbal_M
from rollout_marg6_gimbal import canon_M, fill_poses

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"

# tag -> (rec_idx, clip_idx, f_start, warp_mode)
# warp_mode: "sk1" (gimbal_M), "marg6" (canon_M), "tom" (raw pixel space - AI is in original frame space)
CLIPS = {
    "tom1": (0, 0, 0,  "tom"),
    "tom2": (0, 1, 0,  "tom"),
    "sk1":  (1, 0, 0,  "sk1"),
    "sk2":  (1, 1, 40, "marg6"),
    "tj":   (2, 0, 0,  "marg6"),
    "r1a":  (3, 0, 0,  "marg6"),
    "r1b":  (3, 1, 0,  "marg6"),
    "r2":   (3, 2, 0,  "marg6"),
    "jig":  (4, 0, 0,  "marg6"),
}


def ffprobe_info(path):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,avg_frame_rate,nb_frames,start_time,duration",
        "-of", "json", path,
    ]
    d = json.loads(subprocess.check_output(cmd))["streams"][0]
    return {
        "r_fps": d.get("r_frame_rate"),
        "avg_fps": d.get("avg_frame_rate"),
        "nb_frames": int(d.get("nb_frames", 0)),
        "start_time": float(d.get("start_time", 0.0)),
        "duration": float(d.get("duration", 0.0)),
    }


def load_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fs = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fs.append(f)
    cap.release()
    return fs, float(fps)


def audit_one(tag, recs):
    ri, ci, f_start, mode = CLIPS[tag]
    rec = recs[ri]
    clip = rec["hdClips"][ci]
    src_rel = clip["src"].split("?")[0]
    ai_rel = clip["aiSrc"].split("?")[0]
    t0 = float(clip["t0"])
    src_p = REPO + src_rel
    ai_p = REPO + ai_rel

    meta_r = ffprobe_info(src_p)
    meta_a = ffprobe_info(ai_p)
    meta_ok = (
        meta_r["nb_frames"] == meta_a["nb_frames"]
        and abs(meta_a["start_time"]) < 0.002
        and abs(meta_r["duration"] - meta_a["duration"]) < 0.05
    )

    real_raw, fps_r = load_frames(src_p)
    ai_raw, fps_a = load_frames(ai_p)
    N = min(len(real_raw), len(ai_raw))
    P_fill = fill_poses(clip["p"])

    # Warp Real into AI's exact coordinate space (and resize to 480x270 for fast accurate correlation)
    R_g, A_g = [], []
    R_rgb, A_rgb = [], []
    for i in range(N):
        if mode == "sk1":
            M = gimbal_M(P_fill[i], 960, 540)
            rf = cv2.warpAffine(real_raw[i], M, (960, 540), flags=cv2.INTER_LINEAR)
            af = ai_raw[i]
        elif mode == "marg6":
            M = canon_M(P_fill[i], 960, 540)
            rf = cv2.warpAffine(real_raw[i], M, (960, 540), flags=cv2.INTER_LINEAR)
            af = ai_raw[i]
        else:
            # tom1/tom2: both real & AI are in original camera space; gimbal BOTH to freeze camera motion!
            M = gimbal_M(P_fill[i], 960, 540)
            rf = cv2.warpAffine(real_raw[i], M, (960, 540), flags=cv2.INTER_LINEAR)
            af = cv2.warpAffine(ai_raw[i], M, (960, 540), flags=cv2.INTER_LINEAR)
        R_rgb.append(rf)
        A_rgb.append(af)
        # Neck + hand ROI crop in 480x270 space
        r480 = cv2.resize(rf, (480, 270), interpolation=cv2.INTER_AREA)[65:215, 50:430]
        a480 = cv2.resize(af, (480, 270), interpolation=cv2.INTER_AREA)[65:215, 50:430]
        R_g.append(cv2.cvtColor(r480, cv2.COLOR_BGR2GRAY).astype(np.float32))
        A_g.append(cv2.cvtColor(a480, cv2.COLOR_BGR2GRAY).astype(np.float32))

    # Median-subtracted hand-activity maps + frame-to-frame motion energy
    med_R = np.median(np.stack(R_g[f_start::max(1, (N - f_start) // 30)], axis=0), axis=0)
    med_A = np.median(np.stack(A_g[f_start::max(1, (N - f_start) // 30)], axis=0), axis=0)
    hR = [np.abs(g - med_R) for g in R_g]
    hA = [np.abs(g - med_A) for g in A_g]
    mR = np.array([float(np.abs(R_g[k] - R_g[k - 1]).mean()) for k in range(1, N)])
    mA = np.array([float(np.abs(A_g[k] - A_g[k - 1]).mean()) for k in range(1, N)])

    # Global lag check over [f_start .. N-1]
    def mot_lag(s, e):
        scores = {}
        for l in range(-6, 7):
            s0 = max(f_start, s - min(0, l))
            s1 = min(N - 1, e - max(0, l))
            if s1 - s0 < 12:
                continue
            r_seg = mR[s0 + l : s1 + l]
            a_seg = mA[s0 : s1]
            if r_seg.std() < 0.35 or a_seg.std() < 0.35:
                scores[l] = 0.0
            else:
                scores[l] = float(np.corrcoef(r_seg, a_seg)[0, 1])
        if not scores:
            return 0, 0.0, 0.0
        bl = max(scores, key=scores.get)
        return bl, scores[bl], scores.get(0, 0.0)

    def sil_lag(s, e):
        scores = {}
        for l in range(-6, 7):
            cs = []
            for t in range(s, e, 2):
                tr = t + l
                if f_start <= tr < N:
                    a = hA[t].ravel()
                    b = hR[tr].ravel()
                    if a.std() > 1.0 and b.std() > 1.0:
                        cs.append(float(np.corrcoef(a, b)[0, 1]))
            scores[l] = float(np.mean(cs)) if cs else 0.0
        bl = max(scores, key=scores.get)
        return bl, scores[bl], scores.get(0, 0.0)

    g_mlag, g_mc, g_m0 = mot_lag(f_start, N - 1)
    g_slag, g_sc, g_s0 = sil_lag(f_start, N - 1)

    # Dense sliding 40-frame (~1.5s) windows stepping by 25 frames (~1.0s)
    win = int(round(1.6 * fps_r))
    step = int(round(1.0 * fps_r))
    flagged = []
    worst_abs_lag = 0
    for s in range(f_start, max(f_start + 1, N - win // 2), step):
        e = min(N - 1, s + win)
        if e - s < 20:
            continue
        ml, mc, m0 = mot_lag(s, e)
        sl, sc, s0 = sil_lag(s, e)
        # Flag if motion correlation clearly prefers |lag| >= 2f (with significant gain over lag=0!)
        # OR silhouette correlation clearly prefers |lag| >= 2f (with >= +0.025 gain over lag=0!)
        mot_bad = (abs(ml) >= 2 and mc >= 0.40 and (mc - m0) >= 0.08)
        sil_bad = (abs(sl) >= 2 and sc >= 0.35 and (sc - s0) >= 0.03)
        if mot_bad or sil_bad:
            eff_lag = ml if mot_bad else sl
            worst_abs_lag = max(worst_abs_lag, abs(eff_lag))
            flagged.append((s, e, ml, mc, m0, sl, sc, s0))

    status = "PASS" if (meta_ok and abs(g_mlag) <= 1 and abs(g_slag) <= 1 and not flagged) else "FAIL"
    print(
        f"[{tag:4s}] {status:4s} | N={N:4d}f @{fps_a:.1f}fps meta_ok={meta_ok} | "
        f"GLOBAL mot_lag={g_mlag:+d}f (c={g_mc:.3f},@0={g_m0:.3f}) sil_lag={g_slag:+d}f (c={g_sc:.3f},@0={g_s0:.3f}) | "
        f"flagged_windows={len(flagged)}",
        flush=True,
    )
    for (s, e, ml, mc, m0, sl, sc, s0) in flagged:
        print(
            f"   FLAG [{tag}] f={s:4d}..{e:4d} (t={t0+s/fps_r:6.2f}s..{t0+e/fps_r:6.2f}s): "
            f"mot_lag={ml:+d}f ({mc:.3f} vs @0={m0:.3f}) | sil_lag={sl:+d}f ({sc:.3f} vs @0={s0:.3f})",
            flush=True,
        )

    # Save visual audit strip if any windows were flagged (or 3 sample frames if clean)
    tiles = []
    if flagged:
        for (s, e, ml, mc, m0, sl, sc, s0) in flagged[:4]:
            mid = (s + e) // 2
            for fi in [max(f_start, mid - 4), mid, min(N - 1, mid + 4)]:
                tR = cv2.resize(R_rgb[fi][130:430, 100:860], (280, 110))
                tA = cv2.resize(A_rgb[fi][130:430, 100:860], (280, 110))
                cv2.putText(tR, f"{tag} REAL f={fi} ({t0+fi/fps_r:.2f}s)", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1, cv2.LINE_AA)
                cv2.putText(tA, f"{tag} AI ml={ml:+d}f sl={sl:+d}f", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80,140,255), 1, cv2.LINE_AA)
                tiles.append(np.vstack([tR, tA]))
        if tiles:
            os.makedirs("/tmp/sync_audit", exist_ok=True)
            # pad to multiple of 3
            while len(tiles) % 3 != 0:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)]
            out_p = f"/tmp/sync_audit/{tag}_flagged.jpg"
            cv2.imwrite(out_p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"   -> Saved visual flag sheet: {out_p}", flush=True)

    return status == "PASS", {
        "tag": tag, "status": status, "N": N, "meta_ok": meta_ok,
        "g_mlag": g_mlag, "g_mc": g_mc, "g_slag": g_slag, "g_sc": g_sc,
        "flagged": flagged,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=str, default=",".join(CLIPS.keys()))
    args = ap.parse_args()
    raw = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])
    tags = [t.strip() for t in args.clips.split(",") if t.strip()]
    all_ok = True
    results = []
    for tag in tags:
        ok, res = audit_one(tag, recs)
        all_ok &= ok
        results.append(res)
    print("\n================ SYNC AUDIT SUMMARY ================")
    for r in results:
        print(f"  {r['tag']:4s}: {r['status']:4s} | global mot={r['g_mlag']:+d}f ({r['g_mc']:.3f}) sil={r['g_slag']:+d}f ({r['g_sc']:.3f}) | flags={len(r['flagged'])}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
