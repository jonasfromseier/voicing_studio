"""Step 2A (Streaming, <300 MB RAM): Zero-AI MFSR + Blue-channel highlight recovery on all 6
remaining Margaret clips (sk2, tj, r1a, r1b, r2, jig), backing up originals to /tmp/hd_orig_backup/ first.
Upscales only the 3 neighboring 240x135 frames on the fly and streams output directly to ffmpeg.
"""
import os

import json, os, shutil, subprocess, sys, time
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rollout_all8_kling import REPO, ART, BACKUP, load_all, smoothstep
from rebuild_fullneck_ai import H_from_row, poly_fill_mask, uOf

os.makedirs(BACKUP, exist_ok=True)

CLIPS = [
    ("sk2", "media/margaret1_hd_w2.mp4",       1, 1),
    ("tj",  "media/margaret2_hd_w1.mp4",       2, 0),
    ("r1a", "media/margaret_reels_hd_w1a.mp4", 3, 0),
    ("r1b", "media/margaret_reels_hd_w1b.mp4", 3, 1),
    ("r2",  "media/margaret_reels_hd_w2.mp4",  3, 2),
    ("jig", "media/margaret_jigs_hd_w1.mp4",   4, 0),
]


def mfsr_upgrade_clip(tag, media_rel, poses, wN, w12):
    t0 = time.time()
    repo_mp4 = REPO + media_rel
    orig_dst = BACKUP + os.path.basename(media_rel)
    if not os.path.exists(orig_dst):
        shutil.copy2(repo_mp4, orig_dst)
        print(f"[{tag}] backed up original -> {orig_dst}", flush=True)

    # Keep ONLY tiny 240x135 raw_frames in RAM (~80 MB); stream hd & sam frame-by-frame!
    raw_frames = load_all(f"/tmp/raw25_{tag}.mp4", crop_h=135)
    N = len(raw_frames)
    assert len(poses) == N

    # Fast pass 1: sample every 15th frame at 240x135 to fit blue -> luma (~0.2s!)
    cap_s = cv2.VideoCapture(f"/tmp/sam/{tag}_sam.mp4")
    bs, ys = [], []
    for i in range(N):
        ok, fs = cap_s.read()
        if not ok:
            break
        if i % 15 != 0:
            continue
        hm240 = cv2.resize(cv2.cvtColor(fs, cv2.COLOR_BGR2GRAY), (240, 135), interpolation=cv2.INTER_NEAREST) > 127
        if hm240.mean() > 0.35:
            continue
        f = raw_frames[i].astype(np.float32)
        B, G, R = f[..., 0], f[..., 1], f[..., 2]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        okp = hm240 & (R < 238) & (G < 238) & (Y > 110) & (R > B + 6)
        if okp.sum() > 15:
            bs.append(B[okp]); ys.append(Y[okp])
    cap_s.release()
    if bs:
        a_fit, c_fit = np.polyfit(np.concatenate(bs).astype(np.float64), np.concatenate(ys).astype(np.float64), 1)
    else:
        a_fit, c_fit = 0.85, 65.0

    # Fill nearest valid pose
    P_fill = list(poses)
    last = None
    for i in range(N):
        if P_fill[i] and (len(P_fill[i]) <= 8 or P_fill[i][8] >= 0.35):
            last = P_fill[i]
        elif last is not None:
            P_fill[i] = last
    for i in range(N - 1, -1, -1):
        if P_fill[i] is None and i + 1 < N:
            P_fill[i] = P_fill[i + 1]

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    # Stream directly into ffmpeg stdin!
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "960x540", "-r", "25.000", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-g", "25", "-keyint_min", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", repo_mp4,
    ]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    cap_hd = cv2.VideoCapture(orig_dst)
    cap_sam = cv2.VideoCapture(f"/tmp/sam/{tag}_sam.mp4")

    raw_cache = {}

    def get_raw_up(idx):
        if idx not in raw_cache:
            up = cv2.resize(raw_frames[idx], (960, 540), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            gr = cv2.cvtColor(cv2.resize(raw_frames[idx], (480, 270), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
            raw_cache[idx] = (up, gr)
        # Evict old entries > 2 behind
        for old_k in [k for k in raw_cache if k < idx - 2]:
            del raw_cache[old_k]
        return raw_cache[idx]

    mid_before, mid_after = None, None
    mid_idx = N // 2

    for i in range(N):
        ok1, f_hd = cap_hd.read()
        ok2, f_sam = cap_sam.read()
        assert ok1 and ok2
        hm_raw = cv2.cvtColor(f_sam, cv2.COLOR_BGR2GRAY) > 127
        ru_i, rg_i = get_raw_up(i)

        B_f, G_f, R_f = ru_i[..., 0], ru_i[..., 1], ru_i[..., 2]
        bright_or_skin = ((R_f > 180) & (G_f > 160)) | ((R_f > B_f + 8) & (R_f > 115))
        if hm_raw.mean() < 0.35 and hm_raw.sum() > 500:
            hm_s = cv2.resize(hm_raw.astype(np.uint8), (240, 135), interpolation=cv2.INTER_NEAREST)
            hm_c_s = cv2.morphologyEx(hm_s, cv2.MORPH_CLOSE, k7)
            near_s = cv2.dilate(hm_c_s, k11)
            hm_closed = cv2.resize(hm_c_s, (960, 540), interpolation=cv2.INTER_NEAREST) > 0
            near_hand = cv2.resize(near_s, (960, 540), interpolation=cv2.INTER_NEAREST) > 0
            rec_mask = hm_closed | (near_hand & bright_or_skin)
        else:
            H = H_from_row(P_fill[i], wN, w12)
            neck_band = poly_fill_mask(H, None, wN, w12, -0.05, float(uOf(18.0)), -1.2, 3.0) > 0
            rec_mask = neck_band & bright_or_skin

        rm_s = cv2.morphologyEx(cv2.resize(rec_mask.astype(np.uint8), (240, 135), interpolation=cv2.INTER_NEAREST), cv2.MORPH_CLOSE, k7)
        rec_mask = cv2.resize(rm_s, (960, 540), interpolation=cv2.INTER_NEAREST) > 0
        a_hand = cv2.GaussianBlur(rec_mask.astype(np.float32), (0, 0), 1.5)[..., None]

        ys_m, xs_m = np.where(rec_mask)
        hd_up = f_hd.copy()
        if len(xs_m) > 50:
            rx0 = max(0, int(xs_m.min()) - 24); rx1 = min(960, int(xs_m.max()) + 25)
            ry0 = max(0, int(ys_m.min()) - 24); ry1 = min(540, int(ys_m.max()) + 25)
            rh, rw = ry1 - ry0, rx1 - rx0
            rx0s, rx1s = rx0 // 2, max(rx0 // 2 + 8, (rx1 + 1) // 2)
            ry0s, ry1s = ry0 // 2, max(ry0 // 2 + 8, (ry1 + 1) // 2)
            g_ref = np.ascontiguousarray(rg_i[ry0s:ry1s, rx0s:rx1s])
            c_ref = ru_i[ry0:ry1, rx0:rx1]
            acc_rgb = c_ref.copy(); w_sum = np.ones((rh, rw, 1), np.float32)
            gy, gx = np.mgrid[0:rh, 0:rw].astype(np.float32)
            for dt in (-1, 1):
                j = min(N - 1, max(0, i + dt))
                if j == i:
                    continue
                ru_j, rg_j = get_raw_up(j)
                g_nbr = np.ascontiguousarray(rg_j[ry0s:ry1s, rx0s:rx1s])
                c_nbr = ru_j[ry0:ry1, rx0:rx1]
                fl_s = dis.calc(g_ref, g_nbr, None)
                fx = cv2.resize(fl_s[..., 0], (rw, rh), interpolation=cv2.INTER_LINEAR) * (rw / float(g_ref.shape[1]))
                fy = cv2.resize(fl_s[..., 1], (rw, rh), interpolation=cv2.INTER_LINEAR) * (rh / float(g_ref.shape[0]))
                warped = cv2.remap(c_nbr, gx + fx, gy + fy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                diff = np.abs(warped - c_ref).mean(axis=2, keepdims=True)
                wt = 0.85 * np.exp(-((diff / 10.0) ** 2))
                acc_rgb += wt * warped; w_sum += wt
            sr_roi = acc_rgb / w_sum
            hd_roi = f_hd[ry0:ry1, rx0:rx1].astype(np.float32)

            B_sr, G_sr, R_sr = sr_roi[..., 0], sr_roi[..., 1], sr_roi[..., 2]
            B_h, G_h, R_h = hd_roi[..., 0], hd_roi[..., 1], hd_roi[..., 2]
            Y_h = 0.299 * R_h + 0.587 * G_h + 0.114 * B_h
            Y_sr = 0.299 * R_sr + 0.587 * G_sr + 0.114 * B_sr

            w_clip = cv2.GaussianBlur(smoothstep(200.0, 244.0, np.maximum(R_sr, G_sr)), (0, 0), 1.8)
            Yb = a_fit * B_sr + c_fit
            Yh = (1.0 - w_clip) * Y_h + w_clip * np.maximum(Yb, Y_h * 0.84)

            knee, out_max, top = 148.0, 224.0, max(265.0, float(np.percentile(Yh, 99.5)))
            span = out_max - knee; k_exp = span * 0.85
            over = np.clip(Yh - knee, 0.0, None)
            Yt = np.where(Yh > knee, knee + span * (1.0 - np.exp(-over / k_exp)) / (1.0 - np.exp(-(top - knee) / k_exp)), Yh)

            dB_fine = cv2.GaussianBlur(B_sr, (0, 0), 1.2) - cv2.GaussianBlur(B_sr, (0, 0), 5.5)
            dB_mid  = cv2.GaussianBlur(B_sr, (0, 0), 2.5) - cv2.GaussianBlur(B_sr, (0, 0), 11.0)
            valley = np.minimum(0.0, dB_mid) * 1.10
            dY_usm = Yt - cv2.GaussianBlur(Yt, (0, 0), 2.6)
            Yn = Yt + w_clip * (1.45 * dB_fine + 0.35 * dB_mid) + valley + 0.35 * dY_usm

            ycrcb = cv2.cvtColor(np.clip(hd_roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)
            rm_roi = rec_mask[ry0:ry1, rx0:rx1]
            ok_skin = rm_roi & (R_sr < 228) & (G_sr < 228) & (Y_sr > 110) & (R_sr > B_sr + 6)
            if ok_skin.sum() > 50:
                skin_cr = float(np.median(ycrcb[..., 1][ok_skin]))
                skin_cb = float(np.median(ycrcb[..., 2][ok_skin]))
            else:
                skin_cr, skin_cb = 146.0, 114.0
            ycrcb[..., 1] = ycrcb[..., 1] * (1.0 - 0.72 * w_clip) + skin_cr * (0.72 * w_clip)
            ycrcb[..., 2] = ycrcb[..., 2] * (1.0 - 0.72 * w_clip) + skin_cb * (0.72 * w_clip)
            ycrcb[..., 0] = np.clip(Yn, 0, 255)
            rec_roi = cv2.cvtColor(np.clip(ycrcb, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR).astype(np.float32)

            a_roi = a_hand[ry0:ry1, rx0:rx1]
            hd_up[ry0:ry1, rx0:rx1] = np.clip(rec_roi * a_roi + hd_roi * (1.0 - a_roi), 0, 255).astype(np.uint8)

        ff.stdin.write(hd_up.tobytes())
        if i == mid_idx:
            mid_before = f_hd.copy()
            mid_after = hd_up.copy()

    cap_hd.release(); cap_sam.release()
    ff.stdin.close(); ff.wait()
    if ff.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {tag}")
    print(f"[{tag}] MFSR+Blue upgraded {media_rel} ({os.path.getsize(repo_mp4)/1e6:.2f} MB, a={a_fit:.2f} c={c_fit:.1f}) in {time.time()-t0:.1f}s", flush=True)
    return mid_before, mid_after


def main():
    raw = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])

    rows = []
    for tag, mrel, ri, ci in CLIPS:
        c = recs[ri]["hdClips"][ci]
        bt = recs[ri]["boardTracks"]
        b_im, a_im = mfsr_upgrade_clip(tag, mrel, c["p"], bt["wNut"], bt["w12"])
        cv2.putText(b_im, f"{tag} BEFORE (clipped glare)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 170, 255), 2)
        cv2.putText(a_im, f"{tag} AFTER MFSR+Blue recovery", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 255, 140), 2)
        rows.append(np.hstack([cv2.resize(b_im, (480, 270)), cv2.resize(a_im, (480, 270))]))
    cv2.imwrite("/tmp/marg6_mfsr_ab.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved /tmp/marg6_mfsr_ab.jpg", flush=True)


if __name__ == "__main__":
    main()
