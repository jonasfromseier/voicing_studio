"""Build full 694-frame sk1 Clean Board v3 + Method #3 (MFSR + Blue-Channel) video (960x540 and 1280x720 @ 25fps)
and export 3 overlapping <=10s chunks for Kling O1 Edit Pro:
  chunk0: [0, 240)   = 9.60s
  chunk1: [228, 468) = 9.60s (12f = 0.48s overlap with chunk0)
  chunk2: [456, 694) = 9.52s (12f = 0.48s overlap with chunk1)
"""
import os

import json, os, subprocess, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecc_track import uOf, H_from_row
from render_sk1_v3 import board_uv, synth_board_v3, wN, w12

OUT = "/tmp/sk1_kling_full/"
os.makedirs(OUT, exist_ok=True)

CHUNKS = [(0, 240), (228, 468), (456, 694)]

def smoothstep(a, b, x):
    t = np.clip((x - a) / max(1e-6, (b - a)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def load_all(path, crop_h=None):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok: break
        if crop_h is not None:
            f = f[:crop_h]
        out.append(f)
    cap.release()
    return out

def write_mp4(frames, path, crf=14, scale_to=None):
    h, w = frames[0].shape[:2]
    ow, oh = (w, h) if scale_to is None else scale_to
    p = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}", "-r", "25", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", path
    ], stdin=subprocess.PIPE)
    for im in frames:
        if scale_to is not None:
            im = cv2.resize(im, (ow, oh), interpolation=cv2.INTER_LANCZOS4)
        p.stdin.write(im.tobytes())
    p.stdin.close(); p.wait()
    print(f"wrote {path} ({ow}x{oh}, {len(frames)}f, {len(frames)/25.0:.2f}s, {os.path.getsize(path)/1e6:.2f} MB)", flush=True)

def main():
    E3 = json.load(open("/tmp/sam/sk1_v3.json"))
    raw_frames = load_all("/tmp/raw25_sk1.mp4", crop_h=135)
    hd_frames = load_all(os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "media/margaret1_hd_w1.mp4"))
    hand_ms = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127 for f in load_all("/tmp/sam/sk1_sam.mp4")]
    board_ms = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127 for f in load_all("/tmp/sam/sk1_board_sam.mp4")]
    N = len(hd_frames)
    assert N == 694 and len(raw_frames) == N and len(hand_ms) == N and len(board_ms) == N

    raw_up = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_CUBIC).astype(np.float32) for f in raw_frames]
    raw_gray = [cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_BGR2GRAY) for f in raw_up]

    # Fit blue -> luma on unclipped skin inside SAM2 hand mask across all frames (sampled every 2 frames)
    bs, ys = [], []
    for i in range(0, N, 2):
        f = raw_up[i]; hm = hand_ms[i]
        B, G, R = f[..., 0], f[..., 1], f[..., 2]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        ok = hm & (R < 238) & (G < 238) & (Y > 120) & (R > B + 8)
        if ok.sum() > 20:
            bs.append(B[ok]); ys.append(Y[ok])
    a_fit, c_fit = np.polyfit(np.concatenate(bs).astype(np.float64), np.concatenate(ys).astype(np.float64), 1)
    print(f"Full sk1 skin fit: Y ≈ {a_fit:.3f} * B + {c_fit:.2f}", flush=True)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    base_frames = load_all(OUT + "sk1_baseline_cleanboard.mp4")
    assert len(base_frames) == N
    m3_frames = []

    for i in range(N):
        if i % 150 == 0:
            print(f"  processing frame {i}/{N}...", flush=True)
        hm = hand_ms[i]
        f_hd = hd_frames[i]
        base_im = base_frames[i]
        a_hand = cv2.GaussianBlur(hm.astype(np.float32), (0, 0), 1.0)[..., None]

        # Hand bounding box ROI for MFSR + blue-channel highlight/crease recovery
        ys_m, xs_m = np.where(hm)
        if len(xs_m) > 50:
            rx0 = max(0, int(xs_m.min()) - 28); rx1 = min(960, int(xs_m.max()) + 29)
            ry0 = max(0, int(ys_m.min()) - 28); ry1 = min(540, int(ys_m.max()) + 29)
            rh, rw = ry1 - ry0, rx1 - rx0
            g_ref = np.ascontiguousarray(raw_gray[i][ry0:ry1, rx0:rx1])
            c_ref = raw_up[i][ry0:ry1, rx0:rx1]
            acc_rgb = c_ref.copy(); w_sum = np.ones((rh, rw, 1), np.float32)
            gy, gx = np.mgrid[0:rh, 0:rw].astype(np.float32)
            for dt in (-1, 1):
                j = min(N - 1, max(0, i + dt))
                if j == i: continue
                g_nbr = np.ascontiguousarray(raw_gray[j][ry0:ry1, rx0:rx1])
                c_nbr = raw_up[j][ry0:ry1, rx0:rx1]
                flow = dis.calc(g_ref, g_nbr, None)
                warped = cv2.remap(c_nbr, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                diff = np.abs(warped - c_ref).mean(axis=2, keepdims=True)
                wt = 0.85 * np.exp(-((diff / 10.0) ** 2))
                acc_rgb += wt * warped; w_sum += wt
            sr_roi = acc_rgb / w_sum

            hd_roi = f_hd[ry0:ry1, rx0:rx1].astype(np.float32)
            B_sr, G_sr, R_sr = sr_roi[..., 0], sr_roi[..., 1], sr_roi[..., 2]
            B_h, G_h, R_h = hd_roi[..., 0], hd_roi[..., 1], hd_roi[..., 2]
            Y_h = 0.299 * R_h + 0.587 * G_h + 0.114 * B_h
            Y_sr = 0.299 * R_sr + 0.587 * G_sr + 0.114 * B_sr

            w_clip = cv2.GaussianBlur(smoothstep(205.0, 246.0, np.maximum(R_sr, G_sr)), (0, 0), 1.8)
            Yb = a_fit * B_sr + c_fit
            Yh = (1.0 - w_clip) * Y_h + w_clip * np.maximum(Yb, Y_h * 0.88)

            knee, out_max, top = 152.0, 226.0, max(265.0, float(np.percentile(Yh, 99.5)))
            span = out_max - knee; k_exp = span * 0.85
            over = np.clip(Yh - knee, 0.0, None)
            Yt = np.where(Yh > knee, knee + span * (1.0 - np.exp(-over / k_exp)) / (1.0 - np.exp(-(top - knee) / k_exp)), Yh)

            dB_fine = cv2.GaussianBlur(B_sr, (0, 0), 1.2) - cv2.GaussianBlur(B_sr, (0, 0), 5.5)
            dB_mid  = cv2.GaussianBlur(B_sr, (0, 0), 2.5) - cv2.GaussianBlur(B_sr, (0, 0), 11.0)
            valley = np.minimum(0.0, dB_mid) * 1.10
            dY_usm = Yt - cv2.GaussianBlur(Yt, (0, 0), 2.6)
            Yn = Yt + w_clip * (1.45 * dB_fine + 0.35 * dB_mid) + valley + 0.35 * dY_usm

            ycrcb = cv2.cvtColor(np.clip(hd_roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)
            hm_roi = hm[ry0:ry1, rx0:rx1]
            ok_skin = hm_roi & (R_sr < 230) & (G_sr < 230) & (Y_sr > 110)
            if ok_skin.sum() > 50:
                skin_cr = float(np.median(ycrcb[..., 1][ok_skin]))
                skin_cb = float(np.median(ycrcb[..., 2][ok_skin]))
                ycrcb[..., 1] = ycrcb[..., 1] * (1.0 - 0.65 * w_clip) + skin_cr * (0.65 * w_clip)
                ycrcb[..., 2] = ycrcb[..., 2] * (1.0 - 0.65 * w_clip) + skin_cb * (0.65 * w_clip)
            ycrcb[..., 0] = np.clip(Yn, 0, 255)
            rec_roi = cv2.cvtColor(np.clip(ycrcb, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR).astype(np.float32)

            m3_im = base_im.copy()
            a_roi = a_hand[ry0:ry1, rx0:rx1]
            m3_im[ry0:ry1, rx0:rx1] = np.clip(rec_roi * a_roi + base_im[ry0:ry1, rx0:rx1].astype(np.float32) * (1.0 - a_roi), 0, 255).astype(np.uint8)
        else:
            m3_im = base_im
        m3_frames.append(m3_im)

    write_mp4(m3_frames, OUT + "sk1_m3_cleanboard.mp4", crf=16)

    for ci, (a, b) in enumerate(CHUNKS):
        write_mp4(m3_frames[a:b], OUT + f"chunk{ci}_720p.mp4", crf=14, scale_to=(1280, 720))

    # Save f=140 full 720p frame for close-up Nano Banana reference still
    cv2.imwrite(OUT + "f140_m3_full.png", cv2.resize(m3_frames[140], (1280, 720), interpolation=cv2.INTER_LANCZOS4))
    print("Done prep_sk1_kling_full.py", flush=True)

if __name__ == "__main__":
    main()
