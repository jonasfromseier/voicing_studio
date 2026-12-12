"""Prepare 5-second sk1 hand-upscaling shootout (f=425..549, 125 frames @ 25fps):
- Baseline: Clean Board v3 + current FlashVSR+ hand
- Method #3: Zero-hallucination mask-only multi-frame optical-flow SR + blue-channel highlight/crease recovery (from raw25 VHS)
- Tight hand-crop input video (for SeedVR2 #1) + 720p Clean Board+hand input video (for Kling O1 #2) + f=444 still for Nano Banana reference.
"""
import json, subprocess, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecc_track import pl, uOf, H_from_row
from render_sk1_v3 import board_uv, synth_board_v3, draw_fret_numbers, wN, w12

OUT = "/tmp/hand_shootout/"
import os; os.makedirs(OUT, exist_ok=True)
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"

F0, F1 = 425, 550  # 125 frames = 5.0s @ 25fps (includes f=444 and active chord moves)
PAD = 3            # extra frames on each side for 5-frame optical flow window

def smoothstep(a, b, x):
    t = np.clip((x - a) / max(1e-6, (b - a)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def load_range(path, a, b, crop_h=None):
    cap = cv2.VideoCapture(path)
    cap.set(1, a)
    out = []
    for _ in range(b - a):
        ok, f = cap.read()
        assert ok, f"read failed on {path}"
        if crop_h is not None:
            f = f[:crop_h]
        out.append(f)
    cap.release()
    return out

def main():
    E3 = json.load(open("/tmp/sam/sk1_v3.json"))
    ra, rb = F0 - PAD, F1 + PAD
    raw_frames = load_range("/tmp/raw25_sk1.mp4", ra, rb, crop_h=135)
    hd_frames = load_range(os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "media/margaret1_hd_w1.mp4"), F0, F1)
    hand_ms = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127 for f in load_range("/tmp/sam/sk1_sam.mp4", F0, F1)]
    board_ms = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > 127 for f in load_range("/tmp/sam/sk1_board_sam.mp4", F0, F1)]

    # 1. Upscale raw frames 4x (bicubic) for multi-frame optical flow SR
    raw_up = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_CUBIC).astype(np.float32) for f in raw_frames]
    raw_gray = [cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_BGR2GRAY) for f in raw_up]

    # Fit blue -> luma strictly on unclipped skin pixels INSIDE the SAM2 hand mask
    bs, ys = [], []
    for i in range(F1 - F0):
        f = raw_up[i + PAD]
        hm = hand_ms[i]
        B, G, R = f[..., 0], f[..., 1], f[..., 2]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        ok = hm & (R < 238) & (G < 238) & (Y > 120) & (R > B + 8)
        if ok.sum() > 20:
            bs.append(B[ok]); ys.append(Y[ok])
    a_fit, c_fit = np.polyfit(np.concatenate(bs).astype(np.float64), np.concatenate(ys).astype(np.float64), 1)
    print(f"Hand-mask skin fit: Y ≈ {a_fit:.3f} * B + {c_fit:.2f} (n={sum(len(x) for x in bs)})", flush=True)

    # 2. Compute smooth hand crop trajectory (fixed 360x270 box -> 4:3, hand fills ~60-70%)
    CW_C, CH_C = 360, 270
    cxs, cys = [], []
    for hm in hand_ms:
        ys_m, xs_m = np.where(hm)
        if len(xs_m) > 50:
            cxs.append(float(xs_m.mean())); cys.append(float(ys_m.mean()))
        else:
            cxs.append(cxs[-1] if cxs else 480.0); cys.append(cys[-1] if cys else 270.0)
    # Smooth trajectory with Gaussian filter so crop doesn't jitter
    k_sm = cv2.getGaussianKernel(15, 3.5)[:, 0]
    cxs_s = np.convolve(np.pad(cxs, 7, mode="edge"), k_sm, mode="valid")
    cys_s = np.convolve(np.pad(cys, 7, mode="edge"), k_sm, mode="valid")
    crop_boxes = []
    for cx, cy in zip(cxs_s, cys_s):
        x0 = int(round(np.clip(cx - CW_C / 2, 0, 960 - CW_C)))
        y0 = int(round(np.clip(cy - CH_C / 2, 0, 540 - CH_C)))
        crop_boxes.append([x0, y0, CW_C, CH_C])
    json.dump({"f0": F0, "f1": F1, "boxes": crop_boxes}, open(OUT + "crop_boxes.json", "w"))

    # 3. Multi-frame optical-flow SR + mask-only blue-channel highlight & crease recovery
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    yy, xx = np.mgrid[0:540, 0:960].astype(np.float32)

    base_frames = []
    m3_frames = []
    m3_hand_crops = []

    for idx in range(F1 - F0):
        fi = F0 + idx
        hm = hand_ms[idx]
        bm = board_ms[idx]
        H = H_from_row(E3["p"][fi], wN, w12)

        # Render Clean Board v3 background (same for all methods!)
        f_hd = hd_frames[idx]
        ff_hd = f_hd.astype(np.float32) / 255.0
        gray_hd = cv2.cvtColor(f_hd, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] / 255.0
        dim = np.repeat(gray_hd, 3, -1) * 0.26
        u, v = board_uv(H)
        syn, on = synth_board_v3(u, v)
        ona = cv2.GaussianBlur(on.astype(np.float32), (0, 0), 0.7)[..., None]
        board_d15 = cv2.dilate(bm.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        supp = (board_d15 | ((u > -0.025) & (u < float(uOf(20.6))) & (v > -0.14) & (v < 1.18))) & (~on) & (~hm)
        supp_f = cv2.GaussianBlur(supp.astype(np.float32), (0, 0), 1.5)[..., None]
        dim_bg = dim * (1.0 - 0.75 * supp_f)
        bgB = syn * ona + dim_bg * (1.0 - ona)
        a_hand = cv2.GaussianBlur(hm.astype(np.float32), (0, 0), 1.0)[..., None]

        # --- Baseline: Clean Board + FlashVSR+ hand ---
        base_im = np.clip((ff_hd * a_hand + bgB * (1.0 - a_hand)) * 255.0, 0, 255).astype(np.uint8)
        base_frames.append(base_im)

        # --- Method #3: Multi-frame DIS optical flow SR on ROI around hand ---
        x0, y0, cw, ch = crop_boxes[idx]
        # Pad ROI slightly for safe flow warping
        rx0, ry0 = max(0, x0 - 24), max(0, y0 - 24)
        rx1, ry1 = min(960, x0 + cw + 24), min(540, y0 + ch + 24)
        rh, rw = ry1 - ry0, rx1 - rx0
        g_ref = np.ascontiguousarray(raw_gray[idx + PAD][ry0:ry1, rx0:rx1])
        c_ref = raw_up[idx + PAD][ry0:ry1, rx0:rx1]
        acc_rgb = c_ref.copy()
        w_sum = np.ones((rh, rw, 1), np.float32)
        gy, gx = np.mgrid[0:rh, 0:rw].astype(np.float32)

        for dt in (-2, -1, 1, 2):
            g_nbr = np.ascontiguousarray(raw_gray[idx + PAD + dt][ry0:ry1, rx0:rx1])
            c_nbr = raw_up[idx + PAD + dt][ry0:ry1, rx0:rx1]
            flow = dis.calc(g_ref, g_nbr, None)  # flow from ref -> nbr
            warped = cv2.remap(c_nbr, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            # Bilateral weight: reject ghosting where warped pixel differs from ref
            diff = np.abs(warped - c_ref).mean(axis=2, keepdims=True)
            t_decay = 0.85 if abs(dt) == 1 else 0.55
            wt = t_decay * np.exp(-((diff / 10.0) ** 2))
            acc_rgb += wt * warped
            w_sum += wt

        sr_roi = acc_rgb / w_sum

        # Blue-channel highlight recovery + crease/valley shading strictly inside hand ROI
        # Use MFSR raw blue channel (least clipped!) for highlight detail & real finger creases,
        # while blending with FlashVSR+ clean anti-aliased skin chroma/edges so there's no VHS blockiness or olive tint!
        hd_roi = f_hd[ry0:ry1, rx0:rx1].astype(np.float32)
        B_sr, G_sr, R_sr = sr_roi[..., 0], sr_roi[..., 1], sr_roi[..., 2]
        B_h, G_h, R_h = hd_roi[..., 0], hd_roi[..., 1], hd_roi[..., 2]
        Y_h = 0.299 * R_h + 0.587 * G_h + 0.114 * B_h
        Y_sr = 0.299 * R_sr + 0.587 * G_sr + 0.114 * B_sr

        # Clipping weight where R or G clips near 255 in the raw source
        w_clip = cv2.GaussianBlur(smoothstep(205.0, 246.0, np.maximum(R_sr, G_sr)), (0, 0), 1.8)
        # Reconstruct unclipped luma from raw MFSR blue channel
        Yb = a_fit * B_sr + c_fit
        Yh = (1.0 - w_clip) * Y_h + w_clip * np.maximum(Yb, Y_h * 0.88)

        # Soft highlight roll-off into [knee, out_max] so blown-out areas regain tonal headroom
        knee, out_max, top = 152.0, 226.0, max(265.0, float(np.percentile(Yh, 99.5)))
        span = out_max - knee
        k_exp = span * 0.85
        over = np.clip(Yh - knee, 0.0, None)
        Yt = np.where(Yh > knee, knee + span * (1.0 - np.exp(-over / k_exp)) / (1.0 - np.exp(-(top - knee) / k_exp)), Yh)

        # Band-pass blue detail injection in clipped zones + dark valley shading (real finger gaps only)
        dB_fine = cv2.GaussianBlur(B_sr, (0, 0), 1.2) - cv2.GaussianBlur(B_sr, (0, 0), 5.5)
        dB_mid  = cv2.GaussianBlur(B_sr, (0, 0), 2.5) - cv2.GaussianBlur(B_sr, (0, 0), 11.0)
        valley = np.minimum(0.0, dB_mid) * 1.10
        dY_usm = Yt - cv2.GaussianBlur(Yt, (0, 0), 2.6)
        Yn = Yt + w_clip * (1.45 * dB_fine + 0.35 * dB_mid) + valley + 0.35 * dY_usm

        # Apply luminance adjustment in YCrCb space using clean unclipped skin hue (prevents olive-grey tint!)
        ycrcb = cv2.cvtColor(np.clip(hd_roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)
        # Estimate median healthy unclipped skin (Cr, Cb) inside hand mask for this frame
        hm_roi = hm[ry0:ry1, rx0:rx1]
        ok_skin = hm_roi & (R_sr < 230) & (G_sr < 230) & (Y_sr > 110)
        if ok_skin.sum() > 50:
            skin_cr = float(np.median(ycrcb[..., 1][ok_skin]))
            skin_cb = float(np.median(ycrcb[..., 2][ok_skin]))
            ycrcb[..., 1] = ycrcb[..., 1] * (1.0 - 0.65 * w_clip) + skin_cr * (0.65 * w_clip)
            ycrcb[..., 2] = ycrcb[..., 2] * (1.0 - 0.65 * w_clip) + skin_cb * (0.65 * w_clip)
        ycrcb[..., 0] = np.clip(Yn, 0, 255)
        rec_roi = cv2.cvtColor(np.clip(ycrcb, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR).astype(np.float32)

        full_m3_hand = f_hd.astype(np.float32).copy()
        full_m3_hand[ry0:ry1, rx0:rx1] = rec_roi
        ff_m3 = full_m3_hand / 255.0

        m3_im = np.clip((ff_m3 * a_hand + bgB * (1.0 - a_hand)) * 255.0, 0, 255).astype(np.uint8)
        m3_frames.append(m3_im)
        m3_hand_crops.append(m3_im[y0:y0 + ch, x0:x0 + cw].copy())

    # Save videos for shootout & fal inputs
    def write_mp4(frames_list, path, crf=16, scale_to=None):
        h, w = frames_list[0].shape[:2]
        ow, oh = (w, h) if scale_to is None else scale_to
        p = subprocess.Popen([
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}", "-r", "25", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", path
        ], stdin=subprocess.PIPE)
        for im in frames_list:
            if scale_to is not None:
                im = cv2.resize(im, (ow, oh), interpolation=cv2.INTER_LANCZOS4)
            p.stdin.write(im.tobytes())
        p.stdin.close(); p.wait()
        print("wrote", path, f"({ow}x{oh}, {len(frames_list)}f)", flush=True)

    write_mp4(base_frames, OUT + "0_baseline.mp4", crf=16)
    write_mp4(m3_frames, OUT + "3_local_mfsr.mp4", crf=16)
    write_mp4(m3_hand_crops, OUT + "input_seedvr_handcrop.mp4", crf=12)
    write_mp4(m3_frames, OUT + "input_kling_720p.mp4", crf=14, scale_to=(1280, 720))

    # Save f=444 (idx=19) input frame for Nano Banana reference generation (both full 1280x720 and tight crop)
    idx444 = 444 - F0
    cv2.imwrite(OUT + "f444_m3_full.png", cv2.resize(m3_frames[idx444], (1280, 720), interpolation=cv2.INTER_LANCZOS4))
    cv2.imwrite(OUT + "f444_base_full.png", cv2.resize(base_frames[idx444], (1280, 720), interpolation=cv2.INTER_LANCZOS4))
    cv2.imwrite(OUT + "f444_m3_crop.png", m3_hand_crops[idx444])

    # Visual comparison sheet: 4 frames (444, 470, 505, 538) zoomed on hand: Raw VHS | Baseline (FlashVSR) | Method #3 (Local MFSR + Blue-Channel)
    rows = []
    for fi in (444, 470, 505, 538):
        k = fi - F0
        x0, y0, cw, ch = crop_boxes[k]
        raw_c = np.clip(raw_up[k + PAD], 0, 255).astype(np.uint8)[y0:y0 + ch, x0:x0 + cw]
        bas_c = base_frames[k][y0:y0 + ch, x0:x0 + cw]
        m3_c  = m3_frames[k][y0:y0 + ch, x0:x0 + cw]
        tiles = []
        for lbl, im in [(f"f={fi} Raw VHS", raw_c), (f"f={fi} Baseline (FlashVSR)", bas_c), (f"f={fi} #3 Local MFSR+Blue", m3_c)]:
            t = cv2.resize(im, (480, 360), interpolation=cv2.INTER_CUBIC)
            cv2.putText(t, lbl, (10, 26), 0, 0.65, (0, 0, 0), 4)
            cv2.putText(t, lbl, (10, 26), 0, 0.65, (0, 255, 255), 2)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    cv2.imwrite(OUT + "m3_vs_baseline_chk.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", OUT + "m3_vs_baseline_chk.jpg", flush=True)

if __name__ == "__main__":
    main()
