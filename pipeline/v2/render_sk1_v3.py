"""Render calibrated sk1 v3 proof artifacts (sk1_v3_audit.jpg and sk1_v3_clean_board.mp4) using sk1_v3.json + board/hand SAM2 masks."""
import os

import json, subprocess, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecc_track import pl, uOf, H_from_row

ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"
VID = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "media/margaret1_hd_w1.mp4")
HAND = "/tmp/sam/sk1_sam.mp4"
BOARD = "/tmp/sam/sk1_board_sam.mp4"
V3_JSON = "/tmp/sam/sk1_v3.json"

wN, w12 = 0.067, 0.083

def board_uv(H, W=960, Hh=540):
    Hi = np.linalg.inv(H)
    xs, ys = np.meshgrid(np.arange(W) + 0.5, np.arange(Hh) + 0.5)
    p = np.stack([xs, ys, np.ones_like(xs)], -1) @ Hi.T
    u = p[..., 0] / p[..., 2]
    Y = p[..., 1] / p[..., 2]
    v = Y / (wN + (w12 - wN) * (u / 0.5)) + 0.5
    return u, v

def synth_board_v3(u, v):
    """Calibrated full-length 0..20.4 fretboard matching Willie's guitar (inlays at 3,5,7,9,12(dbl),15,17; no dot at 19)."""
    H, W = u.shape
    img = np.zeros((H, W, 3), np.float32)
    u_end = float(uOf(20.4))
    on = (u > -0.015) & (u < u_end) & (v > -0.075) & (v < 1.075)
    wood = np.array([0.10, 0.13, 0.17], np.float32)  # BGR dark rosewood
    grain = 0.014 * np.sin(v * 140 + np.sin(u * 60) * 2)
    img[on] = wood + grain[on, None]
    # Calibrated bindings
    bind = on & ((v < 0.0) | (v > 1.0))
    img[bind] = [0.78, 0.86, 0.90]
    # Frets 1..20 (perspective width)
    fpos = -12.0 * np.log2(np.clip(1.0 - u, 1e-6, None))
    nearest = np.round(fpos)
    du = np.abs(u - uOf(nearest))
    fw = 0.0015 + 0.0008 * (1.0 - np.clip(u, 0.0, 1.0))
    fret = on & (du < fw) & (nearest >= 1) & (nearest <= 20) & (v >= 0.0) & (v <= 1.0)
    img[fret] = [0.82, 0.82, 0.80]
    # Nut
    nut = on & (u > -0.015) & (u < 0.0028) & (v >= -0.075) & (v <= 1.075)
    img[nut] = [0.86, 0.93, 0.96]
    # Exact inlays on Willie's guitar: 3, 5, 7, 9, 12 (double at 0.22, 0.78), 15, 17
    for n in (3, 5, 7, 9, 12, 15, 17):
        uc = 0.5 * (uOf(n - 1) + uOf(n))
        half = 0.11 * (uOf(n) - uOf(n - 1))
        vcs = (0.22, 0.78) if n == 12 else (0.50,)
        for vc in vcs:
            m = on & (np.abs(u - uc) < half) & (np.abs(v - vc) < 0.068)
            img[m] = [0.74, 0.82, 0.86]
    # 6 strings (bass at v=0)
    for s in range(6):
        ins = 0.092 + (0.076 - 0.092) * np.clip(u / 0.5, 0.0, 1.0)
        vs = ins + s / 5.0 * (1.0 - 2.0 * ins)
        th = (0.010 if s < 3 else 0.007) - s * 0.0006
        m = (u > -0.002) & (u < u_end) & (np.abs(v - vs) < th)
        img[m] = [0.62, 0.70, 0.78] if s < 3 else [0.80, 0.84, 0.88]
    return img, on

def draw_fret_numbers(im, H, nums=(0, 3, 5, 7, 9, 12, 15, 17)):
    for n in nums:
        u = -0.005 if n == 0 else 0.5 * (uOf(n - 1) + uOf(n))
        x, y = pl(u, -0.35, wN, w12)
        p = H @ np.array([x, y, 1.0])
        px, py = int(round(p[0] / p[2])), int(round(p[1] / p[2]))
        col = (114, 154, 255) if n == 0 else (138, 240, 254)
        cv2.putText(im, str(n), (px - 7 + 1, py + 4 + 1), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, str(n), (px - 7, py + 4), cv2.FONT_HERSHEY_DUPLEX, 0.5, col, 1, cv2.LINE_AA)

def draw_raw_grid(im, H, title=None):
    ov = im.copy()
    def P(u, v):
        x, y = pl(u, v, wN, w12)
        p = H @ np.array([x, y, 1.0])
        return (int(round(p[0] / p[2])), int(round(p[1] / p[2])))
    for f in range(0, 21):
        u = uOf(f); a, b = P(u, 0.0), P(u, 1.0)
        col = (0, 0, 255) if f in (0, 12) else ((0, 255, 255) if f in (3, 5, 7, 9, 15, 17) else (0, 255, 0))
        cv2.line(ov, a, b, col, 1, cv2.LINE_AA)
    for vv_line in (0.0, 1.0):
        pts = [P(uOf(f), vv_line) for f in range(0, 21)]
        for p1, p2 in zip(pts, pts[1:]):
            cv2.line(ov, p1, p2, (255, 0, 255), 1, cv2.LINE_AA)
    draw_fret_numbers(ov, H)
    if title:
        cv2.putText(ov, title, (10, 28), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(ov, title, (10, 28), 0, 0.7, (0, 255, 255), 2)
    return ov

def render_modes(f, hand, board, H):
    ff = f.astype(np.float32) / 255.0
    a = cv2.GaussianBlur(hand.astype(np.float32), (0, 0), 1.1)[..., None]
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] / 255.0
    dim = np.repeat(gray, 3, -1) * 0.26
    u, v = board_uv(H)
    syn, on = synth_board_v3(u, v)
    ona = cv2.GaussianBlur(on.astype(np.float32), (0, 0), 0.7)[..., None]
    # Suppress real 3D neck side-wall & outer cream binding outside synthetic board (smoothly feathered)
    board_d15 = cv2.dilate(board.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    supp = (board_d15 | ((u > -0.025) & (u < float(uOf(20.6))) & (v > -0.14) & (v < 1.18))) & (~on) & (~hand)
    supp_f = cv2.GaussianBlur(supp.astype(np.float32), (0, 0), 1.5)[..., None]
    dim_bg = dim * (1.0 - 0.75 * supp_f)
    bgB = syn * ona + dim_bg * (1.0 - ona)

    # Clean Board + Hand
    clean = np.clip((ff * a + bgB * (1.0 - a)) * 255.0, 0, 255).astype(np.uint8)
    draw_fret_numbers(clean, H)

    # Neon (translucent 0.30 over clean board + cyan outline)
    m8 = (hand > 0.5).astype(np.uint8)
    edge = cv2.morphologyEx(m8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
    glow = cv2.GaussianBlur(edge, (0, 0), 3.0) * 2.5
    neon_rgb = np.array([1.0, 0.95, 0.35], np.float32)
    c_img = bgB * (1.0 - 0.30 * a) + ff * (0.30 * a) + glow[..., None] * neon_rgb * 0.55
    c_img = c_img * (1.0 - edge[..., None]) + edge[..., None] * np.array([0.95, 1.0, 0.45], np.float32)
    neon = np.clip(c_img * 255.0, 0, 255).astype(np.uint8)
    draw_fret_numbers(neon, H)

    # False colour (histogram equalised luminance inside hand -> Turbo colormap)
    L = gray[..., 0]
    hm = hand > 0.5
    if hm.sum() > 50:
        vals = (L[hm] * 255.0).astype(np.uint8)
        hist = np.bincount(vals, minlength=256)
        cdf = np.cumsum(hist) - 0.5 * hist
        cdf = np.round(255.0 * cdf / max(1, vals.size)).astype(np.uint8)
        Leq = cdf[np.clip((L * 255.0).astype(np.uint8), 0, 255)]
        fc = cv2.applyColorMap(Leq, cv2.COLORMAP_TURBO).astype(np.float32) / 255.0
    else:
        fc = ff
    false_im = np.clip((fc * a + bgB * (1.0 - a)) * 255.0, 0, 255).astype(np.uint8)
    draw_fret_numbers(false_im, H)

    return clean, neon, false_im

def main():
    E3 = json.load(open(V3_JSON))
    vcap = cv2.VideoCapture(VID)
    hcap = cv2.VideoCapture(HAND)
    bcap = cv2.VideoCapture(BOARD)

    # 1. Audit image: 8 frames (4x2) + frame 444 4-mode row (1x4)
    audit_frames = [0, 140, 280, 444, 480, 560, 620, 690]
    top_tiles = []
    f444_modes = None
    for fi in audit_frames:
        vcap.set(1, fi); _, f = vcap.read()
        hcap.set(1, fi); okh, hm = hcap.read()
        bcap.set(1, fi); okb, bm = bcap.read()
        hand = (cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) > 127) if okh else np.zeros((540, 960), bool)
        board = (cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY) > 127) if okb else np.zeros((540, 960), bool)
        H = H_from_row(E3["p"][fi], wN, w12)
        g_im = draw_raw_grid(f, H, f"sk1 f={fi} v3 Grid 0..20 (acc={E3['acc'][fi]})")
        top_tiles.append(cv2.resize(g_im, (640, 360), interpolation=cv2.INTER_AREA))
        if fi == 444:
            clean, neon, false_im = render_modes(f, hand, board, H)
            panels = [
                ("f=444 Raw + 0..20 Grid", g_im),
                ("f=444 Clean Board + Hand", clean),
                ("f=444 Neon (see-through)", neon),
                ("f=444 False Colour", false_im),
            ]
            f444_modes = []
            for lbl, im in panels:
                tim = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
                if not lbl.startswith("f=444 Raw"):
                    cv2.putText(tim, lbl, (10, 26), 0, 0.65, (0, 0, 0), 4)
                    cv2.putText(tim, lbl, (10, 26), 0, 0.65, (0, 255, 255), 2)
                f444_modes.append(tim)

    sheet = np.vstack([
        np.hstack(top_tiles[0:4]),
        np.hstack(top_tiles[4:8]),
        np.hstack(f444_modes),
    ])
    audit_path = ART + "sk1_v3_audit.jpg"
    cv2.imwrite(audit_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", audit_path)

    # 2. Clean Board video: frames 380..694 side-by-side (1920x540 @ 25fps -> H.264 mp4)
    tmp_avi = "/tmp/sam/sk1_v3_clean_board.avi"
    vw = cv2.VideoWriter(tmp_avi, cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (1920, 540))
    vcap.set(1, 380); hcap.set(1, 380); bcap.set(1, 380)
    vid_chk_tiles = []
    chk_set = set(np.linspace(380, 693, 12, dtype=int).tolist())
    for fi in range(380, 694):
        ok, f = vcap.read(); okh, hm = hcap.read(); okb, bm = bcap.read()
        if not ok: break
        hand = (cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) > 127) if okh else np.zeros((540, 960), bool)
        board = (cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY) > 127) if okb else np.zeros((540, 960), bool)
        H = H_from_row(E3["p"][fi], wN, w12)
        left = draw_raw_grid(f, H, f"Raw + 0..20 Grid (f={fi})")
        clean, _, _ = render_modes(f, hand, board, H)
        cv2.putText(clean, f"Clean Board 0..20 + Hand (f={fi})", (10, 28), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(clean, f"Clean Board 0..20 + Hand (f={fi})", (10, 28), 0, 0.7, (0, 255, 255), 2)
        pair = np.hstack([left, clean])
        vw.write(pair)
        if fi in chk_set:
            # Save the right half + left half scaled for 12-tile check
            vid_chk_tiles.append(cv2.resize(clean, (480, 270), interpolation=cv2.INTER_AREA))
    vw.release()

    out_mp4 = ART + "sk1_v3_clean_board.mp4"
    subprocess.run(["ffmpeg", "-y", "-i", tmp_avi, "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", out_mp4], check=True)
    print("wrote", out_mp4)

    rows = [np.hstack(vid_chk_tiles[i:i + 4]) for i in range(0, min(12, len(vid_chk_tiles)), 4)]
    cv2.imwrite("/tmp/sam/sk1_v3_vid_chk.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote /tmp/sam/sk1_v3_vid_chk.jpg")

if __name__ == "__main__":
    main()
