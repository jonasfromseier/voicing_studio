"""Highlight recovery for blown-out fingers.

Skin clips the red channel first (~60% of bright finger px at 250+), green
partially, blue almost never. In clipped regions we rebuild luma from the blue
channel (linearly fitted to luma on unclipped skin of the same clip), then roll
off highlights so the reconstructed range fits back into 8 bits. Chroma/hue is
kept by scaling RGB with the luma ratio. No generative model involved.
"""
import sys, cv2, numpy as np

def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def fit_blue_to_luma(frames):
    xs, ys = [], []
    for f in frames:
        f = f.astype(np.float32)
        B, G, R = f[..., 0], f[..., 1], f[..., 2]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        m = (R < 240) & (G < 240) & (Y > 140) & (R > B + 10)  # unclipped bright skin
        xs.append(B[m]); ys.append(Y[m])
    x = np.concatenate(xs); y = np.concatenate(ys)
    a, c = np.polyfit(x, y, 1)
    return float(a), float(c)

def recover(frame, a, c, knee=175.0, out_max=238.0, strength=1.0, crease=0.6):
    f = frame.astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    # how clipped is this pixel (driven by red/green saturation)
    w = smoothstep(228, 252, np.maximum(R, G)) * strength
    w = cv2.GaussianBlur(w, (0, 0), 0.8)
    Yb = a * B + c                      # blue-predicted luma (can exceed 255)
    Yh = (1 - w) * Y + w * np.maximum(Yb, Y * 0.92)
    # highlight roll-off: identity below knee, soft-compress above into [knee,out_max]
    top = max(float(np.percentile(Yh, 99.9)), 256.0)
    over = np.clip(Yh - knee, 0, None)
    span = out_max - knee
    Yt = np.where(Yh > knee, knee + span * (1 - np.exp(-over / (span * 0.9))) /
                  (1 - np.exp(-(top - knee) / (span * 0.9))), Yh)
    # crease micro-contrast only in bright skin (unsharp on luma)
    bm = smoothstep(150, 210, Yt)
    blur = cv2.GaussianBlur(Yt, (0, 0), 2.0)
    Yt = Yt + crease * bm * (Yt - blur)
    ratio = (np.clip(Yt, 0, 255) + 1) / (Y + 1)
    out = f * ratio[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)

def tone(Y, knee, out_max, top=255.0):
    span = out_max - knee
    k = span * 0.9
    over = np.clip(Y - knee, 0, None)
    return np.where(Y > knee, knee + span * (1 - np.exp(-over / k)) / (1 - np.exp(-(top - knee) / k)), Y)

def recover2(frame, a=None, c=None, knee=165.0, out_max=226.0, gain=1.6, sigma=2.5, crease=0.5):
    f = frame.astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    w = cv2.GaussianBlur(smoothstep(215, 250, np.maximum(R, G)), (0, 0), 1.0)
    Yt = tone(Y, knee, out_max)
    base = cv2.GaussianBlur(Yt, (0, 0), sigma)
    dY = Yt - base
    dB = B - cv2.GaussianBlur(B, (0, 0), sigma)
    d = (1 - w) * dY + w * gain * dB
    bm = smoothstep(140, 200, base)
    Yn = base + d * (1 + crease * bm)
    ratio = (np.clip(Yn, 0, 255) + 1) / (Y + 1)
    return np.clip(f * ratio[..., None], 0, 255).astype(np.uint8)

def recover3(frame, Bden, knee=150.0, out_max=215.0, gain=1.4, s_lo=1.2, s_hi=4.0, crease=0.4):
    """Bden: temporally denoised blue channel (float32) for this frame."""
    f = frame.astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    w = cv2.GaussianBlur(smoothstep(215, 250, np.maximum(R, G)), (0, 0), 1.5)
    Yt = tone(Y, knee, out_max)
    base = cv2.GaussianBlur(Yt, (0, 0), s_hi)
    dY = Yt - base
    dB = cv2.GaussianBlur(Bden, (0, 0), s_lo) - cv2.GaussianBlur(Bden, (0, 0), s_hi)  # band-pass: crease scale only
    d = (1 - w) * dY + w * (gain * dB + 0.3 * dY)
    bm = smoothstep(140, 200, base)
    Yn = base + d * (1 + crease * bm)
    out = f + (Yn - Y)[..., None]      # neutral luma shift, no per-pixel chroma scaling
    return np.clip(out, 0, 255).astype(np.uint8)

def temporal_blue(frames, i, r=1):
    """Average blue over i-r..i+r, weighted down where motion is large."""
    c = frames[i][..., 0].astype(np.float32); acc = c.copy(); wsum = np.ones_like(c)
    for j in range(max(0, i - r), min(len(frames), i + r + 1)):
        if j == i: continue
        o = frames[j][..., 0].astype(np.float32)
        wt = np.exp(-((o - c) / 12.0) ** 2)
        acc += wt * o; wsum += wt
    return acc / wsum

def process_video(src, dst, sample_n=40, **kw):
    cap = cv2.VideoCapture(src)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    a, c = fit_blue_to_luma(frames[:: max(1, len(frames) // sample_n)])
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(dst + ".tmp.avi", cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
    for f in frames:
        vw.write(recover(f, a, c, **kw))
    vw.release()
    import subprocess
    subprocess.check_call(["ffmpeg", "-y", "-v", "error", "-i", dst + ".tmp.avi", "-c:v", "libx264",
                           "-crf", "10", "-preset", "slow", "-pix_fmt", "yuv420p", dst])
    import os; os.remove(dst + ".tmp.avi")
    return a, c

if __name__ == "__main__":
    print(process_video(sys.argv[1], sys.argv[2]))
