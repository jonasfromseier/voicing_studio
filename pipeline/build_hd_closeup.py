import json, re, sys, time, subprocess
from pathlib import Path
import cv2, torch, numpy as np

sys.path.insert(0, '/home/antigravity/pipeline')
import importlib.util
spec = importlib.util.spec_from_file_location("m05", "/home/antigravity/pipeline/05_build_ai_pip_video.py")
m05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m05)

ROOT = Path('/home/antigravity/voicing-studio')
MEDIA = ROOT / 'media'
SCRATCH = Path('/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch')

# Load Real-ESRGAN 4x compact model
torch.set_num_threads(2)
net = m05.SRVGGNetCompact().eval()
sd = torch.load(str(m05.MODEL_PATH), map_location="cpu", weights_only=True)
net.load_state_dict(sd.get("params", sd), strict=True)

def build_hd_clip(rec_id, t0, t1, out_rel, out_fps=12.5, in_w=240, in_h=135):
    raw = (ROOT / 'data/recordings.js').read_text()
    m = re.search(r'(window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$', raw, re.S)
    recs = json.loads(m.group(2))
    rec = next(r for r in recs if r['id'] == rec_id)
    bt = rec['boardTracks']
    p_arr = bt['p']
    bt_fps = float(bt['fps'])

    cap = cv2.VideoCapture(str(ROOT / rec['video']))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rx, ry = W / float(bt['w']), H / float(bt['h'])

    def sample_p(t):
        fpos = np.clip(t * bt_fps, 0, len(p_arr) - 1)
        i0 = int(fpos); i1 = min(len(p_arr) - 1, i0 + 1); a = fpos - i0
        r0, r1 = p_arr[i0], p_arr[i1]
        if not isinstance(r0, list) and not isinstance(r1, list): return None
        a0 = r0 if isinstance(r0, list) else r1
        a1 = r1 if isinstance(r1, list) else r0
        return [a0[j]*(1-a) + a1[j]*a for j in range(9)]

    n_frames = int(round((t1 - t0) * out_fps)) + 1
    out_w, out_h = in_w * 4, in_h * 4  # 960 x 540 exact 4x!

    # Precompute smoothLen & smoothAng over +-2.0s
    offsets = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    weights = [0.04, 0.08, 0.13, 0.17, 0.16, 0.17, 0.13, 0.08, 0.04]
    dt_bt = 1.0 / bt_fps

    # Pipe raw BGR frames to ffmpeg for crisp H.264 MP4
    out_mp4 = ROOT / out_rel
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", str(out_fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-g", "13", "-keyint_min", "13", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4)
    ], stdin=subprocess.PIPE)

    hd_p = []
    t_wall = time.time()
    batch_imgs = []
    batch_size = 4

    def flush_batch(imgs):
        if not imgs: return
        arr = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 for im in imgs], axis=0)
        ten = torch.from_numpy(arr.transpose(0, 3, 1, 2))
        with torch.no_grad():
            out = net(ten).clamp(0, 1).numpy().transpose(0, 2, 3, 1)
        for o in out:
            bgr = cv2.cvtColor((o * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
            ff.stdin.write(bgr.tobytes())

    for k in range(n_frames):
        t = t0 + k / out_fps
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
        if not ok:
            fr = np.zeros((H, W, 3), dtype=np.uint8)

        # 3-frame micro-filtered pose
        pts_tri = [(sample_p(t - dt_bt), 0.2), (sample_p(t), 0.6), (sample_p(t + dt_bt), 0.2)]
        tw = sum(w for p, w in pts_tri if p is not None)
        if tw > 0:
            cur = [sum(p[j]*w for p, w in pts_tri if p is not None) / tw for j in range(9)]
        else:
            cur = [W*0.7, H*0.4, W*0.7, H*0.45, W*0.3, H*0.5, W*0.3, H*0.55, 0.0]

        # Wide +-2.0s smoothLen & smoothAng
        wsum, lsum, asin, acos = 0.0, 0.0, 0.0, 0.0
        for off, wt in zip(offsets, weights):
            sp = sample_p(t + off)
            if sp is not None and sp[8] >= 0.2:
                nmx, nmy = 0.5*(sp[0]+sp[2])*rx, 0.5*(sp[1]+sp[3])*ry
                fmx, fmy = 0.5*(sp[4]+sp[6])*rx, 0.5*(sp[5]+sp[7])*ry
                lsum += np.hypot(fmx-nmx, fmy-nmy) * wt
                ang = np.arctan2(fmy-nmy, fmx-nmx)
                asin += np.sin(ang) * wt; acos += np.cos(ang) * wt
                wsum += wt
        smooth_len = max(24.0, lsum / max(1e-6, wsum))
        smooth_ang = np.arctan2(asin, acos)

        n0 = np.array([cur[0]*rx, cur[1]*ry]); n1 = np.array([cur[2]*rx, cur[3]*ry])
        f0 = np.array([cur[4]*rx, cur[5]*ry]); f1 = np.array([cur[6]*rx, cur[7]*ry])
        nut_mid = 0.5*(n0 + n1); f12_mid = 0.5*(f0 + f1)
        dx, dy = f12_mid - nut_mid
        inst_ang = np.arctan2(dy, dx)
        dang = (smooth_ang - inst_ang + np.pi) % (2*np.pi) - np.pi
        dead = 0.008
        clean_ang = 0.0 if abs(dang) <= dead else (dang - np.sign(dang)*dead)
        rot = float(np.clip(clean_ang, -0.12, 0.12))

        anchor = nut_mid + 0.54 * np.array([dx, dy])
        sc = (in_w * 0.74) / smooth_len
        cosr, sinr = np.cos(rot), np.sin(rot)
        out_x, out_y = in_w * 0.5, in_h * 0.55

        # Similarity matrix M: src -> 240x135 stabilized crop
        M = np.array([
            [sc*cosr, -sc*sinr, out_x - (anchor[0]*cosr - anchor[1]*sinr)*sc],
            [sc*sinr,  sc*cosr, out_y - (anchor[0]*sinr + anchor[1]*cosr)*sc],
        ], dtype=np.float32)

        crop = cv2.warpAffine(fr, M, (in_w, in_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
        batch_imgs.append(crop)
        if len(batch_imgs) >= batch_size:
            flush_batch(batch_imgs)
            batch_imgs = []

        # Exact 4 corners in 960x540 HD output coordinates (M * 4.0)
        pts4 = np.array([n0, n1, f0, f1], dtype=np.float32)
        pts4_hd = (pts4 @ M[:, :2].T + M[:, 2]) * 4.0
        hd_p.append([round(float(v), 1) for pt in pts4_hd for v in pt] + [round(float(cur[8]), 2)])

        if (k + 1) % 40 == 0 or k == n_frames - 1:
            print(f"  [{rec_id}] {k+1}/{n_frames} frames ({time.time()-t_wall:.1f}s)", flush=True)

    flush_batch(batch_imgs)
    ff.stdin.close()
    ff.wait()
    cap.release()
    print(f"Wrote {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB) in {time.time()-t_wall:.1f}s")

    # Save hdClips metadata into recordings.js + bump cache-buster
    hd_entry = {
        "src": out_rel,
        "t0": t0,
        "t1": t1,
        "fps": out_fps,
        "w": out_w,
        "h": out_h,
        "p": hd_p,
    }
    rec['hdClips'] = [hd_entry]
    new_js = m.group(1) + json.dumps(recs, separators=(',', ':')) + m.group(3)
    (ROOT / 'data/recordings.js').write_text(new_js)
    idx = ROOT / 'index.html'
    ts = int(time.time())
    idx.write_text(re.sub(r'data/recordings\.js(\?v=\d+)?', f'data/recordings.js?v={ts}', idx.read_text()))
    print(f"Updated recordings.js ({len(new_js)/1024:.1f} KB) + bumped ?v={ts}")

build_hd_clip("margaret_robertson_set2", 51.5, 70.0, "media/margaret2_hd_w1.mp4", out_fps=12.5)
