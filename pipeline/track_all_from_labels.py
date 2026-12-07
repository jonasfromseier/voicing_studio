#!/usr/bin/env python3
"""
Applies the exact lab_m1_30s_track.py SVD-guarded Brownian-bridge planar tracker
across all close-up windows of Tom Anderson, Margaret Set 1, and Margaret Set 2
using the user-verified keyframes in voicing-studio/lab/data/fret_labels_all.json
(plus lab_m1_30s/board_tracks.json for Margaret Set 1 57..87s).
Updates voicing-studio/data/recordings.js and renders an 18-panel audit proof.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/antigravity/pipeline")
import lab_m1_30s_track as T

SITE = Path("/home/antigravity/voicing-studio")
MEDIA = SITE / "media"
LAB = Path("/home/antigravity/lab_m1_30s")
LABELS_FILE = SITE / "lab/data/fret_labels_all.json"
SCRATCH = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch")


def track_window_brownian(vid_path: Path, t_start: float, t_end: float, key_labels: list[tuple[float, dict]]):
    """
    Runs lab_m1_30s_track's exact Brownian-bridge bidirectional planar tracker on [t_start..t_end]
    at full native video FPS, returning (vid_fps, f_start, W, H, P_list, conf_list).
    """
    cap = cv2.VideoCapture(str(vid_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    f0 = max(0, int(round(t_start * fps)))
    f1 = min(n_tot - 1, int(round(t_end * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    frames = []
    grays = []
    for _ in range(f0, f1 + 1):
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
        grays.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    N = len(frames)

    # Convert key_labels (abs_t, lab) -> local frame index + 4 canonical corners (u=0/0.5, v=0/1)
    keys = []
    for t_k, lab in sorted(key_labels, key=lambda x: x[0]):
        lk = max(0, min(N - 1, int(round(t_k * fps)) - f0))
        Hk = T.H_from_label(lab)
        Pk = T.proj(Hk, [T.pl(0.0, 0.0), T.pl(0.0, 1.0), T.pl(0.5, 0.0), T.pl(0.5, 1.0)])
        keys.append((lk, t_k, Pk))
    key_set = {k for k, _, _ in keys}

    P_all = [None] * N
    dis_mean = np.zeros(N, dtype=np.float64)

    # Interior intervals with Brownian-bridge endpoint closure
    for seg_i in range(len(keys) - 1):
        ka, _, Pa = keys[seg_i]
        kb, _, Pb = keys[seg_i + 1]
        L = kb - ka
        if L <= 0:
            P_all[ka] = Pa.copy()
            continue
        Pf = [None] * (L + 1)
        Pf[0] = Pa.copy()
        for s in range(L):
            Pf[s + 1], _ = T.step_affine_reg(grays[ka + s], grays[ka + s + 1], frames[ka + s], Pf[s])

        Pb_arr = [None] * (L + 1)
        Pb_arr[L] = Pb.copy()
        for s in range(L, 0, -1):
            Pb_arr[s - 1], _ = T.step_affine_reg(grays[ka + s], grays[ka + s - 1], frames[ka + s], Pb_arr[s])

        Df = Pf[L] - Pb
        Db = Pb_arr[0] - Pa
        for s in range(L + 1):
            if s == 0:
                P_all[ka] = Pa.copy()
                dis_mean[ka] = 0.0
            elif s == L:
                P_all[kb] = Pb.copy()
                dis_mean[kb] = 0.0
            else:
                w = s / float(L)
                Pf_c = Pf[s] - w * Df
                Pb_c = Pb_arr[s] - (1.0 - w) * Db
                P_all[ka + s] = (1.0 - w) * Pf_c + w * Pb_c
                dis_mean[ka + s] = T.fret_dis_mean(Pf_c, Pb_c)

    # Leading tail
    k0, _, P0 = keys[0]
    P = P0.copy()
    for i in range(k0, 0, -1):
        P, _ = T.step_affine_reg(grays[i], grays[i - 1], frames[i], P)
        P_all[i - 1] = P.copy()
        dis_mean[i - 1] = 0.03 + 0.002 * (k0 - (i - 1))

    # Trailing tail
    k_last, _, P_last = keys[-1]
    P = P_last.copy()
    for i in range(k_last, N - 1):
        P, _ = T.step_affine_reg(grays[i], grays[i + 1], frames[i], P)
        P_all[i + 1] = P.copy()
        dis_mean[i + 1] = 0.03 + 0.003 * ((i + 1) - k_last)

    # Gentle 3-frame polish on non-keyframes
    P_sm = [p.copy() for p in P_all]
    for i in range(1, N - 1):
        if i not in key_set:
            P_sm[i] = 0.2 * P_all[i - 1] + 0.6 * P_all[i] + 0.2 * P_all[i + 1]

    confs = []
    for i in range(N):
        P4 = P_sm[i]
        l12 = float(np.linalg.norm(0.5 * (P4[0] + P4[1]) - 0.5 * (P4[2] + P4[3])))
        c = float(np.clip(1.0 - dis_mean[i] / 0.45, 0.45, 1.0) * np.clip((l12 - 70.0) / 35.0, 0.0, 1.0))
        confs.append(c)

    med_dis = float(np.median(dis_mean))
    print(f"  [brownian] {vid_path.name} [{t_start:.1f}..{t_end:.1f}s] {N}f @ {fps:.0f}fps | keys={[round(k[1],1) for k in keys]} | med_dis={med_dis:.3f} frets", flush=True)
    return fps, f0, W, H, P_sm, confs


def assemble_board_tracks(name: str, vid_path: Path, tracked_windows: list, sample_fps: float = 5.0, lab_override=None):
    cap = cv2.VideoCapture(str(vid_path))
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n_vid / vid_fps
    n_samples = int(round(dur * sample_fps)) + 1

    lab_bt = json.loads((LAB / "board_tracks.json").read_text()) if lab_override else None

    p_list = []
    raw_crops = []
    u_f5 = 1.0 - (2.0 ** (-5.0 / 12.0))
    active_ks = []

    for k in range(n_samples):
        t = k / sample_fps
        q = None
        conf = 0.0

        # Check lab override first (Margaret 1 57..87s)
        if lab_bt is not None and lab_override[0] <= t <= lab_override[1]:
            li = max(0, min(len(lab_bt["tracks"]) - 1, int(round((t - lab_override[0]) * float(lab_bt["fps"])))))
            tr = lab_bt["tracks"][li]
            sx_l, sy_l = W / float(lab_bt["w"]), H / float(lab_bt["h"])
            q = np.array([[pt[0] * sx_l, pt[1] * sy_l] for pt in tr["corners"]], dtype=np.float32)
            conf = float(tr.get("conf", 0.95))
        else:
            for w_fps, f0, _, _, P_sm, confs in tracked_windows:
                fi = int(round(t * w_fps)) - f0
                if 0 <= fi < len(P_sm):
                    q = P_sm[fi]
                    conf = confs[fi]
                    break

        if q is not None and conf >= 0.35:
            active_ks.append(k)
            p_list.append([round(float(x), 1) for pt in q for x in pt] + [round(conf, 2)])
            nut_mid = 0.5 * (q[0] + q[1])
            f12_mid = 0.5 * (q[2] + q[3])
            l12 = float(np.linalg.norm(f12_mid - nut_mid))
            hc = nut_mid + (u_f5 / 0.5) * (f12_mid - nut_mid)
            cw = float(np.clip(1.25 * l12, 0.42 * W, 0.94 * W))
            ch = cw * (9.0 / 16.0)
            if ch > H:
                ch = float(H)
                cw = ch * (16.0 / 9.0)
            x0 = float(np.clip(hc[0] - 0.5 * cw, 0.0, W - cw))
            y0 = float(np.clip(hc[1] - 0.46 * ch, 0.0, H - ch))
            raw_crops.append([x0 / W, y0 / H, (x0 + cw) / W, (y0 + ch) / H])
        else:
            p_list.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            raw_crops.append([0.0, 0.0, 1.0, 1.0])

    # Smooth Follow Hand crop (Gaussian sigma=3 @ 5fps)
    arr_c = np.array(raw_crops, dtype=np.float64)
    rad = 8
    gk = np.exp(-0.5 * (np.arange(-rad, rad + 1) / 3.0) ** 2)
    gk /= gk.sum()
    pad_c = np.pad(arr_c, ((rad, rad), (0, 0)), mode="edge")
    sm_c = np.column_stack([np.convolve(pad_c[:, j], gk, mode="valid") for j in range(4)])

    # Render 6 zoomed audit tiles across active_ks
    audit_tiles = []
    if len(active_ks) >= 6:
        picks = [active_ks[int(round(j * (len(active_ks) - 1) / 5))] for j in range(6)]
        for k_aud in picks:
            t = k_aud / sample_fps
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(n_vid - 1, int(round(t * vid_fps))))
            ok, fr = cap.read()
            if not ok:
                continue
            row = p_list[k_aud]
            q = np.array([[row[0], row[1]], [row[2], row[3]], [row[4], row[5]], [row[6], row[7]]], dtype=np.float32)
            src_pts = np.array([[0.0, -0.5 * T.W_NUT], [0.0, 0.5 * T.W_NUT], [0.5, -0.5 * T.W_12], [0.5, 0.5 * T.W_12]], dtype=np.float32)
            Hmat = cv2.getPerspectiveTransform(src_pts, q)
            for f_i in range(0, 15):
                u = 1.0 - (2.0 ** (-f_i / 12.0))
                hw = 0.5 * (T.W_NUT + (T.W_12 - T.W_NUT) * (u / 0.5))
                out = cv2.perspectiveTransform(np.array([[[u, -hw]], [[u, hw]]], dtype=np.float32), Hmat).reshape(2, 2)
                col = (40, 70, 255) if f_i == 0 else ((60, 230, 255) if f_i in (3, 5, 7, 9, 12, 14) else (225, 225, 225))
                cv2.line(fr, tuple(np.round(out[0]).astype(int)), tuple(np.round(out[1]).astype(int)), col, 2 if f_i in (0, 14) else 1)
            # Crop tightly using Follow Hand box so we inspect the exact player view!
            c0, c1, c2, c3 = sm_c[k_aud]
            sx0, sy0, sx1, sy1 = int(c0 * W), int(c1 * H), int(c2 * W), int(c3 * H)
            tile = cv2.resize(fr[sy0:sy1, sx0:sx1], (360, 202), interpolation=cv2.INTER_CUBIC)
            cv2.putText(tile, f"{name} t={t:.1f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
            audit_tiles.append(tile)
    cap.release()

    bt_out = {
        "fps": sample_fps,
        "w": W,
        "h": H,
        "wNut": T.W_NUT,
        "w12": T.W_12,
        "p": p_list,
        "crop": [[round(float(v), 3) for v in row] for row in sm_c],
    }
    return bt_out, audit_tiles


def main():
    labels = json.loads(LABELS_FILE.read_text())

    def get_keys(prefix: str, t_lo: float, t_hi: float):
        out = []
        for k, v in labels.items():
            if k.startswith(prefix + "_") and isinstance(v, dict) and v.get("ok"):
                t = float(k.split("_", 1)[1])
                if t_lo <= t <= t_hi:
                    out.append((t, v))
        return out

    # 1. Tom Anderson: Window 1 (track 9.5..28.5s using 10, 20, 28s, then mask t > 26.2s before 4:3 pillarbox!) + Window 2 (46.0..55.5s)
    tom_w1 = track_window_brownian(MEDIA / "tom_video.mp4", 9.5, 28.5, get_keys("tom", 9.0, 29.0))
    # Zero conf after 26.2s so nut never draws into right black pillarbox
    w1_fps, w1_f0, _, _, _, w1_confs = tom_w1
    for fi in range(len(w1_confs)):
        if (w1_f0 + fi) / w1_fps > 26.2:
            w1_confs[fi] = 0.0
    tom_w2 = track_window_brownian(MEDIA / "tom_video.mp4", 46.0, 55.5, get_keys("tom", 45.0, 56.0))
    tom_bt, tom_aud = assemble_board_tracks("tom", MEDIA / "tom_video.mp4", [tom_w1, tom_w2], sample_fps=10.0)

    # 2. Margaret Set 1: Window 1 (57..87s exact 8-keyframe lab) + Window 2 (129.5..163.0s)
    m1_w2 = track_window_brownian(MEDIA / "margaret1_video.mp4", 129.5, 163.0, get_keys("m1", 129.0, 164.0))
    m1_bt, m1_aud = assemble_board_tracks("margaret1", MEDIA / "margaret1_video.mp4", [m1_w2], sample_fps=10.0, lab_override=(57.0, 87.0))

    # 3. Margaret Set 2: Window 1 (58.0..70.0s, stopping before skipped 72.5)
    m2_w1 = track_window_brownian(MEDIA / "margaret2_video.mp4", 51.5, 70.0, get_keys("m2", 51.0, 71.0))
    m2_bt, m2_aud = assemble_board_tracks("margaret2", MEDIA / "margaret2_video.mp4", [m2_w1], sample_fps=10.0)

    # Save 18-panel Follow-Hand audit sheet
    grid = np.vstack([np.hstack(tom_aud), np.hstack(m1_aud), np.hstack(m2_aud)])
    aud_out = SCRATCH / "all_clips_frets_audit_user.jpg"
    cv2.imwrite(str(aud_out), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"[audit] Saved {aud_out}", flush=True)

    # Update boardTracks directly inside voicing-studio/data/recordings.js
    rec_js_path = SITE / "data/recordings.js"
    recs = json.loads(rec_js_path.read_text().split("=", 1)[1].strip().rstrip(";"))
    recs[0]["boardTracks"] = tom_bt
    recs[1]["boardTracks"] = m1_bt
    recs[2]["boardTracks"] = m2_bt
    rec_js_path.write_text("window.__PRACTICE_RECORDINGS__ = " + json.dumps(recs, separators=(",", ":")) + ";\n")

    # Cache-bust data/recordings.js in index.html so mobile browsers immediately load new tracks
    import re, time
    idx_path = SITE / "index.html"
    idx_txt = idx_path.read_text()
    ver = int(time.time())
    idx_txt = re.sub(r'data/recordings\.js(\?v=[0-9]+)?', f'data/recordings.js?v={ver}', idx_txt)
    idx_path.write_text(idx_txt)
    print(f"[site] Updated {rec_js_path} ({rec_js_path.stat().st_size/1024:.1f} KB) + cache-busted index.html (v={ver})", flush=True)


if __name__ == "__main__":
    main()
