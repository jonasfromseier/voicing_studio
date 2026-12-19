#!/usr/bin/env python3
"""Fix fretboard-grid tracking drift on the 3 drifting Margaret HD close-up clips:
  - r2  (media/margaret_reels_hd_w2.mp4, 476f): ~1-fret phase slip on f=0..345 + end zoom f=463..475
  - sk2 (media/margaret1_hd_w2.mp4, 839f):      ~0.4-fret shift + stage-spotlight glare inversion on f=0..304
  - jig (media/margaret_jigs_hd_w1.mp4, 351f):  upper-fret scale stretch + camera zoom f=205..350

Key principles:
  1. Pristine 12-TET master template T_master from pixel-locked clips of the exact same
     Peerie Willie archtop guitar: tj, r1a, sk2[500:820].
  2. Mask out SAM2 hand AND VHS date/time text overlays ("2:30 PM 25.NOV.1999", "2:44 PM 25.NOV.1999").
  3. Per-clip tailored anchoring:
     - r2:  Bidirectional from dead-on f=390, using p_old as extra candidate on f>=360 (handles fast end zoom-out).
     - jig: Calibrate exact static 3x3 correction C_jig from T_master across clean anchors (f=80,146,190),
            apply W0_cal[i] = W_old[i] @ C_jig as candidate init across the entire zoom (f=0..350), then polish.
     - sk2: Track f=305..838 against T_master (normal lighting); bridge the glare transition f=305->250
            with consecutive frame-to-frame ECC (invariant to glare contrast inversion!), build glare-regime
            template T_glare anchored directly to f=305's 12-TET frame, verify nut=0, and track f=304->15!
"""
import argparse
import json
import math
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"
REC_JS = os.path.join(REPO, "data", "recordings.js")

W_NUT, W_12 = 0.067, 0.083
def uOf(f):
    return 1.0 - 2.0 ** (-f / 12.0)

def pl(u, v, wN=W_NUT, w12=W_12):
    return [u, (v - 0.5) * (wN + (w12 - wN) * (u / 0.5))]

X0, X1 = -0.035, float(uOf(19.5))
Y0, Y1 = -0.085, 0.085
S = 1400.0
CW = int(round((X1 - X0) * S))
CH = int(round((Y1 - Y0) * S))
A = np.array([[S, 0.0, -X0 * S], [0.0, S, -Y0 * S], [0.0, 0.0, 1.0]], np.float64)
Ai = np.linalg.inv(A)


def load_recs():
    src = open(REC_JS).read()
    m = re.match(r"(\s*window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$", src, re.S)
    assert m, "Failed to parse recordings.js"
    return m.group(1), json.loads(m.group(2)), m.group(3)


def H_from_row(row, wN=W_NUT, w12=W_12):
    src = np.float32([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(0.5, 0, wN, w12), pl(0.5, 1, wN, w12)])
    dst = np.float32([[row[0], row[1]], [row[2], row[3]], [row[4], row[5]], [row[6], row[7]]])
    return cv2.getPerspectiveTransform(src, dst)


def row_from_W(Wc, wN=W_NUT, w12=W_12):
    H = Wc @ A
    pts = np.float32([pl(0, 0, wN, w12), pl(0, 1, wN, w12), pl(0.5, 0, wN, w12), pl(0.5, 1, wN, w12)])[None]
    out = cv2.perspectiveTransform(pts, H)[0]
    return out.reshape(-1)


def W_from_row(row, wN=W_NUT, w12=W_12):
    return H_from_row(row, wN, w12) @ Ai


def prep_hp(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_sm = cv2.GaussianBlur(g, (5, 5), 1.0)
    bg = cv2.GaussianBlur(g_sm, (0, 0), 16.0)
    hp = np.clip(g_sm - bg, -55.0, 55.0)
    return hp + 128.0


def detect_timestamp_mask(bgr):
    h, w = bgr.shape[:2]
    g = cv2.cvtColor(bgr[255:, :], cv2.COLOR_BGR2GRAY)
    hi = (g > 205).astype(np.uint8)
    if int(hi.sum()) < 400:
        return np.zeros((h, w), np.uint8)
    lo = (g < 38).astype(np.uint8)
    if int(lo.sum()) < 400:
        return np.zeros((h, w), np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    both = ((cv2.dilate(hi, k5) > 0) & (cv2.dilate(lo, k5) > 0)).astype(np.uint8)
    k_cl = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 11))
    ts_sub = cv2.morphologyEx(both, cv2.MORPH_CLOSE, k_cl)
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(ts_sub, connectivity=8)
    clean_sub = np.zeros_like(ts_sub)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 900:
            clean_sub[lbl == i] = 1
    clean = np.zeros((h, w), np.uint8)
    if clean_sub.sum() > 0:
        clean[255:, :] = cv2.dilate(clean_sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return clean


def load_clip_data(recs, tag, ri, ci):
    clip = recs[ri]["hdClips"][ci]
    mp4 = os.path.join(REPO, clip["src"].split("?")[0])
    h_mp4 = f"/tmp/sam/{tag}_sam.mp4"
    b_mp4 = f"/tmp/sam/{tag}_board_sam.mp4"
    cap = cv2.VideoCapture(mp4)
    hcap = cv2.VideoCapture(h_mp4)
    bcap = cv2.VideoCapture(b_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or clip["fps"]
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_hp, frames_bgr, vis_masks, hand_free, board_clean, ts_counts = [], [], [], [], [], []
    k19 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        okh, hf = hcap.read()
        okb, bf = bcap.read()
        h_bool = (hf[:, :, 1] > 127) if okh else np.zeros((H, W), bool)
        b_bool = (bf[:, :, 1] > 127) if okb else np.ones((H, W), bool)
        ts = detect_timestamp_mask(fr)
        ts_counts.append(int(ts.sum()))
        bd = cv2.dilate(b_bool.astype(np.uint8), k19)
        hd = cv2.dilate(h_bool.astype(np.uint8), k9)
        hf_m = ((hd == 0) & (ts == 0)).astype(np.uint8)
        vis = ((bd > 0) & (hd == 0) & (ts == 0)).astype(np.uint8)
        vc = (b_bool & (~h_bool) & (ts == 0)).astype(np.uint8)
        frames_hp.append(prep_hp(fr))
        frames_bgr.append(fr)
        vis_masks.append(vis)
        hand_free.append(hf_m)
        board_clean.append(vc)
    cap.release(); hcap.release(); bcap.release()
    return {
        "tag": tag, "ri": ri, "ci": ci, "fps": fps, "W": W, "H": H,
        "p_old": clip["p"], "frames_hp": frames_hp, "frames_bgr": frames_bgr,
        "vis_masks": vis_masks, "hand_free": hand_free, "board_clean": board_clean,
        "ts_counts": ts_counts,
    }


def build_master_template(recs):
    sources = [("tj", 1, 0, None), ("r1a", 2, 0, None), ("sk2", 0, 1, (500, 820))]
    stack_hp = []
    k19 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for tag, ri, ci, frange in sources:
        clip = recs[ri]["hdClips"][ci]
        mp4 = os.path.join(REPO, clip["src"].split("?")[0])
        cap = cv2.VideoCapture(mp4)
        hcap = cv2.VideoCapture(f"/tmp/sam/{tag}_sam.mp4")
        bcap = cv2.VideoCapture(f"/tmp/sam/{tag}_board_sam.mp4")
        n = min(len(clip["p"]), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        i0, i1 = (0, n) if frange is None else (frange[0], min(frange[1], n))
        for i in range(i0, i1, max(1, (i1 - i0) // 40)):
            row = clip["p"][i]
            if not isinstance(row, list) or (row[8] if len(row) > 8 else 1.0) < 0.35:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
            if not ok: continue
            hcap.set(cv2.CAP_PROP_POS_FRAMES, i); okh, hf = hcap.read()
            bcap.set(cv2.CAP_PROP_POS_FRAMES, i); okb, bf = bcap.read()
            h_bool = (hf[:, :, 1] > 127) if okh else np.zeros((H, W), bool)
            b_bool = (bf[:, :, 1] > 127) if okb else np.ones((H, W), bool)
            ts = detect_timestamp_mask(fr)
            vis = ((cv2.dilate(b_bool.astype(np.uint8), k19) > 0) & (cv2.dilate(h_bool.astype(np.uint8), k9) == 0) & (ts == 0)).astype(np.uint8)
            Wc = W_from_row(row)
            hp_r = cv2.warpPerspective(prep_hp(fr), Wc, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            vm = cv2.warpPerspective(vis, Wc, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            ones = cv2.warpPerspective(np.ones((H, W), np.uint8), Wc, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            hp_r[(vm == 0) | (ones == 0)] = np.nan
            stack_hp.append(hp_r)
        cap.release(); hcap.release(); bcap.release()
    with np.errstate(all="ignore"):
        T_hp = np.nanmedian(np.stack(stack_hp), axis=0)
    for y in range(CH):
        row = T_hp[y]
        good = ~np.isnan(row)
        if good.any() and not good.all():
            xs = np.arange(CW)
            T_hp[y] = np.interp(xs, xs[good], row[good])
    T_hp[np.isnan(T_hp)] = 128.0
    print("Built T_master:", T_hp.shape, "from", len(stack_hp), "frames", flush=True)
    return T_hp.astype(np.float32)


def geometry_ok(Wc):
    c = row_from_W(Wc)
    n0, n1, f0, f1 = c[0:2], c[2:4], c[4:6], c[6:8]
    wn = float(np.linalg.norm(n1 - n0))
    w12 = float(np.linalg.norm(f1 - f0))
    nm = 0.5 * (n0 + n1)
    fm = 0.5 * (f0 + f1)
    L = float(np.linalg.norm(fm - nm))
    if L < 320.0 or L > 1050.0:
        return False
    rn = wn / L
    r12 = w12 / max(1.0, wn)
    if not (0.055 <= rn <= 0.210):
        return False
    if not (0.92 <= r12 <= 1.85):
        return False
    v_neck = (fm - nm) / L
    v_nut = (n1 - n0) / max(1.0, wn)
    if abs(float(np.dot(v_neck, v_nut))) > 0.78:
        return False
    return True


def make_tmasks():
    yy, xx = np.mgrid[0:CH, 0:CW]
    Xc = xx / S + X0
    Yc = yy / S + Y0
    halfw = 0.5 * (W_NUT + (W_12 - W_NUT) * (Xc / 0.5))
    tmask = ((np.abs(Yc) < halfw * 1.22) & (Xc > -0.025) & (Xc < uOf(19.0))).astype(np.uint8)
    tmask_coarse = ((np.abs(Yc) < halfw * 1.48) & (Xc > -0.032) & (Xc < uOf(19.3))).astype(np.uint8)
    return tmask, tmask_coarse


class ClipTracker:
    def __init__(self, d):
        self.d = d
        self.W, self.H = d["W"], d["H"]
        self.n = len(d["frames_hp"])
        self.frames = d["frames_hp"]
        self.frames4 = [cv2.resize(im, (self.W // 4, self.H // 4), interpolation=cv2.INTER_AREA) for im in self.frames]
        self.frames2 = [cv2.resize(im, (self.W // 2, self.H // 2), interpolation=cv2.INTER_AREA) for im in self.frames]
        self.tmask, self.tmask_coarse = make_tmasks()
        self.D4 = np.diag([0.25, 0.25, 1.0]); self.D4i = np.linalg.inv(self.D4)
        self.D2 = np.diag([0.50, 0.50, 1.0]); self.D2i = np.linalg.inv(self.D2)
        self.crit4 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 35, 3e-4)
        self.crit2 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 3e-4)
        self.crit1 = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 16, 3e-4)
        self.probe = np.float32([[(x - X0) * S, (y - Y0) * S] for x, y in [
            pl(0, 0), pl(0, 1), pl(uOf(5), 0), pl(uOf(5), 1), pl(uOf(12), 0), pl(uOf(12), 1),
        ]])[None]

    def p_dist(self, Wa, Wb):
        pa = cv2.perspectiveTransform(self.probe, Wa)[0]
        pb = cv2.perspectiveTransform(self.probe, Wb)[0]
        inside = (pa[:, 0] >= -40) & (pa[:, 0] < self.W + 40) & (pa[:, 1] >= -40) & (pa[:, 1] < self.H + 40)
        if inside.sum() < 2:
            inside = np.ones(len(pa), dtype=bool)
        return float(np.abs(pa[inside] - pb[inside]).max())

    def vis_for(self, i, use_hand_free_fallback=False):
        v = self.d["vis_masks"][i]
        if use_hand_free_fallback and int(v.sum()) < 1500:
            return self.d["hand_free"][i]
        return v

    def ecc_step(self, T4, T2, T1, i, W_init, allow_coarse=False, use_hand_free_fallback=False, max_step=45.0):
        Wc = (W_init / W_init[2, 2]).astype(np.float64)
        vis = self.vis_for(i, use_hand_free_fallback)
        if allow_coarse:
            try:
                bm = cv2.warpPerspective(self.tmask_coarse, Wc, (self.W, self.H), flags=cv2.INTER_NEAREST)
                m4 = cv2.resize(((bm > 0) & (vis > 0)).astype(np.uint8), (self.W // 4, self.H // 4), interpolation=cv2.INTER_NEAREST)
                if m4.sum() > 60:
                    _, W4 = cv2.findTransformECC(T4, self.frames4[i], (self.D4 @ Wc @ self.D4i).astype(np.float32), cv2.MOTION_HOMOGRAPHY, self.crit4, m4, 3)
                    Wc4 = self.D4i @ W4.astype(np.float64) @ self.D4
                    Wc4 /= Wc4[2, 2]
                    if geometry_ok(Wc4) and self.p_dist(Wc4, Wc) < max_step:
                        Wc = Wc4
            except cv2.error:
                pass
        try:
            bm = cv2.warpPerspective(self.tmask, Wc, (self.W, self.H), flags=cv2.INTER_NEAREST)
            m2 = cv2.resize(((bm > 0) & (vis > 0)).astype(np.uint8), (self.W // 2, self.H // 2), interpolation=cv2.INTER_NEAREST)
            if m2.sum() > 200:
                _, W2 = cv2.findTransformECC(T2, self.frames2[i], (self.D2 @ Wc @ self.D2i).astype(np.float32), cv2.MOTION_HOMOGRAPHY, self.crit2, m2, 3)
                Wc2 = self.D2i @ W2.astype(np.float64) @ self.D2
                Wc2 /= Wc2[2, 2]
                if geometry_ok(Wc2) and self.p_dist(Wc2, Wc) < max_step:
                    Wc = Wc2
        except cv2.error:
            pass
        try:
            bm = cv2.warpPerspective(self.tmask, Wc, (self.W, self.H), flags=cv2.INTER_NEAREST)
            m1 = ((bm > 0) & (vis > 0)).astype(np.uint8)
            if m1.sum() < 600:
                return -1.0, None
            cc, Wr = cv2.findTransformECC(T1, self.frames[i], Wc.astype(np.float32), cv2.MOTION_HOMOGRAPHY, self.crit1, m1, 3)
            Wr64 = Wr.astype(np.float64)
            Wr64 /= Wr64[2, 2]
            if not geometry_ok(Wr64):
                return -1.0, None
            return float(cc), Wr64
        except cv2.error:
            return -1.0, None

    def pair_step(self, i_src, W_src, i_dst):
        """Consecutive frame-to-frame ECC (invariant to glare contrast inversion!) mapping W_src -> W_dst."""
        # Warp frame[i_src] into template coords as a 1-frame template, then match to frame[i_dst]
        T_pair = cv2.warpPerspective(self.frames[i_src], W_src, (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        vm_src = cv2.warpPerspective(self.vis_for(i_src, True), W_src, (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        # Only use template pixels that were actually visible on i_src
        T_pair_mask = ((self.tmask > 0) & (vm_src > 0)).astype(np.uint8)
        Wc = (W_src / W_src[2, 2]).astype(np.float64)
        vis_dst = self.vis_for(i_dst, True)
        # 1/2 scale then 1/1 scale
        T2 = cv2.resize(T_pair, (CW // 2, CH // 2), interpolation=cv2.INTER_AREA)
        for scale, T_use, F_use, D, Di, crit in [
            (2, T2, self.frames2[i_dst], self.D2, self.D2i, self.crit2),
            (1, T_pair, self.frames[i_dst], np.eye(3), np.eye(3), self.crit1),
        ]:
            try:
                bm = cv2.warpPerspective(T_pair_mask, Wc, (self.W, self.H), flags=cv2.INTER_NEAREST)
                m = ((bm > 0) & (vis_dst > 0)).astype(np.uint8)
                if scale == 2:
                    m = cv2.resize(m, (self.W // 2, self.H // 2), interpolation=cv2.INTER_NEAREST)
                if m.sum() < (180 if scale == 2 else 600):
                    continue
                cc, Wr = cv2.findTransformECC(T_use, F_use, (D @ Wc @ Di).astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit, m, 3)
                Wr64 = Di @ Wr.astype(np.float64) @ D
                Wr64 /= Wr64[2, 2]
                if geometry_ok(Wr64) and self.p_dist(Wr64, W_src) < 35.0:
                    Wc = Wr64
                    if scale == 1:
                        return float(cc), Wc
            except cv2.error:
                pass
        return -1.0, None

    def build_template_from_warps(self, warps, indices, fallback_T=None, blend_max=0.75):
        stack = []
        for i in indices:
            if warps[i] is None:
                continue
            r = cv2.warpPerspective(self.frames[i], warps[i], (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            vm = cv2.warpPerspective(self.vis_for(i, True), warps[i], (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            ones = cv2.warpPerspective(np.ones((self.H, self.W), np.uint8), warps[i], (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            r[(vm == 0) | (ones == 0)] = np.nan
            stack.append(r)
        stacked = np.stack(stack)
        cov = np.sum(~np.isnan(stacked), axis=0)
        with np.errstate(all="ignore"):
            T_self = np.nanmedian(stacked, axis=0)
        if fallback_T is not None:
            w = np.clip((cov - 2.0) / 8.0, 0.0, blend_max).astype(np.float32)
            T_self = np.where(np.isnan(T_self), fallback_T, w * T_self + (1.0 - w) * fallback_T)
        else:
            for y in range(CH):
                row = T_self[y]
                good = ~np.isnan(row)
                if good.any() and not good.all():
                    xs = np.arange(CW)
                    T_self[y] = np.interp(xs, xs[good], row[good])
            T_self[np.isnan(T_self)] = 128.0
        return T_self.astype(np.float32)

    def track_segment(self, T_hp, anchor_idx, anchor_W, i_min, i_max, extra_inits=None,
                      use_hand_free_fallback=False, max_step_1f=32.0, min_cc=0.30):
        T4 = cv2.resize(T_hp, (CW // 4, CH // 4), interpolation=cv2.INTER_AREA)
        T2 = cv2.resize(T_hp, (CW // 2, CH // 2), interpolation=cv2.INTER_AREA)
        out = [None] * self.n
        acc = [False] * self.n
        ccs = [0.0] * self.n

        cc_a, Wa = self.ecc_step(T4, T2, T_hp, anchor_idx, anchor_W, allow_coarse=True,
                                 use_hand_free_fallback=use_hand_free_fallback, max_step=45.0)
        if Wa is None or cc_a < min_cc:
            Wa = anchor_W.copy()
            cc_a = 0.50
        out[anchor_idx] = Wa; acc[anchor_idx] = True; ccs[anchor_idx] = cc_a

        def run_dir(indices):
            last_W = Wa; last_i = anchor_idx; prev_W = Wa
            vel = np.zeros(8, np.float64)
            for i in indices:
                gap = abs(i - last_i)
                if not use_hand_free_fallback and self.d["board_clean"][i].sum() < 350 and self.d["vis_masks"][i].sum() < 1200:
                    out[i] = None
                    continue
                c_prev = row_from_W(prev_W)
                pred_W = W_from_row(c_prev + 0.55 * vel) if np.linalg.norm(vel) < 35.0 else prev_W
                cands = [pred_W]
                if extra_inits is not None and extra_inits[i] is not None:
                    cands.append(extra_inits[i])
                if np.linalg.norm(vel) > 1.0:
                    cands.append(prev_W)

                best = (-2.0, None)
                max_jump = min(85.0, max_step_1f + 12.0 * min(gap, 5))
                for idx_c, cand in enumerate(cands):
                    cc, Wr = self.ecc_step(T4, T2, T_hp, i, cand, allow_coarse=(gap >= 2 or idx_c == 1),
                                           use_hand_free_fallback=use_hand_free_fallback, max_step=45.0)
                    if Wr is None or cc < min_cc:
                        continue
                    jmp = self.p_dist(Wr, last_W)
                    # Allow extra_init (calibrated W_old) even if camera zoomed rapidly during a gap
                    if jmp > max_jump and not (extra_inits is not None and extra_inits[i] is not None and self.p_dist(Wr, extra_inits[i]) < 30.0):
                        continue
                    if cc > best[0]:
                        best = (cc, Wr)
                    if cc > 0.58:
                        break

                if best[1] is not None:
                    cc, Wr = best
                    vel = (row_from_W(Wr) - row_from_W(last_W)) / max(1, gap)
                    out[i] = Wr; acc[i] = True; ccs[i] = cc
                    last_W = Wr; last_i = i; prev_W = Wr
                else:
                    vel *= 0.5
                    out[i] = extra_inits[i] if (extra_inits is not None and extra_inits[i] is not None) else prev_W
                    prev_W = out[i]

        if anchor_idx > i_min:
            run_dir(range(anchor_idx - 1, i_min - 1, -1))
        if anchor_idx < i_max:
            run_dir(range(anchor_idx + 1, i_max + 1))
        return out, acc, ccs


def finalize_rows(warps, acc, ccs):
    n = len(warps)
    C = [None if w is None else row_from_W(w) for w in warps]
    i = 0
    while i < n:
        if C[i] is not None and not acc[i]:
            j = i
            while j < n and C[j] is not None and not acc[j]:
                j += 1
            L = i - 1 if i > 0 and acc[i - 1] and C[i - 1] is not None else None
            R = j if j < n and acc[j] and C[j] is not None else None
            for t in range(i, j):
                if L is not None and R is not None:
                    a = (t - L) / (R - L)
                    C[t] = C[L] * (1.0 - a) + C[R] * a
                elif L is not None:
                    C[t] = C[L].copy()
                elif R is not None:
                    C[t] = C[R].copy()
            i = j
        else:
            i += 1
    C_sm = [None if c is None else c.copy() for c in C]
    for i in range(1, n - 1):
        if C[i] is not None and C[i - 1] is not None and C[i + 1] is not None:
            mid = 0.5 * (C[i - 1] + C[i + 1])
            if np.abs(C[i] - mid).max() < 2.5:
                C_sm[i] = 0.75 * C[i] + 0.25 * mid
    rows = []
    for i in range(n):
        if C_sm[i] is None:
            rows.append(None)
        else:
            conf = round(max(0.55, float(ccs[i])) if acc[i] else 0.50, 3)
            rows.append([round(float(x), 2) for x in C_sm[i]] + [conf])
    return rows


def fix_r2(recs, T_master_hp):
    print("\n=== Fixing r2 (rec=2 clip=2) ===", flush=True)
    d = load_clip_data(recs, "r2", 2, 2)
    tr = ClipTracker(d)
    n = tr.n
    # Use p_old as extra candidate ONLY on f>=360 where p_old is already dead-on (fast end zoom-out)
    extra = [W_from_row(d["p_old"][i]) if (i >= 360 and isinstance(d["p_old"][i], list)) else None for i in range(n)]
    w1, a1, cc1 = tr.track_segment(T_master_hp, 390, W_from_row(d["p_old"][390]), 0, n - 1, extra_inits=extra)
    print(f"  [r2 p1] accepted={sum(a1)}/{n} med_cc={np.median([c for c, a in zip(cc1, a1) if a]):.3f}", flush=True)
    good = [i for i in range(n) if a1[i] and d["ts_counts"][i] < 12000]
    if len(good) < 25:
        good = [i for i in range(n) if a1[i]]
    T_self = tr.build_template_from_warps(w1, good[::max(1, len(good) // 65)], fallback_T=T_master_hp, blend_max=0.75)
    w2, a2, cc2 = tr.track_segment(T_self, 390, w1[390], 0, n - 1, extra_inits=extra)
    print(f"  [r2 p2] accepted={sum(a2)}/{n} med_cc={np.median([c for c, a in zip(cc2, a2) if a]):.3f}", flush=True)
    return d, finalize_rows(w2, a2, cc2), a2, cc2


def fix_jig(recs, T_master_hp):
    print("\n=== Fixing jig (rec=3 clip=0) ===", flush=True)
    d = load_clip_data(recs, "jig", 3, 0)
    tr = ClipTracker(d)
    n = tr.n
    T4 = cv2.resize(T_master_hp, (CW // 4, CH // 4), interpolation=cv2.INTER_AREA)
    T2 = cv2.resize(T_master_hp, (CW // 2, CH // 2), interpolation=cv2.INTER_AREA)

    # Calibrate exact static template correction C_jig across 5 clean frames before the zoom
    C_list = []
    for fi in [40, 85, 130, 165, 195]:
        W_old = W_from_row(d["p_old"][fi])
        cc, W_al = tr.ecc_step(T4, T2, T_master_hp, fi, W_old, allow_coarse=True, max_step=55.0)
        if W_al is not None and cc > 0.55:
            C = np.linalg.inv(W_old) @ W_al
            C /= C[2, 2]
            C_list.append(C)
            print(f"  [jig cal] f={fi} cc={cc:.3f} dist={tr.p_dist(W_old, W_al):.1f}px", flush=True)
    C_med = np.median(np.stack(C_list), axis=0)
    C_med /= C_med[2, 2]

    # Pre-calibrated W0_cal for ALL 351 frames (preserves smooth camera zoom f=205..350!)
    W0_cal = []
    for i in range(n):
        row = d["p_old"][i]
        if isinstance(row, list):
            Wc = W_from_row(row) @ C_med
            Wc /= Wc[2, 2]
            W0_cal.append(Wc)
        else:
            W0_cal.append(None)

    w1, a1, cc1 = tr.track_segment(T_master_hp, 150, W0_cal[150], 0, n - 1, extra_inits=W0_cal, max_step_1f=40.0)
    print(f"  [jig p1] accepted={sum(a1)}/{n} med_cc={np.median([c for c, a in zip(cc1, a1) if a]):.3f}", flush=True)
    good = [i for i in range(n) if a1[i] and d["ts_counts"][i] < 12000]
    if len(good) < 25:
        good = [i for i in range(n) if a1[i]]
    T_self = tr.build_template_from_warps(w1, good[::max(1, len(good) // 65)], fallback_T=T_master_hp, blend_max=0.72)
    w2, a2, cc2 = tr.track_segment(T_self, 150, w1[150], 0, n - 1, extra_inits=W0_cal, max_step_1f=40.0)
    print(f"  [jig p2] accepted={sum(a2)}/{n} med_cc={np.median([c for c, a in zip(cc2, a2) if a]):.3f}", flush=True)
    return d, finalize_rows(w2, a2, cc2), a2, cc2


def fix_sk2(recs, T_master_hp):
    print("\n=== Fixing sk2 (rec=0 clip=1) ===", flush=True)
    d = load_clip_data(recs, "sk2", 0, 1)
    tr = ClipTracker(d)
    n = tr.n

    # 1. Normal-lighting half: f=304..838 tracked against T_master_hp + self-template polish
    w_hi1, a_hi1, cc_hi1 = tr.track_segment(T_master_hp, 560, W_from_row(d["p_old"][560]), 304, n - 1)
    print(f"  [sk2 hi p1] accepted={sum(a_hi1[304:])}/{n-304}", flush=True)
    good_hi = [i for i in range(315, n) if a_hi1[i] and d["ts_counts"][i] < 12000]
    if len(good_hi) < 25:
        good_hi = [i for i in range(315, n) if a_hi1[i]]
    T_hi = tr.build_template_from_warps(w_hi1, good_hi[::max(1, len(good_hi) // 65)], fallback_T=T_master_hp, blend_max=0.75)
    w_hi, a_hi, cc_hi = tr.track_segment(T_hi, 560, w_hi1[560], 304, n - 1)
    print(f"  [sk2 hi p2] accepted={sum(a_hi[304:])}/{n-304} med_cc={np.median([c for c, a in zip(cc_hi[304:], a_hi[304:]) if a]):.3f}", flush=True)

    # 2. Bridge glare contrast-inversion transition f=306 -> f=220 using consecutive frame-to-frame ECC!
    # Lighting changes <2% between adjacent frames 40ms apart, so phase stays 100% locked to f=306's 12-TET frame!
    w_br = [None] * n
    w_br[306] = w_hi[306].copy()
    br_ok = [306]
    for i in range(305, 199, -1):
        cc_p, Wp = tr.pair_step(i + 1, w_br[i + 1], i)
        if Wp is not None and cc_p > 0.45:
            w_br[i] = Wp
            br_ok.append(i)
        else:
            # Try 2-frame jump from i+2
            if i + 2 <= 306 and w_br[i + 2] is not None:
                cc_p2, Wp2 = tr.pair_step(i + 2, w_br[i + 2], i)
                if Wp2 is not None and cc_p2 > 0.45:
                    w_br[i] = Wp2
                    br_ok.append(i)
                    continue
            w_br[i] = w_br[i + 1].copy()
    print(f"  [sk2 bridge 306->200] locked={len(br_ok)}/107, f=240 nut_x={0.5*(row_from_W(w_br[240])[0]+row_from_W(w_br[240])[2]):.1f} (old={0.5*(d['p_old'][240][0]+d['p_old'][240][2]):.1f})", flush=True)

    # Build glare-regime template T_glare directly from bridged frames f=205..295 (NO blend with inverted T_master!)
    glare_idxs = [i for i in range(205, 296, 2) if i in br_ok]
    T_glare = tr.build_template_from_warps(w_br, glare_idxs, fallback_T=None)

    # Save visual check of T_glare (raw grayscale median) to verify nut=0 and frets 1..15!
    stack_raw = []
    for i in glare_idxs[::2]:
        g = cv2.cvtColor(d["frames_bgr"][i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        rr = cv2.warpPerspective(g, w_br[i], (CW, CH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        vm = cv2.warpPerspective(tr.vis_for(i, True), w_br[i], (CW, CH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        rr[vm == 0] = np.nan
        stack_raw.append(rr)
    with np.errstate(all="ignore"):
        T_glare_raw = np.nanmedian(np.stack(stack_raw), axis=0)
    T_glare_raw[np.isnan(T_glare_raw)] = 100.0
    vis_g = cv2.cvtColor(np.clip(T_glare_raw, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for f in range(0, 18):
        x = int(round((uOf(f) - X0) * S))
        if 0 <= x < CW:
            col = (38, 93, 232) if f == 0 else ((71, 224, 253) if f in (3, 5, 7, 9, 12, 15) else (200, 200, 200))
            cv2.line(vis_g, (x, 0), (x, 28), col, 2 if f == 0 else 1)
            cv2.line(vis_g, (x, CH - 28), (x, CH), col, 2 if f == 0 else 1)
    cv2.imwrite(os.path.join(ART, "sk2_glare_template_check.jpg"), vis_g, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 3. Track glare half f=303 -> f=15 against T_glare! (Use hand_free fallback for f=15..42 where SAM board mask is empty)
    w_lo1, a_lo1, cc_lo1 = tr.track_segment(T_glare, 240, w_br[240], 15, 303, use_hand_free_fallback=True, max_step_1f=32.0)
    print(f"  [sk2 lo p1] accepted={sum(a_lo1[15:304])}/{304-15} med_cc={np.median([c for c, a in zip(cc_lo1[15:304], a_lo1[15:304]) if a]):.3f}", flush=True)

    # Pass 2 polish on glare half using broader glare template (f=50..295) anchored to f=240
    good_lo = [i for i in range(50, 296) if a_lo1[i]]
    T_glare2 = tr.build_template_from_warps(w_lo1, good_lo[::max(1, len(good_lo) // 60)], fallback_T=T_glare, blend_max=0.65)
    w_lo, a_lo, cc_lo = tr.track_segment(T_glare2, 240, w_lo1[240], 15, 303, use_hand_free_fallback=True, max_step_1f=32.0)
    print(f"  [sk2 lo p2] accepted={sum(a_lo[15:304])}/{304-15} med_cc={np.median([c for c, a in zip(cc_lo[15:304], a_lo[15:304]) if a]):.3f}", flush=True)

    # Combine low (15..303) + high (304..838); leave f=0..14 None (camera is still on guitar body)
    w_all = [None] * n
    a_all = [False] * n
    cc_all = [0.0] * n
    for i in range(15, 304):
        w_all[i] = w_lo[i]; a_all[i] = a_lo[i]; cc_all[i] = cc_lo[i]
    for i in range(304, n):
        w_all[i] = w_hi[i]; a_all[i] = a_hi[i]; cc_all[i] = cc_hi[i]
    # Check seam continuity at 303->304
    if w_all[303] is not None and w_all[304] is not None:
        print(f"  [sk2 seam 303->304] dist={tr.p_dist(w_all[303], w_all[304]):.1f}px", flush=True)
    return d, finalize_rows(w_all, a_all, cc_all), a_all, cc_all


def render_kymo_panel(frames_bgr, p_rows, title):
    U0, U1 = -0.04, uOf(15.5)
    Sk = 1000.0
    Wk = int(round((U1 - U0) * Sk))
    Hk = 100
    Yk0, Yk1 = -0.055, 0.055
    Syk = Hk / (Yk1 - Yk0)
    Ak = np.array([[Sk, 0, -U0 * Sk], [0, Syk, -Yk0 * Syk], [0, 0, 1]], np.float64)
    Aki = np.linalg.inv(Ak)
    n = min(len(frames_bgr), len(p_rows))
    kymo = np.zeros((n, Wk, 3), np.uint8)
    for fi in range(n):
        row = p_rows[fi]
        if not isinstance(row, list) or (row[8] if len(row) > 8 else 1.0) < 0.35:
            kymo[fi] = (40, 0, 40)
            continue
        H = H_from_row(row)
        rect = cv2.warpPerspective(frames_bgr[fi], H @ Aki, (Wk, Hk), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        kymo[fi] = np.median(rect[32:68], axis=0).astype(np.uint8)
    vis = cv2.resize(kymo, (Wk, 220), interpolation=cv2.INTER_AREA)
    for f in range(0, 16):
        x = int(round((uOf(f) - U0) * Sk))
        if 0 <= x < Wk:
            col = (38, 93, 232) if f == 0 else ((71, 224, 253) if f in (3, 5, 7, 9, 12, 15) else (200, 200, 200))
            cv2.line(vis, (x, 0), (x, 18), col, 2 if f == 0 else 1)
            cv2.line(vis, (x, 202), (x, 220), col, 2 if f == 0 else 1)
            for yy in range(24, 198, 8):
                vis[yy:yy+3, x] = (0.5 * vis[yy:yy+3, x] + 0.5 * np.array(col)).astype(np.uint8)
            if f in (0, 3, 5, 7, 9, 12, 15):
                cv2.putText(vis, str(f), (x - 6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
    hdr = np.zeros((24, Wk, 3), np.uint8)
    cv2.putText(hdr, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
    return np.vstack([hdr, vis])


def draw_grid_on_frame(fr, row, label):
    out = fr.copy()
    if isinstance(row, list) and (row[8] if len(row) > 8 else 1.0) >= 0.35:
        H = H_from_row(row)
        nm = np.array([0.5 * (row[0] + row[2]), 0.5 * (row[1] + row[3])])
        fm = np.array([0.5 * (row[4] + row[6]), 0.5 * (row[5] + row[7])])
        dx, dy = fm[0] - nm[0], fm[1] - nm[1]
        ang = math.atan2(dy, dx)
        rot = (math.pi if dx < 0 else 0.0) - ang
        while rot > math.pi: rot -= 2 * math.pi
        while rot < -math.pi: rot += 2 * math.pi
        neck_len = max(40.0, math.hypot(dx, dy))
        ow, oh = 640, 260
        sc = min(ow * 0.72, oh * 2.15) / neck_len
        cx, cy = nm[0] + dx * 0.48, nm[1] + dy * 0.48
        M_rot = cv2.getRotationMatrix2D((cx, cy), -math.degrees(rot), sc)
        M_rot[0, 2] += ow * 0.50 - cx
        M_rot[1, 2] += oh * 0.54 - cy
        M3 = np.vstack([M_rot, [0, 0, 1]])
        out = cv2.warpAffine(fr, M_rot, (ow, oh), flags=cv2.INTER_LINEAR)
        H_out = M3 @ H

        def pt(u, v):
            p = cv2.perspectiveTransform(np.float32([[pl(u, v)]]), H_out)[0][0]
            return (int(round(p[0])), int(round(p[1])))

        cv2.line(out, pt(0, 0), pt(uOf(18), 0), (220, 220, 220), 1, cv2.LINE_AA)
        cv2.line(out, pt(0, 1), pt(uOf(18), 1), (220, 220, 220), 1, cv2.LINE_AA)
        for f in range(0, 18):
            u = uOf(f)
            a, b = pt(u, 0), pt(u, 1)
            if f == 0:
                col, lw = (38, 93, 232), 2
            elif f in (3, 5, 7, 9, 12, 15, 17):
                col, lw = (71, 224, 253), 1
            else:
                col, lw = (210, 210, 210), 1
            cv2.line(out, a, b, col, lw, cv2.LINE_AA)
            if f in (0, 3, 5, 7, 9, 12, 15):
                u_lbl = 0.0 if f == 0 else 0.5 * (uOf(f - 1) + uOf(f))
                lp = pt(u_lbl, -0.55)
                cv2.putText(out, str(f), (lp[0] - 6, max(18, lp[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                cv2.putText(out, str(f), (lp[0] - 6, max(18, lp[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    else:
        out = cv2.resize(fr, (640, 260))
    cv2.rectangle(out, (0, 0), (290, 24), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["r2", "sk2", "jig"], default=None, help="Run only one clip and save /tmp/sam/<tag>_v5_fix.json")
    ap.add_argument("--assemble", action="store_true", help="Assemble kymograph + frame sheets from saved v5_fix JSONs")
    ap.add_argument("--apply", action="store_true", help="Write fixed poses from saved v5_fix JSONs into data/recordings.js")
    args = ap.parse_args()

    prefix, recs, suffix = load_recs()

    CLIP_META = [
        ("r2",  2, 2, [47, 118, 199, 275, 356, 470], fix_r2),
        ("sk2", 0, 1, [35, 83, 209, 300, 351, 753],  fix_sk2),
        ("jig", 3, 0, [35, 146, 230, 270, 314, 345], fix_jig),
    ]

    if not args.assemble:
        T_master_hp = build_master_template(recs)
        for tag, ri, ci, sample_fs, fn in CLIP_META:
            if args.only and args.only != tag:
                continue
            d, p_new, a2, cc2 = fn(recs, T_master_hp)
            out_j = f"/tmp/sam/{tag}_v5_fix.json"
            json.dump({"fps": d["fps"], "p": p_new, "acc": [int(x) for x in a2], "cc": [round(float(x), 3) for x in cc2]}, open(out_j, "w"))
            print(f"Saved {out_j} ({sum(a2)}/{len(a2)} accepted)", flush=True)

    if args.assemble or (args.only is None):
        kymo_panels, frame_rows = [], []
        for tag, ri, ci, sample_fs, _ in CLIP_META:
            out_j = f"/tmp/sam/{tag}_v5_fix.json"
            res = json.load(open(out_j))
            p_new = res["p"]
            clip = recs[ri]["hdClips"][ci]
            mp4 = os.path.join(REPO, clip["src"].split("?")[0])
            cap = cv2.VideoCapture(mp4)
            frames_bgr = []
            while True:
                ok, fr = cap.read()
                if not ok: break
                frames_bgr.append(fr)
            cap.release()
            kymo_panels.append(render_kymo_panel(frames_bgr, clip["p"], f"{tag} BEFORE (old)"))
            kymo_panels.append(render_kymo_panel(frames_bgr, p_new, f"{tag} AFTER v2 (fixed)"))
            tiles = [draw_grid_on_frame(frames_bgr[fi], p_new[fi], f"{tag} v2 f={fi}") for fi in sample_fs]
            frame_rows.append(np.hstack(tiles[:3]))
            frame_rows.append(np.hstack(tiles[3:6]))
            if args.apply:
                recs[ri]["hdClips"][ci]["p"] = p_new

        kymo_out = os.path.join(ART, "drifting_3clips_kymo_v2.jpg")
        cv2.imwrite(kymo_out, np.vstack(kymo_panels), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("Saved", kymo_out, flush=True)

        frames_out = os.path.join(ART, "drifting_3clips_after_v2.jpg")
        cv2.imwrite(frames_out, np.vstack(frame_rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("Saved", frames_out, flush=True)

        if args.apply:
            open(REC_JS, "w").write(prefix + json.dumps(recs, separators=(",", ":")) + suffix)
            print("UPDATED", REC_JS, os.path.getsize(REC_JS) // 1024, "KB", flush=True)


if __name__ == "__main__":
    main()
