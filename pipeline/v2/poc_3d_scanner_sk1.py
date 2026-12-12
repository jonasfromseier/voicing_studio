"""Option A Proof-of-Concept (Refined):
Metric 3D Gibson Archtop CAD (solvePnP) x Differentiable Neck-Constrained 3D MANO Fitting
on 6 frames of sk1 ONLY. Zero edits inside /home/antigravity/voicing-studio/.
"""
import os

import json, math, os, sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import roma
import librosa
from scipy.optimize import least_squares
from wilor_mini.models.wilor import WiLor
from wilor_mini.utils import utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebuild_fullneck_ai import uOf, pl, H_from_row, apply_H_pts, poly_fill_mask

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
WILOR_DIR = "/tmp/wilor_poc/pretrained_models/"

# Metric Gibson 24.75" archtop scale
L_SCALE = 0.62865
STR_NAMES = ["E6", "A5", "D4", "G3", "B2", "e1"]
OPEN_MIDI = [40, 45, 50, 55, 59, 64]
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
STR_V = np.linspace(0.08, 0.92, 6)

FINGERS = [
    ("T", 4,  [2, 3, 4],     (255, 165, 0),   (0, 165, 255)),
    ("1", 8,  [6, 7, 8],     (70, 255, 110),  (110, 255, 70)),
    ("2", 12, [10, 11, 12],  (60, 215, 255),  (255, 215, 60)),
    ("3", 16, [14, 15, 16],  (245, 95, 245),  (245, 95, 245)),
    ("4", 20, [18, 19, 20],  (255, 240, 80),  (80, 240, 255)),
]

TARGET_BEATS = [
    ("M25 2& CHIK", 50,  "chik", 59.037, 59.350),
    ("M26 4  BOOM", 279, "boom", 68.034, 68.290),
    ("M26 4& CHIK", 283, "chik", 68.290, 68.580),
    ("M27 1  BOOM", 289, "boom", 68.580, 68.859),
    ("M27 3  BOOM", 312, "boom", 69.462, 69.764),
    ("M27 3& CHIK", 322, "chik", 69.764, 70.020),
]


def u_to_fret(u):
    if u <= 0.0:
        return 0.0
    if u >= 0.90:
        return 22.0
    return -12.0 * math.log2(max(1e-4, 1.0 - u))


def neck_half_width_m(X):
    u = X / L_SCALE
    w_u = 0.067 + (0.083 - 0.067) * (u / 0.5)
    return 0.5 * w_u * L_SCALE


def neck_z_str(X):
    u = np.clip(X / L_SCALE, 0.0, 0.8)
    return 0.0015 + 0.0022 * u


def calibrate_gibson_camera(clip, bt):
    wN, w12 = bt["wNut"], bt["w12"]
    H = H_from_row(clip["aiCanonPose"], wN, w12)
    obj_pts, img_pts = [], []
    for f in [0, 2, 5, 7, 9, 12, 15]:
        u = float(uOf(f))
        for v in [0.0, 0.5, 1.0]:
            u_p, y_p = pl(u, v, wN, w12)
            obj_pts.append([u_p * L_SCALE, y_p * L_SCALE, 0.0])
            img_pts.append(apply_H_pts(H, np.float32([[u_p, y_p]]))[0])
    obj_pts = np.array(obj_pts, dtype=np.float64)
    img_pts = np.array(img_pts, dtype=np.float64)

    best = None
    for f_px in [8000, 10000, 11000, 11500, 12000, 12500, 13000, 14000, 16000]:
        K = np.array([[float(f_px), 0.0, 480.0], [0.0, float(f_px), 270.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj_pts, img_pts, K, None, flags=cv2.SOLVEPNP_IPPE)
        for rv, tv in zip(rvecs, tvecs):
            rv2, tv2 = cv2.solvePnPRefineLM(obj_pts, img_pts, K, None, rv, tv)
            R, _ = cv2.Rodrigues(rv2)
            if R[2, 2] >= -0.2 or R[1, 2] >= -0.2 or tv2[2, 0] <= 0.2:
                continue
            proj, _ = cv2.projectPoints(obj_pts, rv2, tv2, K, None)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1)))
            if best is None or err < best[0]:
                best = (err, f_px, K, R, rv2, tv2.reshape(3))
    err, f_px, K_neck, R_neck, rvec_neck, t_neck = best
    print(f"=== Gibson 3D Camera Calibration (solvePnP IPPE + LM) ===", flush=True)
    print(f"  f_px={f_px} | reproj_err={err:.4f}px | cam_dist={np.linalg.norm(t_neck)*100:.1f}cm", flush=True)
    assert err < 0.5
    return K_neck, R_neck, rvec_neck, t_neck, H


def decode_mask(polys):
    m = np.zeros((540, 960), np.uint8)
    for d in (polys or []):
        pts = []; x, y = d[0], d[1]; pts.append([x, y])
        for i in range(2, len(d), 2):
            x += d[i]; y += d[i + 1]; pts.append([x, y])
        cv2.fillPoly(m, [np.array(pts, np.int32)], 255)
    return m > 0


def hand_bbox_from_frame(fr, hm, neck_core):
    ext = (hm & (~neck_core)).astype(np.uint8)
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(ext)
    comps = [(c, stats[c, cv2.CC_STAT_AREA], stats[c, :4]) for c in range(1, n_cc) if stats[c, cv2.CC_STAT_AREA] >= 350]
    comps.sort(key=lambda z: -z[1])
    x0, y0, w0, h0 = comps[0][2]
    xs, ys = [x0, x0 + w0], [y0, y0 + h0]
    for c, ar, (xc, yc, wc, hc) in comps[1:]:
        if not (xc > x0 + w0 + 20 or xc + wc < x0 - 20):
            xs.extend([xc, xc + wc]); ys.extend([yc, yc + hc])
    return [min(xs), min(ys), max(xs), max(ys)]


def run_wilor_left(model, fr, bbox):
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    bsize = 1.65 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    patch, _ = utils.generate_image_patch_cv2(fr, cx, cy, bsize, bsize, 256, 256, True, 1.0, 0, border_mode=cv2.BORDER_CONSTANT)
    inp = torch.from_numpy(patch[None].astype(np.float32))
    with torch.no_grad():
        wo = {k: v.cpu().float().numpy() for k, v in model(inp).items()}
    # Save raw right-hand MANO tensors BEFORE left-hand X-mirroring!
    go_r = wo["global_orient"].copy()   # [1, 1, 3] rotvec
    hp_r = wo["hand_pose"].copy()       # [1, 15, 3] rotvec
    betas_r = wo["betas"].copy()        # [1, 10]

    wo["pred_cam"][:, 1] = -wo["pred_cam"][:, 1]
    kp3d = wo["pred_keypoints_3d"][0].copy()
    verts = wo["pred_vertices"][0].copy()
    kp3d[:, 0] = -kp3d[:, 0]
    verts[:, 0] = -verts[:, 0]
    img_sz = np.array([[960.0, 540.0]])
    s_fl = 5000.0 / 256.0 * 960.0
    cam_t = utils.cam_crop_to_full(wo["pred_cam"], np.array([[cx, cy]]), np.array([bsize]), img_sz, s_fl)
    kp2d = utils.perspective_projection(kp3d[None], translation=cam_t, focal_length=np.array([[s_fl, s_fl]]), camera_center=img_sz / 2)[0]
    return verts, kp3d, kp2d, go_r, hp_r, betas_r


def project_K(pts_cam, K):
    z = np.clip(pts_cam[:, 2:3], 0.05, 50.0)
    return ((K @ (pts_cam / z).T).T)[:, :2]


def place_mano_in_gibson_cam(kp3d, kp2d, K_neck):
    fx = K_neck[0, 0]
    cx, cy = K_neck[0, 2], K_neck[1, 2]
    span2d = np.max(kp2d, axis=0) - np.min(kp2d, axis=0)
    span3d = np.max(kp3d[:, :2], axis=0) - np.min(kp3d[:, :2], axis=0)
    tz0 = float(fx * np.mean(span3d / np.maximum(1.0, span2d)))
    mean2d = np.mean(kp2d, axis=0)
    mean3d = np.mean(kp3d, axis=0)
    tx0 = (mean2d[0] - cx) / fx * tz0 - mean3d[0]
    ty0 = (mean2d[1] - cy) / fx * tz0 - mean3d[1]

    def res(params):
        tx, ty, tz, s = params
        return (project_K(s * kp3d + np.array([tx, ty, tz]), K_neck) - kp2d).ravel()

    x0 = np.array([tx0, ty0, tz0 - mean3d[2], 1.0], dtype=np.float64)
    sol = least_squares(res, x0, bounds=([-2, -2, 2, 0.92], [2, 2, 9, 1.08]), method="trf")
    tx, ty, tz, s_hand = sol.x
    return float(s_hand), np.array([tx, ty, tz], dtype=np.float64)


def identify_tip_clusters(verts, kp3d):
    clusters = {}
    for fname, tip_j, _, _, _ in FINGERS:
        d_tip = np.linalg.norm(verts - kp3d[tip_j], axis=1)
        idx = np.where(d_tip < 0.0115)[0]
        if len(idx) < 4:
            idx = np.argsort(d_tip)[:12]
        clusters[fname] = idx
    return clusters


def eval_mano_left_torch(mano_layer, go_rv, hp_rv, betas_t):
    go_rm = roma.rotvec_to_rotmat(go_rv.reshape(-1, 3)).reshape(1, 1, 3, 3)
    hp_rm = roma.rotvec_to_rotmat(hp_rv.reshape(-1, 3)).reshape(1, 15, 3, 3)
    mo = mano_layer(global_orient=go_rm, hand_pose=hp_rm, betas=betas_t, pose2rot=False)
    v_l = torch.cat([-mo.vertices[0, :, 0:1], mo.vertices[0, :, 1:3]], dim=1)
    j_l = torch.cat([-mo.joints[0, :, 0:1], mo.joints[0, :, 1:3]], dim=1)
    return v_l, j_l


def fit_mano_to_3d_neck(
    model, verts_raw, kp3d_raw, kp2d, go_r, hp_r, betas_r,
    s_hand, t_hand0, K_neck, R_neck, t_neck, H_canon, wN, w12, clusters
):
    """Differentiable Neck-Constrained 3D MANO Fitting:
    Allows global hand orientation + ray depth + subtle finger pose adaptation
    so the 3D hand tilts ~30-45 deg onto the Gibson neck without floating off in Z."""
    # Sanity check PyTorch MANO matches run_wilor_left to < 1e-4 m
    go_init = torch.tensor(go_r, dtype=torch.float32)
    hp_init = torch.tensor(hp_r, dtype=torch.float32)
    betas_t = torch.tensor(betas_r, dtype=torch.float32)
    with torch.no_grad():
        v0_chk, j0_chk = eval_mano_left_torch(model.mano, go_init, hp_init, betas_t)
        diff_chk = float(torch.max(torch.abs(v0_chk - torch.tensor(verts_raw, dtype=torch.float32))))
        assert diff_chk < 2e-4, f"MANO PyTorch forward mismatch: {diff_chk}"

    # Shift along camera ray so initial hand sits right at the neck's depth (2D projection invariant!)
    H_inv = np.linalg.inv(H_canon)
    p2_thumb = cv2.perspectiveTransform(kp2d[4].reshape(1, 1, 2).astype(np.float64), H_inv)[0, 0]
    w_th = wN + (w12 - wN) * (p2_thumb[0] / 0.5)
    v_2d_thumb = float(0.5 + p2_thumb[1] / w_th)

    # Approximate X_neck of hand center from middle fingertip ray intersection
    p2_mid = cv2.perspectiveTransform(kp2d[12].reshape(1, 1, 2).astype(np.float64), H_inv)[0, 0]
    x_mid_est = float(np.clip(p2_mid[0] * L_SCALE, 0.02, 0.42))
    neck_mid_cam = R_neck @ np.array([x_mid_est, 0.0, 0.0]) + t_neck
    hand_mid_cam = s_hand * kp3d_raw[12] + t_hand0
    ray_sc = float(neck_mid_cam[2] / max(0.5, hand_mid_cam[2]))

    # Metric scale initialized at ray_sc * s_hand (~1.14-1.17 = natural Gibson hand size at neck depth)
    s_fixed = float(np.clip(s_hand * ray_sc, 0.92, 1.25))
    t_init = torch.tensor(t_hand0 * ray_sc, dtype=torch.float32)

    K_t = torch.tensor(K_neck, dtype=torch.float32)
    R_t = torch.tensor(R_neck, dtype=torch.float32)
    tn_t = torch.tensor(t_neck, dtype=torch.float32)
    kp2d_t = torch.tensor(kp2d, dtype=torch.float32)

    go_var = go_init.clone().detach().requires_grad_(True)
    hp_var = hp_init.clone().detach().requires_grad_(True)
    t_var = t_init.clone().detach().requires_grad_(True)

    front_cl = [torch.tensor(clusters[fn], dtype=torch.long) for fn in ["1", "2", "3", "4"]]
    thumb_cl = torch.tensor(clusters["T"], dtype=torch.long)
    front_all = torch.cat(front_cl)

    opt = torch.optim.Adam([go_var, hp_var, t_var], lr=0.018)
    for it in range(150):
        opt.zero_grad()
        v_l, j_l = eval_mano_left_torch(model.mano, go_var, hp_var, betas_t)
        V_cam = s_fixed * v_l + t_var[None, :]
        J_cam = s_fixed * j_l + t_var[None, :]

        # 2D keypoint reprojection in pixels
        J_proj_h = (K_t @ J_cam.T).T
        J_proj = J_proj_h[:, :2] / torch.clamp(J_proj_h[:, 2:3], min=0.2)
        L_2d = torch.mean(torch.sum((J_proj - kp2d_t) ** 2, dim=-1))

        # Preserve finger articulation, allow global wrist orientation to pitch/yaw onto tilted neck
        L_pose = torch.sum((hp_var - hp_init) ** 2)
        L_orient = torch.sum((go_var - go_init) ** 2)

        # Transform into Guitar Neck frame (meters -> mm scaled residuals)
        V_nk = (R_t.T @ (V_cam.T - tn_t[:, None])).T
        J_nk = (R_t.T @ (J_cam.T - tn_t[:, None])).T

        # Smooth penetration penalty on front fingertip + thumb tip vertices inside fretboard slab
        vf = V_nk[front_all]
        u_f = vf[:, 0] / L_SCALE
        hw_f = 0.5 * (0.067 + (0.083 - 0.067) * (u_f / 0.5)) * L_SCALE
        on_board_f = (vf[:, 0] > -0.01) & (vf[:, 0] < 0.45) & (torch.abs(vf[:, 1]) <= hw_f + 0.004) & (vf[:, 2] > -0.022)
        pen_f = torch.sum(F.relu(-0.0005 - vf[on_board_f, 2]) * 1000.0) if on_board_f.any() else torch.tensor(0.0)

        vt_th = V_nk[thumb_cl]
        u_th = vt_th[:, 0] / L_SCALE
        hw_th = 0.5 * (0.067 + (0.083 - 0.067) * (u_th / 0.5)) * L_SCALE
        on_board_th = (vt_th[:, 0] > -0.01) & (vt_th[:, 0] < 0.45) & (torch.abs(vt_th[:, 1]) <= hw_th + 0.003) & (vt_th[:, 2] > -0.022)
        pen_th = torch.sum(F.relu(-0.001 - vt_th[on_board_th, 2]) * 1000.0) if on_board_th.any() else torch.tensor(0.0)
        L_pen = pen_f + pen_th

        # Physical wrap constraints:
        # 1) Wrist sits behind/under fretboard (Z_nk <= +0.005 m)
        w_pen = F.relu(J_nk[0, 2] - 0.005) * 1000.0
        # 2) Closest 2 front fingertips over/near fretboard sit near string height Z ≈ +0.0015 m
        tip_zs = []
        for cl in front_cl:
            vt = V_nk[cl]
            # Smooth softmin of Z in mm
            tip_zs.append(-0.5 * torch.logsumexp(-vt[:, 2] * 1000.0 / 0.5, dim=0))
        tip_zs_t = torch.stack(tip_zs)
        zs_sorted, _ = torch.sort(tip_zs_t)
        # Note: don't over-weight Z pull against L_2d: scale mm linearly with gentle Huber / L1
        L_seat = F.smooth_l1_loss(zs_sorted[0], torch.tensor(1.5), beta=1.5) + 0.45 * F.smooth_l1_loss(zs_sorted[1], torch.tensor(2.2), beta=1.5)
        # 3) Thumb-over pull when T's 2D ray lies near/above top E6 rail (v_2d_thumb < 0.12)
        L_thumb = torch.tensor(0.0)
        if v_2d_thumb < 0.14:
            vt = V_nk[thumb_cl]
            tz_min = -0.5 * torch.logsumexp(-vt[:, 2] * 1000.0 / 0.5, dim=0)
            L_thumb = F.smooth_l1_loss(tz_min, torch.tensor(2.0), beta=2.0)

        # Balanced multi-term loss (L_2d kept dominant so 2D lock stays tight!)
        loss = 2.0 * L_2d + 6.0 * L_pose + 0.15 * L_orient + 1.5 * L_pen + 1.8 * w_pen + 1.2 * L_seat + 0.8 * L_thumb
        loss.backward()
        opt.step()

    with torch.no_grad():
        v_l, j_l = eval_mano_left_torch(model.mano, go_var, hp_var, betas_t)
        V_cam = (s_fixed * v_l + t_var[None, :]).numpy()
        J_cam = (s_fixed * j_l + t_var[None, :]).numpy()
        V_nk = (R_neck.T @ (V_cam.T - t_neck[:, None])).T
        J_nk = (R_neck.T @ (J_cam.T - t_neck[:, None])).T
        reproj_fit = float(np.mean(np.linalg.norm(project_K(J_cam, K_neck) - kp2d, axis=1)))
        # Global orientation rotation angle delta
        R_i = roma.rotvec_to_rotmat(go_init.reshape(3)).numpy()
        R_f = roma.rotvec_to_rotmat(go_var.detach().reshape(3)).numpy()
        d_ang = float(np.degrees(np.arccos(np.clip((np.trace(R_i.T @ R_f) - 1.0) * 0.5, -1.0, 1.0))))
        # Rigid comparison baseline (using ray_sc at neck center!)
        V0_nk = (R_neck.T @ ((s_fixed * verts_raw + t_hand0 * ray_sc).T - t_neck[:, None])).T
    return V_cam, J_cam, V_nk, J_nk, V0_nk, s_fixed, reproj_fit, d_ang, v_2d_thumb


def compute_3d_finger_contacts(V_nk, clusters, wN, w12):
    """Pure 3D fingertip contact probability + corrected floor(fret_c + 0.08) + 1 fret-bay indexing."""
    out = []
    for fname, tip_j, _, _, col_bgr in FINGERS:
        vt = V_nk[clusters[fname]]
        idx_min = int(np.argmin(vt[:, 2]))
        pad_xyz = vt[idx_min]
        pad_x = float(0.65 * pad_xyz[0] + 0.35 * np.mean(vt[:, 0]))
        pad_y = float(0.65 * pad_xyz[1] + 0.35 * np.mean(vt[:, 1]))
        pad_z_mm = float(pad_xyz[2] * 1000.0)

        u = pad_x / L_SCALE
        fret_c = u_to_fret(u)
        # Corrected physical fret-bay indexing: u in [u(f-1), u(f)) -> fret_c in [f-1, f) -> fret bay f!
        fret_int = int(max(1, min(17, math.floor(fret_c + 0.08) + 1)))
        w_u = (wN + (w12 - wN) * (u / 0.5)) * L_SCALE
        str_ys = (STR_V - 0.5) * w_u
        s_near = int(np.argmin(np.abs(str_ys - pad_y)))
        dy_mm = float(abs(pad_y - str_ys[s_near]) * 1000.0)

        z_str_mm = float(neck_z_str(pad_x) * 1000.0)
        z_clear_mm = pad_z_mm - z_str_mm

        hw_mm = float(0.5 * w_u * 1000.0)
        in_board = (0.0 <= pad_x <= 0.45) and (abs(pad_y) <= hw_mm + 5.5)
        if not in_board:
            p_contact = 0.0
        else:
            p_z = math.exp(-0.5 * (max(0.0, z_clear_mm - 2.2) / 4.8) ** 2)
            if fname == "T" and s_near == 0:
                p_lat = math.exp(-0.5 * (max(0.0, dy_mm - 2.5) / 5.5) ** 2)
            else:
                p_lat = math.exp(-0.5 * (dy_mm / 4.2) ** 2)
            p_contact = p_z * p_lat

        out.append({
            "finger": fname,
            "tip_j": tip_j,
            "pad_nk": np.array([pad_x, pad_y, pad_xyz[2]]),
            "fret_c": fret_c,
            "fret_int": fret_int,
            "str_idx": s_near,
            "str_name": STR_NAMES[s_near],
            "dy_mm": dy_mm,
            "z_mm": pad_z_mm,
            "z_clear_mm": z_clear_mm,
            "p_contact": p_contact,
            "col_bgr": col_bgr,
        })
    return out


# ---------------- Fast Shaded 3D Mesh Renderer ----------------
def render_tris_painter(W, H, proj_fn, verts, faces, base_bgr=(180, 195, 225), alpha=1.0, bg_img=None):
    img = np.full((H, W, 3), (16, 18, 22), np.uint8) if bg_img is None else bg_img.copy()
    v_cam, v_2d = proj_fn(verts)
    p0, p1, p2 = v_cam[faces[:, 0]], v_cam[faces[:, 1]], v_cam[faces[:, 2]]
    tri_z = (p0[:, 2] + p1[:, 2] + p2[:, 2]) / 3.0
    nrm = np.cross(p1 - p0, p2 - p0)
    nrm = nrm / np.maximum(1e-9, np.linalg.norm(nrm, axis=1, keepdims=True))
    ldir = np.array([0.25, -0.55, -0.80]); ldir /= np.linalg.norm(ldir)
    shade = 0.38 + 0.62 * np.clip(np.abs(nrm @ ldir), 0.0, 1.0)
    order = np.argsort(-tri_z)
    layer = img.copy() if alpha < 0.99 else img
    base = np.array(base_bgr, dtype=np.float32)
    for fi in order:
        if tri_z[fi] <= 0.02:
            continue
        pts = np.round(v_2d[faces[fi]]).astype(np.int32)
        if np.any(pts[:, 0] < -W) or np.any(pts[:, 0] > 2 * W) or np.any(pts[:, 1] < -H) or np.any(pts[:, 1] > 2 * H):
            continue
        cv2.fillConvexPoly(layer, pts, np.clip(base * float(shade[fi]), 0, 255).astype(int).tolist(), cv2.LINE_AA)
    return cv2.addWeighted(layer, alpha, img, 1.0 - alpha, 0) if alpha < 0.99 else layer


def build_gibson_c_neck_mesh(x_lo=0.0, x_hi=0.42, n_x=16, n_arc=11):
    xs = np.linspace(x_lo, x_hi, n_x)
    thetas = np.linspace(0.0, math.pi, n_arc)
    verts = []
    for x in xs:
        hw = float(neck_half_width_m(x))
        for th in thetas:
            verts.append([x, hw * math.cos(th), -0.021 * math.sin(th)])
    verts = np.array(verts, dtype=np.float64)
    faces = []
    for ix in range(n_x - 1):
        b0, b1 = ix * n_arc, (ix + 1) * n_arc
        faces.append([b0 + n_arc - 1, b0, b1])
        faces.append([b0 + n_arc - 1, b1, b1 + n_arc - 1])
        for ia in range(n_arc - 1):
            faces.append([b0 + ia, b1 + ia, b1 + ia + 1])
            faces.append([b0 + ia, b1 + ia + 1, b0 + ia + 1])
    return verts, np.array(faces, dtype=np.int32)


def draw_panel1_cam_overlay(fr, V_cam, J_cam, K_neck, faces_left, contacts, bt, H_canon, tw=360, th=173):
    def proj_cam(pts):
        return pts, project_K(pts, K_neck)
    vis = render_tris_painter(960, 540, proj_cam, V_cam, faces_left, base_bgr=(210, 175, 145), alpha=0.38, bg_img=fr)
    wN, w12 = bt["wNut"], bt["w12"]
    for s in range(6):
        pa = apply_H_pts(H_canon, np.float32([pl(0.0, STR_V[s], wN, w12)]))[0]
        pb = apply_H_pts(H_canon, np.float32([pl(float(uOf(17)), STR_V[s], wN, w12)]))[0]
        cv2.line(vis, tuple(pa.astype(int)), tuple(pb.astype(int)), (255, 220, 140), 1, cv2.LINE_AA)
    _, j2d = proj_cam(J_cam)
    for c in contacts:
        pt = tuple(j2d[c["tip_j"]].astype(int))
        cv2.circle(vis, pt, 6, c["col_bgr"], -1, cv2.LINE_AA)
        cv2.circle(vis, pt, 6, (10, 10, 10), 1, cv2.LINE_AA)
        cv2.putText(vis, c["finger"], (pt[0] - 4, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (10, 10, 10), 2, cv2.LINE_AA)
    return cv2.resize(vis[95:465, 140:910], (tw, th), interpolation=cv2.INTER_AREA)


def draw_panel2_sighting_nut(V_nk, J_nk, faces_left, contacts, neck_verts, neck_faces, wN, w12, tw=320, th=173):
    """Sighting Down the Neck (det(R_v) = +1):
    Fretboard UP (+Z_nk -> -y_scr), high e1 (+Y_nk) LEFT, low E6 (-Y_nk) RIGHT."""
    hand_x = float(np.median(J_nk[:, 0]))
    eye = np.array([max(-0.18, hand_x - 0.15), 0.0, 0.015], dtype=np.float64)
    fwd = np.array([1.0, 0.0, -0.06]); fwd /= np.linalg.norm(fwd)
    down_target = np.array([0.0, 0.0, -1.0])
    right = np.cross(down_target, fwd); right /= np.linalg.norm(right)  # ≈ -Y_nk (e1 left, E6 right!)
    down = np.cross(fwd, right); down /= np.linalg.norm(down)           # ≈ -Z_nk (UP is +Z_nk!)
    R_v = np.stack([right, down, fwd], axis=0)
    assert abs(np.linalg.det(R_v) - 1.0) < 1e-6, f"Bad det(R_v)={np.linalg.det(R_v)}"
    f_v = 720.0 * (tw / 320.0)
    K_v = np.array([[f_v, 0, tw * 0.5], [0, f_v, th * 0.56], [0, 0, 1.0]])

    def proj_v(pts_nk):
        vc = (R_v @ (pts_nk - eye).T).T
        z = np.clip(vc[:, 2:3], 0.02, 5.0)
        return vc, ((K_v @ (vc / z).T).T)[:, :2]

    bg = np.full((th, tw, 3), (18, 20, 26), np.uint8)
    bg = render_tris_painter(tw, th, proj_v, neck_verts, neck_faces, base_bgr=(85, 110, 145), alpha=0.92, bg_img=bg)
    bg = render_tris_painter(tw, th, proj_v, V_nk, faces_left, base_bgr=(195, 170, 150), alpha=0.62, bg_img=bg)

    x_s0, x_s1 = max(0.0, hand_x - 0.05), min(0.42, hand_x + 0.10)
    _, s_pts0 = proj_v(np.array([[x_s0, (STR_V[s] - 0.5) * 2 * neck_half_width_m(x_s0), neck_z_str(x_s0)] for s in range(6)]))
    _, s_pts1 = proj_v(np.array([[x_s1, (STR_V[s] - 0.5) * 2 * neck_half_width_m(x_s1), neck_z_str(x_s1)] for s in range(6)]))
    for s in range(6):
        cv2.line(bg, tuple(s_pts0[s].astype(int)), tuple(s_pts1[s].astype(int)), (240, 225, 175), 1, cv2.LINE_AA)
        cv2.putText(bg, STR_NAMES[s], (int(s_pts0[s, 0]) - 7, int(s_pts0[s, 1]) + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (175, 185, 200), 1, cv2.LINE_AA)

    _, p_tips = proj_v(np.array([c["pad_nk"] for c in contacts]))
    _, p_wood = proj_v(np.array([[c["pad_nk"][0], c["pad_nk"][1], float(neck_z_str(c["pad_nk"][0]))] for c in contacts]))
    for idx_c, c in enumerate(contacts):
        pt = tuple(p_tips[idx_c].astype(int))
        pw = tuple(p_wood[idx_c].astype(int))
        cv2.line(bg, pt, pw, c["col_bgr"], 1, cv2.LINE_AA)
        cv2.circle(bg, pt, 5, c["col_bgr"], -1, cv2.LINE_AA)
        cv2.putText(bg, f"{c['finger']}:{c['z_clear_mm']:+.0f}", (pt[0] - 12, max(18, pt[1] - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.30, c["col_bgr"], 1, cv2.LINE_AA)
    return bg


def draw_panel3_topdown_tab(V_nk, J_nk, faces_left, contacts, tw=320, th=173):
    """Top-down 3D Mesh view in STANDARD TAB ORIENTATION:
    Nut LEFT (+X_nk), High e1 TOP (-Y_nk), Low E6 BOTTOM (+Y_nk)."""
    x_c = float(np.clip(np.median(J_nk[:, 0]), 0.06, 0.34))
    x_lo = max(-0.02, x_c - 0.13)
    x_hi = x_lo + 0.28

    def proj_top(pts_nk):
        vc = np.stack([pts_nk[:, 0], -pts_nk[:, 1], 0.50 - pts_nk[:, 2]], axis=1)
        px = (pts_nk[:, 0] - x_lo) / (x_hi - x_lo) * (tw - 24) + 12
        py = (-pts_nk[:, 1] / 0.065) * (65.0 * th / 173.0) + (th * 0.44)
        return vc, np.stack([px, py], axis=1)

    bg = np.full((th, tw, 3), (18, 20, 26), np.uint8)
    pts_b = np.array([
        [x_lo, +neck_half_width_m(x_lo), 0], [x_hi, +neck_half_width_m(x_hi), 0],
        [x_hi, -neck_half_width_m(x_hi), 0], [x_lo, -neck_half_width_m(x_lo), 0],
    ])
    _, b2 = proj_top(pts_b)
    cv2.fillPoly(bg, [b2.astype(np.int32)], (36, 44, 62))
    cv2.polylines(bg, [b2.astype(np.int32)], True, (150, 165, 185), 1, cv2.LINE_AA)

    for f in range(0, 18):
        xf = float(uOf(f)) * L_SCALE
        if x_lo <= xf <= x_hi:
            hw = float(neck_half_width_m(xf))
            _, f2 = proj_top(np.array([[xf, +hw, 0], [xf, -hw, 0]]))
            cv2.line(bg, tuple(f2[0].astype(int)), tuple(f2[1].astype(int)), (230,235,240) if f==0 else (120,126,134), 2 if f==0 else 1, cv2.LINE_AA)
    for s in range(6):
        _, s2 = proj_top(np.array([
            [max(0.0, x_lo), (STR_V[s] - 0.5) * 2 * neck_half_width_m(max(0.0, x_lo)), 0],
            [x_hi,           (STR_V[s] - 0.5) * 2 * neck_half_width_m(x_hi), 0],
        ]))
        cv2.line(bg, tuple(s2[0].astype(int)), tuple(s2[1].astype(int)), (180, 190, 205), 1, cv2.LINE_AA)

    bg = render_tris_painter(tw, th, proj_top, V_nk, faces_left, base_bgr=(195, 170, 150), alpha=0.68, bg_img=bg)
    _, p_tips = proj_top(np.array([c["pad_nk"] for c in contacts]))
    for idx_c, c in enumerate(contacts):
        pt = tuple(p_tips[idx_c].astype(int))
        cv2.circle(bg, pt, 5, c["col_bgr"], -1, cv2.LINE_AA)
        cv2.putText(bg, c["finger"], (pt[0] - 4, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (10, 10, 10), 2, cv2.LINE_AA)
    return bg


def draw_panel4_tab_diagram(contacts, role, bass_txt, tw=300, th=173):
    im = np.full((th, tw, 3), (18, 20, 25), np.uint8)
    fs_on = [c["fret_int"] for c in contacts if c["p_contact"] >= 0.12]
    f_lo = 0 if (not fs_on or min(fs_on) <= 3) else max(1, min(fs_on) - 1)
    f_hi = min(16, max(f_lo + 6, (max(fs_on) + 1) if fs_on else 7))
    n_f = max(1, f_hi - f_lo)

    xL, xR, yT, yB = 34, tw - 16, int(round(30 * th / 173)), th - int(round(26 * th / 173))
    cv2.rectangle(im, (xL, yT), (xR, yB), (36, 44, 60), -1)
    cv2.rectangle(im, (xL, yT), (xR, yB), (130, 145, 165), 1)
    fx = lambda fv: int(round(xL + (fv - f_lo) / n_f * (xR - xL)))
    sy = lambda s: int(round(yT + (0.08 + 0.84 * ((5 - s) / 5.0)) * (yB - yT)))  # e1 TOP -> E6 BOTTOM

    for f in range(f_lo, f_hi + 1):
        x = fx(f)
        cv2.line(im, (x, yT), (x, yB), (235, 240, 245) if f == 0 else (115, 122, 130), 3 if f == 0 else 1)
        if f > f_lo:
            xm = int(round(0.5 * (fx(f - 1) + x)))
            if f in (3, 5, 7, 9, 12, 15):
                cv2.circle(im, (xm, (yT + yB) // 2), 3, (140, 148, 160), -1, cv2.LINE_AA)
            cv2.putText(im, str(f), (xm - 5, th - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 180, 190), 1, cv2.LINE_AA)

    for s in range(6):
        y = sy(s)
        cv2.line(im, (xL, y), (xR, y), (165, 175, 190), 2 if s <= 1 else 1)
        cv2.putText(im, STR_NAMES[s][0], (12, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (175, 180, 190), 1, cv2.LINE_AA)

    for c in contacts:
        p = c["p_contact"]
        f = c["fret_int"]
        if p < 0.08 or f <= f_lo or f > f_hi:
            continue
        px = int(round(0.5 * (fx(f - 1) + fx(f))))
        py = sy(c["str_idx"])
        r = int(round(5 + 5 * p))
        ov = im.copy()
        cv2.circle(ov, (px, py), r + 3, c["col_bgr"], -1, cv2.LINE_AA)
        im = cv2.addWeighted(ov, 0.25 * p, im, 1.0 - 0.25 * p, 0)
        ov2 = im.copy()
        cv2.circle(ov2, (px, py), r, c["col_bgr"], -1, cv2.LINE_AA)
        im = cv2.addWeighted(ov2, min(0.95, 0.22 + 0.78 * p), im, max(0.05, 0.78 - 0.78 * p), 0)
        if p >= 0.25:
            cv2.putText(im, c["finger"], (px - 4, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (10, 12, 16), 2, cv2.LINE_AA)

    cv2.putText(im, f"3D CONTACT ({role.upper()})", (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 250), 1, cv2.LINE_AA)
    cv2.putText(im, f"AudBass: {bass_txt}", (142, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 210, 255), 1, cv2.LINE_AA)
    return im


def audio_bass_diagnostics(audio_path, beats):
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    y_c = y[int(57.0 * sr):int(84.7 * sr)]
    tuning = float(librosa.estimate_tuning(y=y_c, sr=sr, bins_per_octave=36))
    fmin = librosa.midi_to_hz(36) * (2.0 ** (tuning / 12.0))
    hop = 256
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=30 * 3, bins_per_octave=36))
    C_semi = np.zeros((30, C.shape[1]), dtype=np.float32)
    for m in range(30):
        C_semi[m] = np.max(C[max(0, 3 * m - 1):min(C.shape[0], 3 * m + 2)], axis=0)
    times = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=hop)

    res = {}
    for _, fi, _, t0, t1 in beats:
        idx = np.where((times >= t0 + 0.015) & (times <= min(t1, t0 + 0.16)))[0]
        spec = np.percentile(C_semi[:, idx], 75, axis=1)
        sub = spec[4:22]
        top2 = np.argsort(sub)[::-1][:2]
        res[fi] = "/".join(f"{NOTE_NAMES[(40 + m) % 12]}{((40 + m)//12)-1}" for m in top2)
    return tuning, res


def main():
    raw = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw[raw.index("["):raw.rindex("]") + 1])
    rec = recs[1]; clip = rec["hdClips"][0]; bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]

    K_neck, R_neck, _, t_neck, H_canon = calibrate_gibson_camera(clip, bt)
    neck_verts, neck_faces = build_gibson_c_neck_mesh(x_lo=0.0, x_hi=0.42)
    tuning, bass_diag = audio_bass_diagnostics(REPO + rec["audio"]["guitar"], TARGET_BEATS)
    print(f"sk1 isolated guitar tuning: {tuning*100:+.1f} cents")

    model = WiLor(
        mano_model_path=WILOR_DIR + "MANO_RIGHT_clean.pkl",
        mano_mean_path=WILOR_DIR + "mano_mean_params.npz",
        focal_length=5000, image_size=256,
    )
    model.load_state_dict(torch.load(WILOR_DIR + "wilor_final.ckpt", map_location="cpu", weights_only=False)["state_dict"], strict=False)
    model.eval()
    faces_left = model.mano.faces[:, [0, 2, 1]].copy()

    cap = cv2.VideoCapture(REPO + clip["aiSrc"].split("?")[0])
    hdata = json.load(open(REPO + "data/hands/sk1_ai.json"))
    neck_core = poly_fill_mask(H_canon, None, wN, w12, -0.04, float(uOf(20.5)), -0.13, 1.17) > 0

    rows = []
    zoom_rows = []
    frame_data = {}
    for bname, fi, role, t0, t1 in TARGET_BEATS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read(); assert ok
        hm = decode_mask(hdata["f"][fi])
        bb = hand_bbox_from_frame(fr, hm, neck_core)
        verts, kp3d, kp2d, go_r, hp_r, betas_r = run_wilor_left(model, fr, bb)
        s_hand, t_hand0 = place_mano_in_gibson_cam(kp3d, kp2d, K_neck)
        clusters = identify_tip_clusters(verts, kp3d)
        V_cam, J_cam, V_nk, J_nk, V0_nk, s_fixed, r_fit, d_ang, v2_th = fit_mano_to_3d_neck(
            model, verts, kp3d, kp2d, go_r, hp_r, betas_r,
            s_hand, t_hand0, K_neck, R_neck, t_neck, H_canon, wN, w12, clusters
        )
        contacts_init = compute_3d_finger_contacts(V0_nk, clusters, wN, w12)
        contacts = compute_3d_finger_contacts(V_nk, clusters, wN, w12)
        frame_data[fi] = (bname, role, J_nk, contacts)

        print(f"\n--- {bname} (f={fi}, {role.upper()}) | s_fit={s_fixed:.3f} | 2D_reproj={r_fit:.2f}px | d_orient={d_ang:+.1f}deg | v2d_T={v2_th:+.2f} | AudBass={bass_diag[fi]} ---", flush=True)
        for ci_f, cf in zip(contacts_init, contacts):
            print(
                f"    {cf['finger']}: RIGID({ci_f['str_name']} f{ci_f['fret_int']:2d} z={ci_f['z_clear_mm']:+5.1f}mm) -> "
                f"FITTED({cf['str_name']} fret={cf['fret_c']:4.1f}->f{cf['fret_int']:2d} dy={cf['dy_mm']:4.1f}mm z={cf['z_clear_mm']:+5.1f}mm P_3D={int(round(cf['p_contact']*100)):3d}%)",
                flush=True,
            )

        def hdr(im, txt, col):
            out = im.copy()
            cv2.putText(out, txt, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, txt, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)
            return out

        p1 = draw_panel1_cam_overlay(fr, V_cam, J_cam, K_neck, faces_left, contacts, bt, H_canon)
        p2 = draw_panel2_sighting_nut(V_nk, J_nk, faces_left, contacts, neck_verts, neck_faces, wN, w12)
        p3 = draw_panel3_topdown_tab(V_nk, J_nk, faces_left, contacts)
        p4 = draw_panel4_tab_diagram(contacts, role, bass_diag[fi])
        rows.append(np.hstack([
            hdr(p1, f"{bname} (f={fi}) Fitted 3D Mesh", (0, 255, 255)),
            hdr(p2, "Sighting Nut->Body (Fret Up | e1 L)", (130, 240, 255)),
            hdr(p3, "Top-Down Tab (Nut L | e1 Top)", (140, 255, 160)),
            p4,
        ]))

        if fi in (279, 283):
            z1 = draw_panel1_cam_overlay(fr, V_cam, J_cam, K_neck, faces_left, contacts, bt, H_canon, tw=540, th=260)
            z2 = draw_panel2_sighting_nut(V_nk, J_nk, faces_left, contacts, neck_verts, neck_faces, wN, w12, tw=480, th=260)
            z3 = draw_panel3_topdown_tab(V_nk, J_nk, faces_left, contacts, tw=480, th=260)
            z4 = draw_panel4_tab_diagram(contacts, role, bass_diag[fi], tw=450, th=260)
            zoom_rows.append(np.hstack([
                hdr(z1, f"{bname} (f={fi}) Fitted 3D Overlay", (0, 255, 255)),
                hdr(z2, "Sighting Down Neck (e1 L .. E6 R)", (130, 240, 255)),
                hdr(z3, "Top-Down Tab (Nut L | e1 Top)", (140, 255, 160)),
                z4,
            ]))
    cap.release()

    print("\n=== BOOM -> CHIK 3D HAND / THUMB DISPLACEMENT (FITTED) ===")
    for ptitle, fi_b, fi_c in [("Pair 1 M26 4->4&", 279, 283), ("Pair 2 M27 3->3&", 312, 322)]:
        _, _, Jb, _ = frame_data[fi_b]
        _, _, Jc, _ = frame_data[fi_c]
        dw = float(np.linalg.norm(Jc[0] - Jb[0]) * 1000.0)
        d_tips = {fn: round(float(np.linalg.norm(Jc[tj] - Jb[tj]) * 1000.0), 1) for fn, tj, _, _, _ in FINGERS}
        print(f"  {ptitle} (f={fi_b}->f={fi_c}): wrist={dw:.1f}mm | tips(mm)={d_tips}")

    out_p = f"{ART}/sk1_3d_wilor_poc.jpg"
    cv2.imwrite(out_p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
    out_z = f"{ART}/sk1_3d_wilor_zoom.jpg"
    cv2.imwrite(out_z, np.vstack(zoom_rows), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print("\nSaved", out_p, "and", out_z, flush=True)


if __name__ == "__main__":
    main()
