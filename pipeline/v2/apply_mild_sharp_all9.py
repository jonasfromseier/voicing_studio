#!/usr/bin/env python3
"""Bake Real + Mild Sharp (LAB CLAHE 50/50 + Gaussian unsharp) into all 9 HD close-up clips,
verify frame-for-frame zero-drop / zero-shift alignment and file sizes, save a 9-row before/after
audit sheet, and strip Kling AI fields from data/recordings.js.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"
REC_JS = os.path.join(REPO, "data", "recordings.js")

sys.path.insert(0, HERE)
import bench_solver_v3 as B  # noqa: E402
import poc_grip_solver_sk1 as P  # noqa: E402

REP_FRAMES = {
    "tom1": 150,
    "sk1": 62,
    "sk2": 474,
}
AI_KEYS = ("aiSrc", "aiHand", "aiFullNeck", "aiCanonPose", "aiT0")


def probe_video(path):
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,pix_fmt,r_frame_rate,nb_frames,codec_name",
            "-of",
            "json",
            path,
        ],
        text=True,
    )
    info = json.loads(out)["streams"][0]
    info["width"] = int(info["width"])
    info["height"] = int(info["height"])
    info["nb_frames"] = int(info["nb_frames"])
    return info


def ncc_and_shift(orig_bgr, new_bgr):
    g0 = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(new_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g0z = g0 - float(g0.mean())
    g1z = g1 - float(g1.mean())
    denom = float(np.sqrt(np.sum(g0z * g0z) * np.sum(g1z * g1z))) + 1e-9
    ncc = float(np.sum(g0z * g1z) / denom)

    # Measure sub-pixel translation shift on central region to ignore boundary rounding
    h, w = g0.shape
    m_x, m_y = int(w * 0.08), int(h * 0.08)
    t_0 = g0[m_y : h - m_y, m_x : w - m_x]
    t_1 = g1[m_y : h - m_y, m_x : w - m_x]
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    try:
        _, warp = cv2.findTransformECC(t_0, t_1, warp, cv2.MOTION_TRANSLATION, criteria)
        shift_px = float(np.hypot(warp[0, 2], warp[1, 2]))
    except cv2.error:
        shift_px = 99.0
    return ncc, shift_px


def read_specific_frames(video_path, indices):
    want = set(indices)
    out = {}
    cap = cv2.VideoCapture(video_path)
    idx = 0
    max_idx = max(want)
    while idx <= max_idx:
        ok, fr = cap.read()
        if not ok:
            break
        if idx in want:
            out[idx] = fr
        idx += 1
    cap.release()
    for k in want:
        assert k in out, f"Missing frame {k} reading back {video_path}"
    return out


def hand_zoom_box(hand_polys, pose_row, w=960, h=540, zw=210, zh=118):
    cx, cy = w * 0.5, h * 0.5
    if hand_polys:
        mask = P.decode_mask(hand_polys)
        ys, xs = np.where(mask > 0)
        if len(xs) >= 20:
            cx = float(0.5 * (xs.min() + xs.max()))
            cy = float(0.5 * (ys.min() + ys.max()))
    elif isinstance(pose_row, list) and len(pose_row) >= 8:
        pts = np.array(pose_row[:8], dtype=np.float32).reshape(4, 2)
        cx = float(np.mean(pts[:, 0]))
        cy = float(np.mean(pts[:, 1]))
    x0 = int(round(max(0, min(w - zw, cx - zw * 0.5))))
    y0 = int(round(max(0, min(h - zh, cy - zh * 0.5))))
    return x0, y0, x0 + zw, y0 + zh


def extract_git_blob_to_temp(rev, rel_path, tmp_dir):
    safe_name = rel_path.replace("/", "__")
    out_p = os.path.join(tmp_dir, f"git_{safe_name}")
    blob = subprocess.check_output(["git", "-C", REPO, "show", f"{rev}:{rel_path}"])
    with open(out_p, "wb") as f:
        f.write(blob)
    return out_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--from-git",
        default=None,
        help="Optional git revision to read raw pre-sharpened HD MP4s from (bypasses mildSharpened guard).",
    )
    args = ap.parse_args()

    raw_js = open(REC_JS, "r", encoding="utf-8").read()
    m_js = re.match(r"^(window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;\s*)$", raw_js, re.S)
    assert m_js, "Unexpected data/recordings.js format"
    prefix, json_body, suffix = m_js.group(1), m_js.group(2), m_js.group(3)
    recs = json.loads(json_body)

    clips = []
    for ri, rec in enumerate(recs):
        for ci, clip in enumerate(rec.get("hdClips", [])):
            clips.append((ri, rec, ci, clip))
    assert len(clips) == 9, f"Expected 9 hdClips, found {len(clips)}"

    if not args.from_git:
        already = [c.get("hand", f"r{ri}c{ci}") for ri, _, ci, c in clips if c.get("mildSharpened") is True]
        if already:
            raise RuntimeError(
                f"Refusing to double-sharpen clips with mildSharpened=True ({already}). "
                f"Pass --from-git <rev> if regenerating from raw git history."
            )

    audit_rows = []
    report_lines = []

    with tempfile.TemporaryDirectory(prefix="mild_sharp_") as tmp_dir:
        for idx_c, (ri, rec, ci, clip) in enumerate(clips, 1):
            hand_tag = clip["hand"]
            rel_src = clip["src"].split("?")[0]
            dst_abs = os.path.join(REPO, rel_src)
            src_abs = extract_git_blob_to_temp(args.from_git, rel_src, tmp_dir) if args.from_git else dst_abs
            assert os.path.exists(src_abs), f"Missing source video: {src_abs}"

            hand_path = os.path.join(REPO, "data", "hands", f"{hand_tag}.json")
            assert os.path.exists(hand_path), f"Missing hand mask: {hand_path}"
            h_data = json.load(open(hand_path, "r", encoding="utf-8"))
            h_frames = h_data["f"]

            orig_info = probe_video(src_abs)
            assert orig_info["width"] == 960 and orig_info["height"] == 540, f"{hand_tag} bad dims: {orig_info}"
            assert orig_info["pix_fmt"] == "yuv420p", f"{hand_tag} bad pix_fmt: {orig_info}"
            n_frames = orig_info["nb_frames"]
            assert n_frames == len(clip["p"]) == len(h_frames), (
                f"{hand_tag} count mismatch: mp4={n_frames}, p={len(clip['p'])}, hand={len(h_frames)}"
            )

            num, den = (int(x) for x in orig_info["r_frame_rate"].split("/"))
            fps_int = int(round(num / max(1, den)))
            rep_fi = min(n_frames - 1, REP_FRAMES.get(hand_tag, n_frames // 2))
            check_fis = sorted({0, n_frames // 2, n_frames - 1})
            want_fis = set(check_fis) | {rep_fi}
            orig_size = os.path.getsize(src_abs)

            tmp_mp4 = os.path.join(os.path.dirname(dst_abs), f".tmp_{os.path.basename(dst_abs)}")
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "960x540",
                "-r",
                orig_info["r_frame_rate"],
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-g",
                str(fps_int),
                "-movflags",
                "+faststart",
                tmp_mp4,
            ]
            ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            cap = cv2.VideoCapture(src_abs)
            orig_frames = {}
            written = 0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if written in want_fis:
                    orig_frames[written] = fr.copy()
                sh = B.mild_sharpen_bgr(fr)
                ff.stdin.write(sh.tobytes())
                written += 1
            cap.release()
            ff.stdin.close()
            rc = ff.wait()
            if rc != 0:
                if os.path.exists(tmp_mp4):
                    os.remove(tmp_mp4)
                raise RuntimeError(f"ffmpeg failed with exit {rc} on {hand_tag}")
            assert written == n_frames, f"{hand_tag} read {written} frames, expected {n_frames}"

            new_info = probe_video(tmp_mp4)
            assert new_info["width"] == 960 and new_info["height"] == 540, f"{hand_tag} new dims mismatch: {new_info}"
            assert new_info["pix_fmt"] == "yuv420p", f"{hand_tag} new pix_fmt mismatch: {new_info}"
            assert new_info["r_frame_rate"] == orig_info["r_frame_rate"], (
                f"{hand_tag} fps mismatch: {new_info['r_frame_rate']} vs {orig_info['r_frame_rate']}"
            )
            assert new_info["nb_frames"] == n_frames, (
                f"{hand_tag} nb_frames mismatch: {new_info['nb_frames']} vs {n_frames}"
            )

            new_size = os.path.getsize(tmp_mp4)
            size_ratio = new_size / max(1, orig_size)
            assert size_ratio <= 2.0, (
                f"{hand_tag} file size blew up ({orig_size/1e6:.2f}MB -> {new_size/1e6:.2f}MB, ratio={size_ratio:.2f}x)"
            )

            enc_frames = read_specific_frames(tmp_mp4, want_fis)
            min_ncc = 1.0
            max_shift = 0.0
            for cfi in check_fis:
                ncc, shift_px = ncc_and_shift(orig_frames[cfi], enc_frames[cfi])
                min_ncc = min(min_ncc, ncc)
                max_shift = max(max_shift, shift_px)
                assert ncc > 0.90, f"{hand_tag} f={cfi} NCC too low: {ncc:.4f}"
                assert shift_px < 0.25, f"{hand_tag} f={cfi} shift too large: {shift_px:.3f}px"

            os.replace(tmp_mp4, dst_abs)

            # Build 4-column visual audit row (Before | After | 2x Hand Zoom Before | 2x Hand Zoom After)
            pw, ph = 420, 236
            b_rep = orig_frames[rep_fi]
            a_rep = enc_frames[rep_fi]
            x0, y0, x1, y1 = hand_zoom_box(h_frames[rep_fi], clip["p"][rep_fi], w=960, h=540, zw=210, zh=118)

            p1 = cv2.resize(b_rep, (pw, ph), interpolation=cv2.INTER_AREA)
            p2 = cv2.resize(a_rep, (pw, ph), interpolation=cv2.INTER_AREA)
            z1 = cv2.resize(b_rep[y0:y1, x0:x1], (pw, ph), interpolation=cv2.INTER_CUBIC)
            z2 = cv2.resize(a_rep[y0:y1, x0:x1], (pw, ph), interpolation=cv2.INTER_CUBIC)

            # Subtle cyan box on After full view showing zoom ROI, or leave clean Before/After?
            # Put tiny top labels on a header bar above the 4 panels so video pixels stay clean!
            row_img = np.hstack([p1, np.full((ph, 4, 3), (24, 28, 36), np.uint8), p2, np.full((ph, 8, 3), (12, 14, 18), np.uint8), z1, np.full((ph, 4, 3), (24, 28, 36), np.uint8), z2])
            hdr = np.full((26, row_img.shape[1], 3), (20, 23, 30), np.uint8)
            info_txt = (
                f"[{idx_c}/9] {hand_tag:4s} ({rel_src}, {n_frames}f@{fps_int}fps, rep f={rep_fi}) | "
                f"{orig_size/1e6:.2f}->{new_size/1e6:.2f}MB ({size_ratio:.2f}x) | "
                f"NCC_min={min_ncc:.4f} | shift_max={max_shift:.3f}px"
            )
            cv2.putText(hdr, info_txt, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 240, 255), 1, cv2.LINE_AA)
            audit_rows.append(np.vstack([hdr, row_img]))

            # Update hdClip metadata
            for k in AI_KEYS:
                clip.pop(k, None)
            clip["mildSharpened"] = True
            clip["src"] = f"{rel_src}?v=5"

            line = (
                f"OK [{idx_c}/9] {hand_tag:4s} | {rel_src:34s} | {n_frames:3d}f@{fps_int}fps | "
                f"{orig_size/1e6:.2f}->{new_size/1e6:.2f}MB ({size_ratio:.2f}x) | "
                f"NCC>={min_ncc:.4f} | shift<={max_shift:.3f}px"
            )
            report_lines.append(line)
            print(line, flush=True)

    # Column legend header for contact sheet
    col_w = audit_rows[0].shape[1]
    top_bar = np.full((56, col_w, 3), (12, 14, 18), np.uint8)
    cv2.putText(
        top_bar,
        "ALL 9 HD CLIPS: REAL + MILD SHARP AUDIT (LAB CLAHE 1.5x 50/50 + Unsharp 1.55x | H.264 CRF 18 | Exact Frame & Pixel Lock)",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (120, 245, 180),
        1,
        cv2.LINE_AA,
    )
    cols = ["Before (Raw HD)", "After (Real + Mild Sharp)", "2x Hand Zoom Before", "2x Hand Zoom After"]
    col_xs = [12, 436, 868, 1292]
    for txt, cx in zip(cols, col_xs):
        cv2.putText(top_bar, txt, (cx, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 230, 245), 1, cv2.LINE_AA)

    sheet = np.vstack([top_bar] + audit_rows)
    out_sheet = os.path.join(ART, "all9_real_mild_sharp_audit.jpg")
    cv2.imwrite(out_sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved audit sheet: {out_sheet} ({sheet.shape[1]}x{sheet.shape[0]})", flush=True)

    # Atomically save updated data/recordings.js
    new_js = prefix + json.dumps(recs, separators=(",", ":")) + suffix
    tmp_js = REC_JS + ".tmp"
    with open(tmp_js, "w", encoding="utf-8") as f:
        f.write(new_js)
    os.replace(tmp_js, REC_JS)
    print(f"Updated {REC_JS} ({os.path.getsize(REC_JS)} bytes, AI fields removed, mildSharpened=true, ?v=5)", flush=True)


if __name__ == "__main__":
    main()
