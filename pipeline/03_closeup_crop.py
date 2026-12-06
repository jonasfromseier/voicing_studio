#!/usr/bin/env python3
"""
Step 3: Close-Up Cropping & Fretting-Hand Geometry Extraction
Scans ./frames/ using OpenCV + MediaPipe HandLandmarker to identify frames where
Peerie Willie Johnson's fretting hand on the guitar neck is clearly visible.
- Detects left (fretting) hand landmarks and checks alignment with guitar neck edges.
- Measures focus/sharpness (Laplacian variance) to flag motion blur or out-of-focus frames.
- Estimates hand geometry cues:
    * thumb_over_neck (signature thumb-over-the-top 6th-string bass grip)
    * finger_span_norm (normalized index-to-pinky spread along the fretboard)
    * active_fingers (count of curled/engaged fretting fingers)
    * neck_zone_hint (approximate fret zone when neck framing permits)
- Crops tightly around the fretboard + fretting hand and saves into ./crops/
  with timestamps embedded in the filename (e.g., crop_00m14.50s_frame_0030.jpg).
- Writes data/frame_analysis.json.
"""

import argparse
import json
import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def fmt_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}m{s:05.2f}s"


def ensure_hand_model(model_path: Path) -> Path:
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[step3] Downloading MediaPipe hand_landmarker.task to {model_path}...", flush=True)
    urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
    return model_path


def detect_neck_lines_near_box(
    img_bgr: np.ndarray,
    box: tuple[int, int, int, int],
) -> dict:
    """
    Detect straight parallel-ish edge lines (guitar neck/fretboard edges) in an expanded
    region around the detected hand bounding box using OpenCV Canny + Probabilistic Hough.
    """
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    rx1 = max(0, int(x1 - bw * 1.1))
    rx2 = min(w, int(x2 + bw * 1.1))
    ry1 = max(0, int(y1 - bh * 0.6))
    ry2 = min(h, int(y2 + bh * 0.6))

    roi = img_bgr[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return {"neck_detected": False, "angle_deg": None, "line_count": 0, "neck_score": 0.0}

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 135)

    min_len = max(25, int(min(roi.shape[0], roi.shape[1]) * 0.28))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=28, minLineLength=min_len, maxLineGap=14)
    if lines is None:
        return {"neck_detected": False, "angle_deg": None, "line_count": 0, "neck_score": 0.0}

    # Guitar neck for right-handed player facing camera slopes UP-RIGHT (-38° to -8° in image coords)
    # Violin/fiddle neck slopes DOWN-RIGHT (+4° to +35°).
    guitar_angles = []
    guitar_lengths = []
    fiddle_lengths = []
    for line in np.reshape(lines, (-1, 4)):
        lx1, ly1, lx2, ly2 = line
        # Normalize left-to-right direction so angle is unambiguous in [-90, +90]
        if lx2 < lx1:
            lx1, ly1, lx2, ly2 = lx2, ly2, lx1, ly1
        dx = lx2 - lx1
        dy = ly2 - ly1
        length = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(dy, dx))
        if length < min_len:
            continue
        if -42.0 <= angle <= -2.0:
            guitar_angles.append(angle)
            guitar_lengths.append(length)
        elif 4.0 <= angle <= 38.0:
            fiddle_lengths.append(length)

    if not guitar_angles:
        return {
            "neck_detected": False,
            "is_fiddle_angle": bool(sum(fiddle_lengths) > roi.shape[1] * 0.6),
            "angle_deg": None,
            "line_count": 0,
            "neck_score": 0.0,
        }

    # Dominant guitar neck angle cluster
    median_angle = float(np.median(guitar_angles))
    aligned = [l for a, l in zip(guitar_angles, guitar_lengths) if abs(a - median_angle) <= 8.0]
    guitar_sum = sum(aligned)
    fiddle_sum = sum(fiddle_lengths)
    is_fiddle = fiddle_sum > guitar_sum * 1.15
    neck_score = 0.0 if is_fiddle else min(1.0, (len(aligned) / 4.0) * 0.55 + (guitar_sum / (roi.shape[1] * 2.0)) * 0.45)

    return {
        "neck_detected": (not is_fiddle) and len(aligned) >= 2 and neck_score >= 0.35,
        "is_fiddle_angle": is_fiddle,
        "angle_deg": round(median_angle, 1),
        "line_count": len(aligned),
        "neck_score": round(float(neck_score), 3),
    }


def analyze_hand_geometry(
    landmarks: list,
    img_w: int,
    img_h: int,
    neck_angle_deg: float | None,
) -> dict:
    """
    Extract guitar-specific fretting geometry from 21 MediaPipe hand landmarks:
      0: wrist, 4: thumb_tip, 5: index_mcp, 8: index_tip,
      9: middle_mcp, 12: middle_tip, 13: ring_mcp, 16: ring_tip,
      17: pinky_mcp, 20: pinky_tip.
    """
    pts = np.array([[lm.x * img_w, lm.y * img_h, lm.z] for lm in landmarks], dtype=np.float64)
    wrist = pts[0, :2]
    thumb_tip = pts[4, :2]
    index_mcp = pts[5, :2]
    index_tip = pts[8, :2]
    middle_mcp = pts[9, :2]
    middle_tip = pts[12, :2]
    ring_mcp = pts[13, :2]
    ring_tip = pts[16, :2]
    pinky_mcp = pts[17, :2]
    pinky_tip = pts[20, :2]

    palm_scale = float(np.linalg.norm(middle_mcp - wrist)) + 1e-6

    # Thumb-over-the-top indicator:
    # In image coordinates (y increases downward), a thumb hooked over the top edge of
    # the fretboard places thumb_tip ABOVE (smaller y than) the finger MCP line / index tip
    # and close horizontally to the index/middle knuckle cluster.
    mcp_top_y = float(min(index_mcp[1], middle_mcp[1]))
    fingertips_y = float(np.mean([index_tip[1], middle_tip[1], ring_tip[1]]))
    thumb_above_mcp = (mcp_top_y - thumb_tip[1]) / palm_scale
    thumb_above_tips = (fingertips_y - thumb_tip[1]) / palm_scale
    thumb_horiz_dist = abs(thumb_tip[0] - index_mcp[0]) / palm_scale
    thumb_over_neck = bool(thumb_above_mcp > 0.18 and thumb_horiz_dist < 1.15)
    thumb_over_score = float(np.clip(0.55 * thumb_above_mcp + 0.45 * thumb_above_tips, 0.0, 1.0))

    # Finger span along the neck axis (index tip to pinky tip normalized by palm scale)
    angle_rad = math.radians(neck_angle_deg or 0.0)
    axis = np.array([math.cos(angle_rad), math.sin(angle_rad)])
    span_vec = pinky_tip - index_tip
    span_along_neck = abs(float(np.dot(span_vec, axis))) / palm_scale
    span_euclid = float(np.linalg.norm(span_vec)) / palm_scale

    # Finger curl / engagement heuristic: tip closer to MCP than extended length -> fretting
    engaged = []
    for name, mcp_i, pip_i, tip_i in [
        ("index", 5, 6, 8),
        ("middle", 9, 10, 12),
        ("ring", 13, 14, 16),
        ("pinky", 17, 18, 20),
    ]:
        v1 = pts[pip_i, :2] - pts[mcp_i, :2]
        v2 = pts[tip_i, :2] - pts[pip_i, :2]
        n1 = float(np.linalg.norm(v1)) + 1e-6
        n2 = float(np.linalg.norm(v2)) + 1e-6
        cos_ang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        # Curled/arched fretting finger has angle > ~25° (cos < 0.90) or tip above/near fretboard
        is_curled = cos_ang < 0.92
        if is_curled:
            engaged.append(name)

    # Approximate fret zone hint from horizontal position in close-up framing (very conservative!)
    # Only a soft prior; Step 4 requires strong audio+visual agreement before verifying.
    cx_norm = float(np.mean(pts[:, 0]) / max(1, img_w))
    hand_width_ratio = float((np.max(pts[:, 0]) - np.min(pts[:, 0])) / max(1, img_w))

    return {
        "palm_scale_px": round(palm_scale, 1),
        "hand_width_ratio": round(hand_width_ratio, 3),
        "hand_center_norm": [round(cx_norm, 3), round(float(np.mean(pts[:, 1]) / max(1, img_h)), 3)],
        "thumb_over_neck": thumb_over_neck,
        "thumb_over_score": round(thumb_over_score, 3),
        "finger_span_along_neck": round(span_along_neck, 3),
        "finger_span_euclid": round(span_euclid, 3),
        "engaged_fingers": engaged,
        "engaged_finger_count": len(engaged),
    }


def compute_sharpness(img_bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    roi = img_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def make_fretboard_crop_box(
    hand_box: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    neck_angle_deg: float | None,
) -> tuple[int, int, int, int]:
    """
    Expand the detected fretting-hand bounding box tightly along the fretboard axis
    (more horizontal padding to include adjacent frets/nut cues, tighter vertical padding).
    Target a clean 16:10-ish close-up crop.
    """
    x1, y1, x2, y2 = hand_box
    bw = max(24, x2 - x1)
    bh = max(24, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    # Wide enough to show the fretting hand + 2-3 frets either side
    crop_w = max(int(bw * 2.5), int(img_w * 0.30))
    crop_h = max(int(bh * 1.9), int(crop_w * 0.62))
    crop_w = min(crop_w, img_w)
    crop_h = min(crop_h, img_h)

    nx1 = int(round(cx - crop_w / 2))
    ny1 = int(round(cy - crop_h / 2))
    nx1 = max(0, min(img_w - crop_w, nx1))
    ny1 = max(0, min(img_h - crop_h, ny1))
    return (nx1, ny1, nx1 + crop_w, ny1 + crop_h)


def build_detector(model_path: Path):
    """Initialize MediaPipe Tasks HandLandmarker (1.3+) or legacy solutions.hands."""
    if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
        ensure_hand_model(model_path)
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        return ("tasks", HandLandmarker.create_from_options(options))

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        hands = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.35,
        )
        return ("legacy", hands)

    raise RuntimeError("No supported MediaPipe Hands API found.")


def detect_hands(detector_tuple, img_rgb: np.ndarray) -> list[dict]:
    mode, detector = detector_tuple
    results_out = []
    if mode == "tasks":
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        res = detector.detect(mp_image)
        for idx, lms in enumerate(res.hand_landmarks):
            handed = "Unknown"
            score = 0.5
            if idx < len(res.handedness) and res.handedness[idx]:
                handed = res.handedness[idx][0].category_name
                score = float(res.handedness[idx][0].score)
            results_out.append({"landmarks": lms, "handedness": handed, "score": score})
    else:
        res = detector.process(img_rgb)
        if res.multi_hand_landmarks:
            for idx, hand_lms in enumerate(res.multi_hand_landmarks):
                handed = "Unknown"
                score = 0.5
                if res.multi_handedness and idx < len(res.multi_handedness):
                    c = res.multi_handedness[idx].classification[0]
                    handed = c.label
                    score = float(c.score)
                results_out.append({"landmarks": hand_lms.landmark, "handedness": handed, "score": score})
    return results_out


def find_fretting_hand_in_image(
    detector,
    img_bgr: np.ndarray,
    is_zoom_roi: bool = False,
) -> dict | None:
    """Detect Peerie Willie's fretting hand in img_bgr (full frame or zoomed guitar-neck ROI)."""
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    hands = detect_hands(detector, img_rgb)

    best_candidate = None
    best_rank = -1.0

    for hand in hands:
        lms = hand["landmarks"]
        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        hx1 = max(0, int(min(xs)))
        hy1 = max(0, int(min(ys)))
        hx2 = min(w, int(max(xs)))
        hy2 = min(h, int(max(ys)))
        if hx2 <= hx1 + 4 or hy2 <= hy1 + 4:
            continue

        neck_info = detect_neck_lines_near_box(img_bgr, (hx1, hy1, hx2, hy2))
        geom = analyze_hand_geometry(lms, w, h, neck_info["angle_deg"])
        sharpness = compute_sharpness(img_bgr, (hx1, hy1, hx2, hy2))

        wrist_y = lms[0].y * h
        mid_mcp_y = lms[9].y * h
        under_neck_ratio = (wrist_y - mid_mcp_y) / max(1.0, geom["palm_scale_px"])
        is_fretting_posture = under_neck_ratio > (0.12 if is_zoom_roi else 0.20)

        rx1 = max(0, hx1 - int(0.6 * (hx2 - hx1)))
        rx2 = min(w, hx2 + int(0.6 * (hx2 - hx1)))
        ry1 = max(0, hy1 - int(0.4 * (hy2 - hy1)))
        ry2 = min(h, hy2 + int(0.6 * (hy2 - hy1)))
        roi_bgr = img_bgr[ry1:ry2, rx1:rx2]
        b_ch = roi_bgr[:, :, 0].astype(np.int16)
        g_ch = roi_bgr[:, :, 1].astype(np.int16)
        r_ch = roi_bgr[:, :, 2].astype(np.int16)
        pink_mask = (r_ch > 175) & ((b_ch - g_ch) > 6) & ((r_ch - g_ch) > 25)
        pink_ratio = float(np.mean(pink_mask)) if roi_bgr.size > 0 else 0.0

        cx_norm = geom["hand_center_norm"][0]
        if neck_info.get("is_fiddle_angle") or pink_ratio > 0.08:
            continue
        if not is_fretting_posture:
            continue
        if not neck_info["neck_detected"]:
            continue
        if not is_zoom_roi:
            if hand["handedness"] == "Right" and cx_norm < 0.55:
                continue
            if cx_norm < 0.42 and geom["hand_width_ratio"] < 0.16:
                continue

        rank = (
            0.35 * neck_info["neck_score"]
            + 0.30 * hand["score"]
            + 0.20 * min(1.0, geom["hand_width_ratio"] / 0.16)
            + 0.15 * cx_norm
        )
        if rank > best_rank:
            best_rank = rank
            best_candidate = {
                "hand": hand,
                "box": (hx1, hy1, hx2, hy2),
                "neck": neck_info,
                "geom": geom,
                "sharpness": sharpness,
                "under_neck_ratio": round(float(under_neck_ratio), 3),
                "from_zoom_roi": is_zoom_roi,
            }

    return best_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan frames and crop fretting-hand fretboard close-ups.")
    parser.add_argument("--root", default=".", help="Workspace root directory")
    parser.add_argument("--frames-dir", default="frames", help="Relative directory containing extracted frames")
    parser.add_argument("--fps", type=float, default=None, help="Override frame rate when scanning custom frames-dir")
    parser.add_argument("--clip-offset", type=float, default=0.0, help="Start offset in seconds of frame_0001")
    parser.add_argument("--source-offset", type=float, default=314.0, help="Original YouTube start offset in seconds")
    parser.add_argument("--zoom-roi", default=None, help="Optional fallback zoomed guitar-neck ROI 'x1,y1,x2,y2' for HD two-shots")
    parser.add_argument("--blur-threshold", type=float, default=45.0, help="Min Laplacian variance for sharp close-up")
    parser.add_argument("--min-hand-width-ratio", type=float, default=0.055, help="Min hand width relative to frame width")
    parser.add_argument("--force", action="store_true", help="Re-generate all crops")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    frames_dir = root / args.frames_dir
    crops_dir = root / "crops"
    data_dir = root / "data"
    model_path = root / "models" / "hand_landmarker.task"
    crops_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    zoom_roi = None
    if args.zoom_roi:
        zoom_roi = tuple(int(v) for v in args.zoom_roi.split(","))

    meta_path = data_dir / "media_meta.json"
    if args.fps is not None:
        frame_records = [
            {
                "frame_num": i + 1,
                "filename": fp.name,
                "path": f"{args.frames_dir}/{fp.name}",
                "clip_time": round(args.clip_offset + i / args.fps, 3),
                "source_time": round(args.source_offset + args.clip_offset + i / args.fps, 3),
            }
            for i, fp in enumerate(sorted(frames_dir.glob("frame_*.jpg")))
        ]
    elif meta_path.exists():
        meta = json.loads(meta_path.read_text())
        frame_records = meta.get("frames", [])
    else:
        fps = 2.0
        frame_records = [
            {
                "frame_num": i + 1,
                "filename": fp.name,
                "path": f"{args.frames_dir}/{fp.name}",
                "clip_time": round(args.clip_offset + i / fps, 3),
                "source_time": round(args.source_offset + args.clip_offset + i / fps, 3),
            }
            for i, fp in enumerate(sorted(frames_dir.glob("frame_*.jpg")))
        ]

    if not frame_records:
        raise FileNotFoundError(f"No frames found in {frames_dir}. Run pipeline/01_extract_media.py first.")

    if args.force:
        for old in crops_dir.glob("crop_*.jpg"):
            old.unlink()

    detector = build_detector(model_path)
    print(f"[step3] Scanning {len(frame_records)} frames from {args.frames_dir} using MediaPipe ({detector[0]}) + OpenCV...", flush=True)

    analyzed = []
    counts = {"clear_closeup": 0, "blurry": 0, "partial_hand": 0, "cutaway_no_hand": 0}

    for rec in frame_records:
        fp = root / rec["path"]
        img_bgr = cv2.imread(str(fp))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]

        # Pass 1: Full-frame detection (captures close-ups & macro shots)
        best_candidate = find_fretting_hand_in_image(detector, img_bgr, is_zoom_roi=False)
        crop_source_img = img_bgr
        src_w, src_h = w, h

        # Pass 2: Zoomed HD two-shot guitar-neck ROI fallback (e.g., 720p Tom Anderson two-shot)
        if best_candidate is None and zoom_roi is not None:
            zx1, zy1, zx2, zy2 = zoom_roi
            zx1, zy1 = max(0, zx1), max(0, zy1)
            zx2, zy2 = min(w, zx2), min(h, zy2)
            roi_img = img_bgr[zy1:zy2, zx1:zx2]
            if roi_img.size > 0:
                # Upscale 1.6x so MediaPipe reliably extracts all 21 landmarks on the 720p two-shot
                scale = 1.6
                up_roi = cv2.resize(roi_img, (int(roi_img.shape[1] * scale), int(roi_img.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
                cand = find_fretting_hand_in_image(detector, up_roi, is_zoom_roi=True)
                if cand is not None:
                    best_candidate = cand
                    crop_source_img = up_roi
                    src_h, src_w = up_roi.shape[:2]

        clip_t = float(rec["clip_time"])
        source_t = float(rec["source_time"])

        if best_candidate is None:
            counts["cutaway_no_hand"] += 1
            analyzed.append({
                "frame_num": rec["frame_num"],
                "filename": rec["filename"],
                "frame_path": rec["path"],
                "clip_time": clip_t,
                "source_time": source_t,
                "visibility_status": "cutaway_no_hand",
                "crop_path": None,
                "sharpness": 0.0,
                "hand_confidence": 0.0,
                "neck": {"neck_detected": False, "angle_deg": None, "line_count": 0, "neck_score": 0.0},
                "geometry": None,
            })
            continue

        sharpness = best_candidate["sharpness"]
        geom = best_candidate["geom"]
        neck = best_candidate["neck"]
        hand_conf = float(best_candidate["hand"]["score"])

        if best_candidate.get("from_zoom_roi"):
            # Tight fretboard crop centered around the hand inside the zoomed ROI
            crop_box = make_fretboard_crop_box(best_candidate["box"], src_w, src_h, neck["angle_deg"])
        else:
            crop_box = make_fretboard_crop_box(best_candidate["box"], src_w, src_h, neck["angle_deg"])

        # Determine visibility status conservatively (no hallucination!)
        min_sharp = args.blur_threshold * (0.65 if best_candidate.get("from_zoom_roi") else 1.0)
        if sharpness < min_sharp:
            vis_status = "blurry"
        elif geom["hand_width_ratio"] < args.min_hand_width_ratio or hand_conf < 0.48:
            vis_status = "partial_hand"
        else:
            vis_status = "clear_closeup"

        counts[vis_status] += 1

        cx1, cy1, cx2, cy2 = crop_box
        crop_img = crop_source_img[cy1:cy2, cx1:cx2]
        # Cap crop width to 440px for crisp mobile rendering & compact size
        ch, cw = crop_img.shape[:2]
        if cw > 440:
            crop_img = cv2.resize(crop_img, (440, int(ch * 440 / cw)), interpolation=cv2.INTER_AREA)
        crop_name = f"crop_{fmt_mmss(clip_t)}_{rec['filename']}"
        crop_fp = crops_dir / crop_name
        cv2.imwrite(str(crop_fp), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        analyzed.append({
            "frame_num": rec["frame_num"],
            "filename": rec["filename"],
            "frame_path": rec["path"],
            "clip_time": clip_t,
            "source_time": source_t,
            "visibility_status": vis_status,
            "crop_path": f"crops/{crop_name}",
            "crop_box": list(crop_box),
            "hand_box": list(best_candidate["box"]),
            "sharpness": round(sharpness, 2),
            "hand_confidence": round(hand_conf, 3),
            "handedness": best_candidate["hand"]["handedness"],
            "from_zoom_roi": bool(best_candidate.get("from_zoom_roi")),
            "neck": neck,
            "geometry": geom,
        })

    out = {
        "total_frames": len(analyzed),
        "summary_counts": counts,
        "blur_threshold": args.blur_threshold,
        "frames": analyzed,
    }
    out_path = data_dir / "frame_analysis.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[step3] Done! Saved {out_path} -> {counts}")


if __name__ == "__main__":
    main()
