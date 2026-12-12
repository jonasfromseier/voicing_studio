"""Rebuild lightweight GitHub Pages data/ab_eval.json using the NEW spectrogram+AMT
onset-snapped, bleed-free neural_amt.py boundaries, plus per-bar mel-spectrogram strips
so the user can visually verify exact boom/chik start & end times while listening.
"""
import base64
import json
import math
import os
import sys

import cv2
import librosa
import numpy as np

SCR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, SCR)

import poc_grip_solver_sk1 as P
from neural_amt import extract_neural_amt_beats, score_grip_neural_amt, fuse_boom_chik_amt
from build_ab_widget_data import fair_vision_score, solve_sequence_B, draw_neck_crop_b64
from rebuild_fullneck_ai import gimbal_M, M_3x3
from rollout_marg6_gimbal import fill_poses


def render_bar_spec_b64(audio_path, t0, dur, w=520, h=48):
    y, sr = librosa.load(audio_path, sr=22050, offset=t0, duration=dur, mono=True)
    M = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=128, n_mels=48, fmin=65, fmax=3800)
    db = librosa.power_to_db(M, ref=np.max)
    norm = np.clip((db + 62.0) / 62.0 * 255.0, 0, 255).astype(np.uint8)[::-1]
    rgb = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 74])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def main():
    grips = P.build_playable_grip_dictionary()
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])

    audio_bank = {}
    items = []

    def ensure_bar_audio(rec_key, rec, m_obj):
        akey = f"{rec_key}_M{m_obj['num']}"
        if akey in audio_bank:
            return akey
        beats_m = m_obj["beats"]
        m_t0 = max(0.0, float(beats_m[0]["t"]) - 0.12)
        m_t1 = float(beats_m[-1]["end"]) + 0.18
        dur = min(3.2, max(1.4, m_t1 - m_t0))
        prefix = "media/margaret1" if rec_key == "skinner" else "media/tom"
        g100_fs = os.path.join(REPO, rec["audio"]["guitar"].split("?")[0])
        audio_bank[akey] = {
            "t0": round(m_t0, 3),
            "dur": round(dur, 3),
            "g100": f"{prefix}_guitar.mp3?v=2",
            "g50": f"{prefix}_guitar_50.mp3?v=2",
            "m100": f"{prefix}_mix.mp3?v=2",
            "m50": f"{prefix}_mix_50.mp3?v=2",
            "spec": render_bar_spec_b64(g100_fs, m_t0, dur),
        }
        return akey

    configs = [
        ("sk1", "Skinner", 1, 0, "sk1_full_wilor_cache.json", 9, True),
        ("tom1", "Tom", 0, 0, "tom1_wilor_cache.json", 2, False),
        ("tom2", "Tom", 0, 1, "tom2_wilor_cache.json", 2, False),
    ]

    for tag, song_label, rec_idx, clip_idx, wc_name, key_pc, is_canon in configs:
        rec = recs[rec_idx]
        clip = rec["hdClips"][clip_idx]
        bt = rec["boardTracks"]
        wN, w12 = bt["wNut"], bt["w12"]
        t0, t1, fps = float(clip["t0"]), float(clip["t1"]), float(clip["fps"])
        wc = json.load(open(f"{SCR}/{wc_name}"))

        hand_tag = f"{tag}_ai" if is_canon else tag
        hdata = json.load(open(os.path.join(REPO, f"data/hands/{hand_tag}.json")))
        n_frames = len(hdata["f"])
        m_map = {int(m["num"]): m for m in rec["measures"]}

        all_beats = []
        for m in rec["measures"]:
            for bi, b in enumerate(m["beats"]):
                b_dur = min(0.32, max(0.08, float(b["end"]) - float(b["t"])))
                mid = float(b["t"]) + 0.5 * b_dur
                if t0 <= mid <= t1:
                    fi = max(0, min(n_frames - 1, int(round((mid - t0) * fps))))
                    if str(fi) not in wc:
                        continue
                    role = (b.get("role") or ("chik" if bi % 2 else "boom")).lower()
                    all_beats.append({
                        "m": int(m["num"]), "bi": int(bi), "sub": b["sub"], "role": role,
                        "t": float(b["t"]), "end": float(b["end"]), "fi": fi,
                        "bname": f"M{m['num']} {b['sub']} {role.upper()}"
                    })

        # Uses the NEW spectrogram + AMT onset-snapped, bleed-free extractor!
        aud = extract_neural_amt_beats(
            tag, os.path.join(REPO, rec["audio"]["guitar"].split("?")[0]),
            all_beats, clip_t0=t0, clip_t1=t1, snap_onsets=True,
        )

        cap_ai = cv2.VideoCapture(os.path.join(REPO, clip["aiSrc"].split("?")[0]))
        cap_real = cv2.VideoCapture(os.path.join(REPO, clip["src"].split("?")[0]))
        P_fill = fill_poses(clip["p"])

        beat_frames = []
        frames_ai_map = {}
        H_ai_map = {}

        if is_canon:
            H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12)
            H_inv = np.linalg.inv(H_canon)
            frames_gray = []
            while True:
                ok, fr = cap_ai.read()
                if not ok:
                    break
                frames_gray.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            for b in all_beats:
                fi = b["fi"]
                kp2d = np.array(wc[str(fi)], dtype=np.float64)
                skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
                beat_frames.append((b["bname"], fi, b["role"], skel, fw_lo, fw_hi))
                H_ai_map[fi] = H_canon
            neck_band = P.poly_fill_mask(H_canon, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
            pair_motion = P.compute_boom_chik_stillness(frames_gray, hdata["f"], neck_band, beat_frames)
        else:
            frames_gray_g, masks_g, neck_band_g = {}, {}, {}
            for fi in sorted({b["fi"] for b in all_beats}):
                cap_ai.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr = cap_ai.read()
                assert ok
                M = gimbal_M(P_fill[fi], 960, 540)
                H_g = M_3x3(M) @ P.H_from_row(P_fill[fi], wN, w12)
                fr_g = cv2.warpAffine(fr, M, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                hm_raw = P.decode_mask(hdata["f"][fi]).astype(np.uint8) * 255
                hm_g = cv2.warpAffine(hm_raw, M, (960, 540), flags=cv2.INTER_NEAREST) > 0
                frames_ai_map[fi] = fr_g
                frames_gray_g[fi] = cv2.cvtColor(fr_g, cv2.COLOR_BGR2GRAY)
                masks_g[fi] = hm_g
                neck_band_g[fi] = P.poly_fill_mask(H_g, None, wN, w12, -0.02, float(P.uOf(19.0)), -0.20, 1.25) > 0
                H_ai_map[fi] = H_g
            for b in all_beats:
                fi = b["fi"]
                kp2d = np.array(wc[str(fi)], dtype=np.float64)
                skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, np.linalg.inv(H_ai_map[fi]), wN, w12)
                beat_frames.append((b["bname"], fi, b["role"], skel, fw_lo, fw_hi))
            pair_motion = P.compute_boom_chik_stillness(frames_gray_g, masks_g, neck_band_g, beat_frames)

        res_A = P.solve_sequence(grips, beat_frames, aud=aud, key_pc=key_pc, is_minor=False, aud_weight=1.15, pair_motion=pair_motion)
        res_B = solve_sequence_B(grips, beat_frames, aud=aud, key_pc=key_pc, is_minor=False, pair_motion=pair_motion)

        diffs_idx = []
        i = 0
        while i < len(all_beats):
            ga = res_A[i][0][0][3]
            gb = res_B[i][0][0][3]
            if tuple(ga["frets"]) != tuple(gb["frets"]):
                merged = False
                if i + 1 < len(all_beats):
                    b0, b1 = all_beats[i], all_beats[i + 1]
                    if b0["role"] == "boom" and b1["role"] == "chik" and b0["m"] == b1["m"] and b0["sub"] == b1["sub"].rstrip("&"):
                        ga1 = res_A[i + 1][0][0][3]
                        gb1 = res_B[i + 1][0][0][3]
                        if tuple(ga1["frets"]) == tuple(ga["frets"]) and tuple(gb1["frets"]) == tuple(gb["frets"]):
                            diffs_idx.append((i, i + 1))
                            i += 2
                            merged = True
                if not merged:
                    diffs_idx.append((i, None))
                    i += 1
            else:
                i += 1

        print(f"\n=== {tag} ({song_label}) BLEED-FREE: {len(diffs_idx)} differing cards across {len(all_beats)} beats ===", flush=True)
        for i0, i1 in diffs_idx:
            b0 = all_beats[i0]
            b1 = all_beats[i1] if i1 is not None else None
            pa, _, _, ga = res_A[i0][0][0]
            pb, _, _, gb = res_B[i0][0][0]
            b_show = b1 if b1 is not None else b0
            fi = b_show["fi"]

            if fi in frames_ai_map:
                fr_ai = frames_ai_map[fi]
            else:
                cap_ai.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, fr_ai = cap_ai.read()
                assert ok
            img_ai = draw_neck_crop_b64(fr_ai, H_ai_map[fi], wN, w12)

            real_fi = min(len(P_fill) - 1, fi)
            cap_real.set(cv2.CAP_PROP_POS_FRAMES, real_fi)
            ok_r, fr_real = cap_real.read()
            if ok_r:
                M_r = gimbal_M(P_fill[real_fi], 960, 540)
                H_r = M_3x3(M_r) @ P.H_from_row(P_fill[real_fi], wN, w12)
                fr_real_g = cv2.warpAffine(fr_real, M_r, (960, 540), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                img_real = draw_neck_crop_b64(fr_real_g, H_r, wN, w12)
            else:
                img_real = img_ai

            akey = ensure_bar_audio(song_label.lower(), rec, m_map[b0["m"]])
            a_t0 = audio_bank[akey]["t0"]
            # EXACT spectrogram-snapped start & bleed-free stop!
            t_snap_0 = aud[b0["fi"]]["t_snap"]
            t_stop_end = aud[b1["fi"]]["t_stop"] if b1 else aud[b0["fi"]]["t_stop"]
            beat_start_rel = max(0.0, t_snap_0 - a_t0)
            beat_end_rel = max(beat_start_rel + 0.08, t_stop_end - a_t0)

            same_chord_name = (ga["name"] == gb["name"])
            sub_lbl = f"{b0['sub']}–{b1['sub']}" if b1 else b0["sub"]
            role_lbl = "BOOM+CHIK" if b1 else b0["role"].upper()
            ta = "-".join("x" if x < 0 else str(x) for x in ga["frets"])
            tb = "-".join("x" if x < 0 else str(x) for x in gb["frets"])
            print(f"  [{'TWEAK' if same_chord_name else 'CHORD'}] M{b0['m']:2d} {sub_lbl:5s} ({role_lbl:9s}) | A: {ga['name']:7s} {ta:14s} ({pa*100:2.0f}%) vs B: {gb['name']:7s} {tb:14s} ({pb*100:2.0f}%) | snap={t_snap_0:.3f}..{t_stop_end:.3f}")

            items.append({
                "id": f"{tag}_m{b0['m']}_{sub_lbl.replace('&','a')}",
                "clip": tag,
                "song": song_label,
                "key": "Key of A" if key_pc == 9 else "Key of D",
                "m": b0["m"],
                "sub": sub_lbl,
                "role": role_lbl,
                "sameChord": same_chord_name,
                "audioKey": akey,
                "beatStart": round(beat_start_rel, 3),
                "beatEnd": round(beat_end_rel, 3),
                "peaks": aud[b_show["fi"]]["peaks_str"],
                "imgReal": img_real,
                "imgAi": img_ai,
                "A": {"name": ga["name"], "frets": [int(x) for x in ga["frets"]], "tab": ta, "prob": round(float(pa) * 100.0, 1)},
                "B": {"name": gb["name"], "frets": [int(x) for x in gb["frets"]], "tab": tb, "prob": round(float(pb) * 100.0, 1)},
            })

        cap_ai.release()
        cap_real.release()

    out_p = os.path.join(REPO, "data/ab_eval.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"audio": audio_bank, "items": items}, f, separators=(",", ":"))
    n_chord = sum(1 for x in items if not x["sameChord"])
    print(f"\nSaved {out_p} ({os.path.getsize(out_p)/1024:.1f} KB) | {len(items)} cards ({n_chord} chord changes, {len(items)-n_chord} tweaks)", flush=True)


if __name__ == "__main__":
    main()
