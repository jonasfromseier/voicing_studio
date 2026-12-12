"""Evaluate 11 consecutive beats of M26 4 - M28 1 (Vis+Key vs Full +Aud+Seq),
render 11-row proof sheet sk1_m26_m27_all10_poc.jpg, and update sk1_audio_widget.html.
ZERO edits in /home/antigravity/voicing-studio/.
"""
import json
import os
import re
import sys

import cv2
import numpy as np
import torch
from wilor_mini.models.wilor import WiLor

SCRATCH = os.path.dirname(os.path.abspath(__file__))
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"

sys.path.insert(0, SCRATCH)
import poc_grip_solver_sk1 as P


def serialize_mode(ranked, marg, p_mute, audio_peaks=None):
    top4 = []
    for pr, sv, sa, g in ranked[:4]:
        tab = "-".join("x" if x < 0 else str(x) for x in g["frets"])
        top4.append({
            "pr": round(float(pr), 4),
            "sv": round(float(sv), 3),
            "sa": round(float(sa), 3),
            "kp": round(float(g.get("kp", 0.0)), 2),
            "name": g["name"],
            "frets": [int(x) for x in g["frets"]],
            "fingers": [f if f is not None else "" for f in g["fingers"]],
            "fam": g["family"],
            "tab": tab,
        })
    res = {
        "top4": top4,
        "marg": [[round(float(marg[s, f]), 3) for f in range(16)] for s in range(6)],
        "pMute": [round(float(p_mute[s]), 3) for s in range(6)],
    }
    if audio_peaks is not None:
        res["audioPeaks"] = audio_peaks
    return res


def format_sal_peaks(aud_item):
    sal = aud_item["sal"]
    midi_nm = lambda m_idx: f"{P.NOTE_NAMES[(36 + m_idx) % 12]}{(36 + m_idx) // 12 - 1}"

    bass_bins = sorted([(float(sal[m]), m) for m in range(4, 21) if sal[m] > 0.8], reverse=True)
    if not bass_bins:
        best_bm = int(np.argmax(sal[4:21])) + 4
        if sal[best_bm] > 0.1:
            bass_bins = [(float(sal[best_bm]), best_bm)]

    treb_bins = sorted([(float(sal[m]), m) for m in range(21, 41) if sal[m] > 0.8], reverse=True)
    if not treb_bins:
        used_b = {m for _, m in bass_bins[:2]}
        treb_bins = sorted([(float(sal[m]), m) for m in range(4, 41) if sal[m] > 0.8 and m not in used_b], reverse=True)

    bass_str = " ".join(f"{midi_nm(m)}({v:.1f})" for v, m in bass_bins[:2]) or "none"
    treb_str = " ".join(f"{midi_nm(m)}({v:.1f})" for v, m in treb_bins[:2]) or "none"
    return f"Bass: {bass_str} | Full: {treb_str}"


def draw_dual_scoreboard(bname, fi, role, rk_vk, rk_full, aud_item, tw=470, th=180):
    im = np.full((th, tw, 3), (18, 20, 25), np.uint8)
    cv2.putText(im, f"{bname} (f={fi}, {role.upper()}) VIS+KEY vs FULL (+AUD)", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (235, 240, 250), 1, cv2.LINE_AA)

    cv2.putText(im, "Vis+Key (Key of A) Top 3:", (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 195, 235), 1, cv2.LINE_AA)
    y = 52
    for ri, (pr, sv, _, g) in enumerate(rk_vk[:3]):
        tab = "-".join("x" if x < 0 else str(x) for x in g["frets"])
        col = (240, 210, 110) if ri == 0 else (155, 165, 180)
        cv2.putText(im, f"v#{ri+1} {pr*100:4.1f}% {g['name']:8s} {tab:14s} [v{sv:+.1f} k{g.get('kp', 0):+.1f}]", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
        y += 17

    cv2.putText(im, "Full (Key+ResAud+Seq) Top 3:", (10, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (125, 240, 175), 1, cv2.LINE_AA)
    y = 124
    for ri, (pr, sv, sa, g) in enumerate(rk_full[:3]):
        tab = "-".join("x" if x < 0 else str(x) for x in g["frets"])
        col = (110, 255, 175) if ri == 0 else (155, 165, 180)
        cv2.putText(im, f"f#{ri+1} {pr*100:4.1f}% {g['name']:8s} {tab:14s} [v{sv:+.1f} k{g.get('kp', 0):+.1f} a{sa:+.1f}]", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
        y += 17

    aud_txt = format_sal_peaks(aud_item)
    cv2.putText(im, aud_txt, (10, th - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (100, 205, 255), 1, cv2.LINE_AA)
    return im


def main():
    grips = P.build_playable_grip_dictionary()
    print(f"Dictionary built & verified: {len(grips)} unique grips (incl. 5-str A7/C#)", flush=True)

    raw_js = open(REPO + "data/recordings.js", "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])
    rec = recs[1]
    clip = rec["hdClips"][0]
    bt = rec["boardTracks"]
    wN, w12 = bt["wNut"], bt["w12"]
    H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12)
    H_inv = np.linalg.inv(H_canon)
    neck_core = P.poly_fill_mask(H_canon, None, wN, w12, -0.04, float(P.uOf(20.5)), -0.13, 1.17) > 0

    m_map = {m["num"]: {b["sub"]: b for b in m["beats"]} for m in rec["measures"]}
    m26_4 = m_map[26]["4"]
    m26_4a = m_map[26]["4&"]
    m27 = m_map[27]
    m28_1 = m_map[28]["1"]

    BEATS_11 = [
        ("M26 4  BOOM", 279, "boom", m26_4["t"],     m26_4["end"]),
        ("M26 4& CHIK", 283, "chik", m26_4a["t"],    m26_4a["end"]),
        ("M27 1  BOOM", 293, "boom", m27["1"]["t"],  m27["1"]["end"]),
        ("M27 1& CHIK", 299, "chik", m27["1&"]["t"], m27["1&"]["end"]),
        ("M27 2  BOOM", 304, "boom", m27["2"]["t"],  m27["2"]["end"]),
        ("M27 2& CHIK", 309, "chik", m27["2&"]["t"], m27["2&"]["end"]),
        ("M27 3  BOOM", 315, "boom", m27["3"]["t"],  m27["3"]["end"]),
        ("M27 3& CHIK", 322, "chik", m27["3&"]["t"], m27["3&"]["end"]),
        ("M27 4  BOOM", 330, "boom", m27["4"]["t"],  m27["4"]["end"]),
        ("M27 4& CHIK", 337, "chik", m27["4&"]["t"], m27["4&"]["end"]),
        ("M28 1  BOOM", 344, "boom", m28_1["t"],     m28_1["end"]),
    ]

    aud = P.extract_resonance_cancelled_cqt(REPO + rec["audio"]["guitar"], BEATS_11, clip_t0=57.0, clip_t1=85.0)

    wilor_cache_p = os.path.join(SCRATCH, "sk1_m26_m28_wilor_cache.json")
    wilor_cache = json.load(open(wilor_cache_p, "r", encoding="utf-8")) if os.path.exists(wilor_cache_p) else {}
    needed_fis = [fi for _, fi, _, _, _ in BEATS_11 if str(fi) not in wilor_cache]

    model = None
    hdata = None
    if needed_fis:
        print(f"Running WiLoR for {len(needed_fis)} uncached frames: {needed_fis}", flush=True)
        model = WiLor(
            mano_model_path=P.WILOR_DIR + "MANO_RIGHT_clean.pkl",
            mano_mean_path=P.WILOR_DIR + "mano_mean_params.npz",
            focal_length=5000, image_size=256,
        )
        model.load_state_dict(
            torch.load(P.WILOR_DIR + "wilor_final.ckpt", map_location="cpu", weights_only=False)["state_dict"],
            strict=False,
        )
        model.eval()
        hdata = json.load(open(REPO + "data/hands/sk1_ai.json"))
    else:
        print(f"All {len(BEATS_11)} frames loaded from {wilor_cache_p}", flush=True)

    cap = cv2.VideoCapture(REPO + clip["aiSrc"].split("?")[0])
    beat_frames = []
    frame_imgs = {}

    for bname, fi, role, t0, t1 in BEATS_11:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        assert ok, f"Could not read frame {fi}"
        frame_imgs[fi] = fr
        if str(fi) not in wilor_cache:
            hm = P.decode_mask(hdata["f"][fi])
            bb = P.hand_bbox_from_frame(hm, neck_core)
            kp2d = P.run_wilor_2d(model, fr, bb)
            wilor_cache[str(fi)] = kp2d.tolist()
        else:
            kp2d = np.array(wilor_cache[str(fi)], dtype=np.float64)
        skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)
        beat_frames.append((bname, fi, role, skel, fw_lo, fw_hi))
    cap.release()

    if needed_fis:
        with open(wilor_cache_p, "w", encoding="utf-8") as f:
            json.dump(wilor_cache, f)
        print(f"Saved WiLoR kp2d cache to {wilor_cache_p}", flush=True)

    res_vis_key = P.solve_sequence(grips, beat_frames, aud=None, key_pc=9, aud_weight=0.0)
    res_full = P.solve_sequence(grips, beat_frames, aud=aud, key_pc=9, aud_weight=1.05)

    rows = []
    widget_beats = []
    full_by_short = {}

    print("\n=== 11-BEAT SUMMARY (Key = A Major, Resonance-Cancelled Audio + Boom->Chik Seq) ===")
    for idx, (bname, fi, role, t0, t1) in enumerate(BEATS_11):
        _, _, _, skel, fw_lo, fw_hi = beat_frames[idx]
        fr = frame_imgs[fi]
        rk_vk, mg_vk, pm_vk = res_vis_key[idx]
        rk_fl, mg_fl, pm_fl = res_full[idx]

        short_nm = bname.replace("  ", " ").replace(" BOOM", "").replace(" CHIK", "")
        full_by_short[short_nm] = rk_fl

        peaks_str = format_sal_peaks(aud[fi])
        vk_top = rk_vk[0][3]
        vk_tab = "-".join("x" if x < 0 else str(x) for x in vk_top["frets"])
        fl_strs = [f"#{i+1} {g['name']}({'-'.join('x' if x<0 else str(x) for x in g['frets'])}) {pr*100:.0f}%"
                   for i, (pr, _, _, g) in enumerate(rk_fl[:3])]
        print(f"  {bname:12s} (f={fi}) | VIS+KEY: {vk_top['name']:7s} {vk_tab:13s} | FULL: {' | '.join(fl_strs)} | {peaks_str}")

        p1 = P.draw_panel1_skeleton(fr, skel, bt, H_canon)
        p2 = P.draw_panel2_prob_tab(rk_fl, mg_fl, pm_fl, role)
        p3 = draw_dual_scoreboard(bname, fi, role, rk_vk, rk_fl, aud[fi])
        cv2.rectangle(p1, (0, 0), (p1.shape[1], 22), (18, 20, 25), -1)
        cv2.putText(p1, f"{bname} (f={fi}) WiLoR Z=0 Skeleton", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack([p1, p2, p3]))

        widget_beats.append({
            "idx": idx,
            "name": bname.replace("  ", " "),
            "fi": fi,
            "role": role,
            "clipKey": "m2627",
            "t0": t0,
            "t1": t1,
            "tFrame": round(float(clip["t0"]) + fi / float(clip["fps"]), 3),
            "visKey": serialize_mode(rk_vk, mg_vk, pm_vk),
            "full": serialize_mode(rk_fl, mg_fl, pm_fl, audio_peaks=peaks_str),
        })

    # Verify target musical assertions
    assert any(g["name"] == "E7" for _, _, _, g in full_by_short["M26 4&"][:2]), f"M26 4& missing E7 in top 2: {[g['name'] for _,_,_,g in full_by_short['M26 4&'][:3]]}"
    assert full_by_short["M27 1"][0][3]["name"] == "A", f"M27 1 #1 is not A: {full_by_short['M27 1'][0][3]['name']}"
    assert full_by_short["M27 2"][0][3]["name"] == "D", f"M27 2 #1 is not D: {full_by_short['M27 2'][0][3]['name']}"
    assert full_by_short["M27 2&"][0][3]["name"].startswith("D"), f"M27 2& #1 is not D-root: {full_by_short['M27 2&'][0][3]['name']}"
    assert (
        any("C#" in g["name"] for _, _, _, g in full_by_short["M27 3"][:2])
        or any("C#" in g["name"] for _, _, _, g in full_by_short["M27 3&"][:2])
    ), "Neither M27 3 nor M27 3& has C# voicing in Top 2"
    m27_4_ok = lambda rkl: any(any(k in g["name"] for k in ("Bm6", "E9", "Bdim7", "E7/B")) for _, _, _, g in rkl[:2])
    assert m27_4_ok(full_by_short["M27 4"]) or m27_4_ok(full_by_short["M27 4&"]), "Neither M27 4 nor M27 4& has Bm6/E9/Bdim7/E7/B in Top 2"
    assert full_by_short["M28 1"][0][3]["name"] == "A", f"M28 1 #1 is not A: {full_by_short['M28 1'][0][3]['name']}"
    print("\nALL 7 MUSICAL ASSERTIONS PASSED!")

    out_jpg = f"{ART}/sk1_m26_m27_all10_poc.jpg"
    cv2.imwrite(out_jpg, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved", out_jpg, flush=True)

    # Inject clips cache + 11 beats into sk1_audio_widget.html
    clips_cache_p = os.path.join(SCRATCH, "sk1_widget_clips_cache.json")
    clips_cache = json.load(open(clips_cache_p, "r", encoding="utf-8"))
    ad = {"clips": clips_cache, "key": "A Major", "beats": widget_beats}
    json_str = json.dumps(ad, separators=(",", ":")).replace("</", "<\\/")

    widget_p = os.path.join(ART, "sk1_audio_widget.html")
    wh = open(widget_p, "r", encoding="utf-8").read()
    if "__AUDIT_DATA_PLACEHOLDER__" in wh:
        wh2 = wh.replace("__AUDIT_DATA_PLACEHOLDER__", json_str, 1)
    else:
        assert re.search(r"const AUDIT_DATA = \{.*?\};\n", wh, flags=re.S), "Missing AUDIT_DATA in sk1_audio_widget.html"
        wh2 = re.sub(r"const AUDIT_DATA = \{.*?\};\n", lambda _m: f"const AUDIT_DATA = {json_str};\n", wh, count=1, flags=re.S)
    assert "__AUDIT_DATA_PLACEHOLDER__" not in wh2
    open(widget_p, "w", encoding="utf-8").write(wh2)

    js_m = re.findall(r"<script(?![^>]*src=)[^>]*>([\s\S]*?)</script>", wh2)
    assert len(js_m) == 1
    open("/tmp/widget_inline.js", "w", encoding="utf-8").write(js_m[0])
    print(f"Updated {widget_p} to {len(widget_beats)} beats ({os.path.getsize(widget_p)} bytes)", flush=True)


if __name__ == "__main__":
    main()
