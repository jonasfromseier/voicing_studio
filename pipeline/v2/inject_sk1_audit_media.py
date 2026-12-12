"""Extract 4 short MP3 clips + real WiLoR crops + Vision-Only / Vision+Audio predictions into sk1_audio_audit.html."""
import base64
import json
import os
import subprocess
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


def slice_mp3_b64(src_path, t_start, dur, out_path):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{t_start:.3f}", "-t", f"{dur:.3f}",
        "-i", src_path,
        "-ac", "1", "-ar", "24000", "-b:a", "96k",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    raw = open(out_path, "rb").read()
    return "data:audio/mpeg;base64," + base64.b64encode(raw).decode("ascii"), len(raw)


def serialize_mode(ranked, marg, p_mute, audio_peaks=None):
    top4 = []
    for pr, sv, sa, g in ranked[:4]:
        tab = "-".join("x" if x < 0 else str(x) for x in g["frets"])
        top4.append({
            "pr": round(float(pr), 4),
            "sv": round(float(sv), 3),
            "sa": round(float(sa), 3),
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


def main():
    raw_js = open(REPO + "data/recordings.js").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])
    rec = recs[1]
    clip = rec["hdClips"][0]
    bt = rec["boardTracks"]

    mix_path = REPO + rec["audio"]["mix"]
    gtr_path = REPO + rec["audio"]["guitar"]

    m25_mix_uri, sz1 = slice_mp3_b64(mix_path, 58.00, 2.60, "/tmp/sk1_m25_mix.mp3")
    m25_gtr_uri, sz2 = slice_mp3_b64(gtr_path, 58.00, 2.60, "/tmp/sk1_m25_guitar.mp3")
    m26_mix_uri, sz3 = slice_mp3_b64(mix_path, 67.20, 3.80, "/tmp/sk1_m2627_mix.mp3")
    m26_gtr_uri, sz4 = slice_mp3_b64(gtr_path, 67.20, 3.80, "/tmp/sk1_m2627_guitar.mp3")
    print(f"MP3 bytes: m25_mix={sz1}, m25_gtr={sz2}, m2627_mix={sz3}, m2627_gtr={sz4}", flush=True)

    grips = P.build_playable_grip_dictionary()
    aud = P.extract_soft_audio_cqt(gtr_path, P.TARGET_BEATS)

    wN, w12 = bt["wNut"], bt["w12"]
    H_canon = P.H_from_row(clip["aiCanonPose"], wN, w12)
    H_inv = np.linalg.inv(H_canon)
    neck_core = P.poly_fill_mask(H_canon, None, wN, w12, -0.04, float(P.uOf(20.5)), -0.13, 1.17) > 0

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

    cap = cv2.VideoCapture(REPO + clip["aiSrc"].split("?")[0])
    hdata = json.load(open(REPO + "data/hands/sk1_ai.json"))

    beats_out = []
    for idx, (bname, fi, role, t0, t1) in enumerate(P.TARGET_BEATS):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        assert ok
        hm = P.decode_mask(hdata["f"][fi])
        bb = P.hand_bbox_from_frame(hm, neck_core)
        kp2d = P.run_wilor_2d(model, fr, bb)
        skel, fw_lo, fw_hi = P.extract_wilor_skeleton(kp2d, H_inv, wN, w12)

        rk_vo, mg_vo, pm_vo = P.solve_frame(grips, skel, fw_lo, fw_hi, None, role, aud_weight=0.0)
        rk_va, mg_va, pm_va = P.solve_frame(grips, skel, fw_lo, fw_hi, aud[fi], role, aud_weight=1.15)

        sub = aud[fi]["S_beat"][4:42]
        top_m = np.argsort(sub)[::-1][:5]
        peaks_str = " ".join(f"{P.NOTE_NAMES[(40 + m) % 12]}{(40 + m) // 12 - 1}({sub[m]:.2f})" for m in top_m)

        p1 = P.draw_panel1_skeleton(fr, skel, bt, H_canon, tw=380, th=180)
        ok_jpg, buf = cv2.imencode(".jpg", p1, [cv2.IMWRITE_JPEG_QUALITY, 86])
        assert ok_jpg
        img_uri = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

        clip_key = "m25" if t0 < 62.0 else "m2627"
        beats_out.append({
            "idx": idx,
            "name": bname,
            "fi": fi,
            "role": role,
            "clipKey": clip_key,
            "t0": t0,
            "t1": t1,
            "imgB64": img_uri,
            "visOnly": serialize_mode(rk_vo, mg_vo, pm_vo),
            "visAud": serialize_mode(rk_va, mg_va, pm_va, audio_peaks=peaks_str),
        })
    cap.release()

    payload = {
        "clips": {
            "m25": {"clipStart": 58.0, "clipEnd": 60.6, "mix": m25_mix_uri, "guitar": m25_gtr_uri},
            "m2627": {"clipStart": 67.2, "clipEnd": 71.0, "mix": m26_mix_uri, "guitar": m26_gtr_uri},
        },
        "beats": beats_out,
    }

    html_path = os.path.join(ART, "sk1_audio_audit.html")
    html = open(html_path, "r", encoding="utf-8").read()
    placeholder = "__AUDIT_DATA_PLACEHOLDER__"
    assert placeholder in html, "Placeholder missing in sk1_audio_audit.html!"
    json_str = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html_out = html.replace(placeholder, json_str, 1)
    assert placeholder not in html_out
    open(html_path, "w", encoding="utf-8").write(html_out)
    print(f"Injected AUDIT_DATA cleanly into {html_path} ({os.path.getsize(html_path)} bytes)", flush=True)


if __name__ == "__main__":
    main()
