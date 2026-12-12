"""Resumable Kling O1 Video-to-Video Edit runner (saves request_id immediately so we never lose a queued job)."""
import os

import json, os, subprocess, sys, time, urllib.request
import fal_client

OUT = "/tmp/hand_shootout/"
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")) + "/"
NB_REF = ART + "sk1_f444_nb_ref_1796731258203.jpg"
REQ_FILE = OUT + "kling_req.json"
MODEL = "fal-ai/kling-video/o1/video-to-video/edit"

def main():
    t0 = time.time()
    if os.path.exists(REQ_FILE):
        req_id = json.load(open(REQ_FILE))["request_id"]
        print(f"[Kling O1] Resuming saved request_id={req_id}", flush=True)
    else:
        print("[Kling O1] Uploading 720p Clean Board + NB ref...", flush=True)
        vurl = fal_client.upload_file(OUT + "input_kling_720p.mp4")
        iurl = fal_client.upload_file(NB_REF)
        print(f"[Kling O1] Uploaded ({time.time()-t0:.1f}s). Submitting to {MODEL}...", flush=True)
        handler = fal_client.submit(MODEL, arguments={
            "video_url": vurl,
            "image_urls": [iurl],
            "prompt": (
                "Restore the guitarist's left fretting hand in the video to match the crisp photorealistic "
                "weathered skin texture, knuckles, fingernails, finger separation shadows, and natural lighting "
                "of the hand in @Image1, while strictly preserving the exact finger positions, finger movements, "
                "chord timing, dark rosewood guitar fretboard, cream binding, pearl dot inlays, steel strings, "
                "and camera framing from the input video."
            ),
            "keep_audio": False,
        })
        req_id = handler.request_id
        json.dump({"model": MODEL, "request_id": req_id}, open(REQ_FILE, "w"))
        print(f"[Kling O1] Submitted request_id={req_id}", flush=True)

    last_msg = ""
    while True:
        st = fal_client.status(MODEL, req_id, with_logs=True)
        cls = type(st).__name__
        pos = getattr(st, "position", None)
        logs = getattr(st, "logs", None) or []
        tail = logs[-1].get("message", "") if logs else ""
        msg = f"{cls} pos={pos} tail={tail[:100]}"
        if msg != last_msg:
            print(f"[{time.time()-t0:5.0f}s] {msg}", flush=True)
            last_msg = msg
        if cls == "Completed":
            break
        time.sleep(15)

    res = fal_client.result(MODEL, req_id)
    dst = OUT + "raw_kling_out.mp4"
    urllib.request.urlretrieve(res["video"]["url"], dst)
    print(f"[Kling O1] Downloaded -> {dst} ({os.path.getsize(dst)/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

    # Now compose the 4-way shootout video + sheets
    subprocess.run([sys.executable, "-u",
                    ART + "scratch/run_hand_shootout_fal.py", "--compose-only"], check=True)

if __name__ == "__main__":
    main()
