"""Benchmark neural Guitar-to-MIDI models on cleaned BS-RoFormer+Apollo guitar audio (100% vs 50% slowed):
  1) Current resonance-cancelled CQT (100%)
  2) Spotify Basic Pitch ONNX (100% and 50%)
  3) Xavier Riley High-Res Acoustic Guitar Transcription: guitar-gaps.pth (100% and 50%)
  4) Xavier Riley Acoustic Guitar Transcription: guitar-fl.pth (100%)
Tests on sk1 (M25..M31, 57..84.7s) and prints per-beat detected notes + runtime + solver comparison!
"""
import json
import os
import sys
import time
import numpy as np
import librosa
import onnxruntime as ort
import torch

sys.path.insert(0, "/tmp/piano_transcription_inference")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from piano_transcription_inference import PianoTranscription
import poc_grip_solver_sk1 as P

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SCRATCH = os.path.dirname(os.path.abspath(__file__))
NOTES = P.NOTE_NAMES


def midi_str(m):
    return f"{NOTES[m % 12]}{m // 12 - 1}"


def run_basic_pitch_onnx(audio_path, t0_orig, t1_orig, speed=1.0):
    """Run Spotify Basic Pitch ONNX (nmp.onnx) on [t0_orig/speed .. t1_orig/speed].
    Returns (times_orig_sec, note_probs[T, 88], onset_probs[T, 88]) for MIDI 21..108.
    """
    t0_s = max(0.0, t0_orig / speed - 0.5)
    dur_s = (t1_orig - t0_orig) / speed + 1.5
    y, sr = librosa.load(audio_path, sr=22050, mono=True, offset=t0_s, duration=dur_s)

    sess = ort.InferenceSession("/tmp/basic_pitch_onnx/nmp.onnx", providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]  # [contour(264), note(88), onset(88)]

    win_n = 43844
    hop_frames = 172 - 30  # 30-frame overlap (15 frames each side)
    hop_samp = hop_frames * 256
    pad_front = 15 * 256
    y_pad = np.concatenate([np.zeros(pad_front, dtype=np.float32), y.astype(np.float32)])

    windows = []
    pos = 0
    while pos < len(y_pad):
        chunk = y_pad[pos:pos + win_n]
        if len(chunk) < win_n:
            chunk = np.pad(chunk, (0, win_n - len(chunk)))
        windows.append(chunk[:, None])
        pos += hop_samp
    batch = np.stack(windows, axis=0)  # [N, 43844, 1]
    outs = sess.run(out_names, {in_name: batch})
    # Identify which output is note vs onset (both [N, 172, 88]; in TF/ONNX :1 is note, :2 is onset)
    by_name = dict(zip(out_names, outs))
    note_b = by_name["StatefulPartitionedCall:1"]
    onset_b = by_name["StatefulPartitionedCall:2"]

    # Trim 15 frames from each side of each window to stitch seamlessly
    note_stitched = np.concatenate([w[15:-15] for w in note_b], axis=0)
    onset_stitched = np.concatenate([w[15:-15] for w in onset_b], axis=0)
    n_f = note_stitched.shape[0]
    times_s = t0_s + (np.arange(n_f) * 256.0) / 22050.0
    times_orig = times_s * speed
    return times_orig, note_stitched, onset_stitched


def run_kong_guitar(ckpt_path, audio_path, t0_orig, t1_orig, speed=1.0):
    """Run Xavier Riley High-Resolution Acoustic Guitar Transcription (Kong CRNN, 16kHz, 100fps).
    Returns (times_orig_sec, frame_probs[T, 88], onset_probs[T, 88]) for MIDI 21..108.
    """
    torch.set_num_threads(2)
    t0_s = max(0.0, t0_orig / speed - 0.5)
    dur_s = (t1_orig - t0_orig) / speed + 1.5
    y, sr = librosa.load(audio_path, sr=16000, mono=True, offset=t0_s, duration=dur_s)

    tr = PianoTranscription(
        model_type="Regress_onset_offset_frame_velocity_CRNN",
        checkpoint_path=ckpt_path,
        device=torch.device("cpu"),
        segment_samples=16000 * 10,
        batch_size=2,
    )
    res = tr.transcribe(y, midi_path=None)
    od = res["output_dict"]
    frame_p = od["frame_output"]       # [T, 88], 100 fps, MIDI 21..108
    onset_p = od["reg_onset_output"]   # [T, 88], 100 fps, MIDI 21..108
    times_s = t0_s + np.arange(frame_p.shape[0]) / 100.0
    times_orig = times_s * speed
    return times_orig, frame_p, onset_p


def summarize_beat(times, frame_p, onset_p, t0, t1):
    """Summarize top guitar notes (MIDI 40..79) in beat window [t0, min(t1, t0+0.24)]."""
    idx = np.where((times >= t0 - 0.015) & (times <= min(t1, t0 + 0.24)))[0]
    if len(idx) == 0:
        return "none"
    # Combine frame probability (sustained body) and onset probability (freshly plucked attack!)
    f_max = np.percentile(frame_p[idx], 85, axis=0)
    o_max = np.max(onset_p[idx], axis=0)
    comb = 0.60 * f_max + 0.40 * o_max
    # Guitar range MIDI 40..79 -> indices 19..58 in 88-key (MIDI 21 = idx 0)
    hits = []
    for k in range(19, 59):
        if comb[k] >= 0.12:
            hits.append((float(comb[k]), float(f_max[k]), float(o_max[k]), 21 + k))
    hits.sort(reverse=True)
    if not hits:
        k = 19 + int(np.argmax(comb[19:59]))
        return f"({midi_str(21+k)}:{comb[k]:.2f})"
    return " ".join(f"{midi_str(m)}({c:.2f})" for c, f, o, m in hits[:5])


def main():
    raw_js = open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8").read()
    recs = json.loads(raw_js[raw_js.index("["):raw_js.rindex("]") + 1])
    rec = recs[1]  # Skinner Set 1

    # Focus benchmark on iconic bars M25, M26, M27, M29 (where we know exact ground-truth shapes!)
    target_ms = {25, 27, 29}
    beats = []
    for m in rec["measures"]:
        if m["num"] in target_ms:
            for bi, b in enumerate(m["beats"]):
                beats.append((f"M{m['num']} {b['sub']:2s} {(b.get('role') or '')[:1].upper()}", float(b["t"]), float(b["end"])))

    t0_clip, t1_clip = 57.5, 76.0
    mp3_100 = os.path.join(REPO, "media/margaret1_guitar.mp3")
    mp3_50 = os.path.join(REPO, "media/margaret1_guitar_50.mp3")

    models = {}
    t_a = time.time()
    models["BP_100"] = run_basic_pitch_onnx(mp3_100, t0_clip, t1_clip, speed=1.0)
    print(f"Basic Pitch 100%: {time.time() - t_a:.2f}s", flush=True)

    t_a = time.time()
    models["BP_50"] = run_basic_pitch_onnx(mp3_50, t0_clip, t1_clip, speed=0.5)
    print(f"Basic Pitch  50%: {time.time() - t_a:.2f}s", flush=True)

    t_a = time.time()
    models["GAPS_100"] = run_kong_guitar("/tmp/guitar_amt/guitar-gaps.pth", mp3_100, t0_clip, t1_clip, speed=1.0)
    print(f"guitar-gaps 100%: {time.time() - t_a:.2f}s", flush=True)

    t_a = time.time()
    models["GAPS_50"] = run_kong_guitar("/tmp/guitar_amt/guitar-gaps.pth", mp3_50, t0_clip, t1_clip, speed=0.5)
    print(f"guitar-gaps  50%: {time.time() - t_a:.2f}s", flush=True)

    t_a = time.time()
    models["FL_100"] = run_kong_guitar("/tmp/guitar_amt/guitar-fl.pth", mp3_100, t0_clip, t1_clip, speed=1.0)
    print(f"guitar-fl   100%: {time.time() - t_a:.2f}s", flush=True)

    # Save raw neural outputs for M25..M36 quick experiments later
    print("\n=== SIDE-BY-SIDE NEURAL GUITAR-TO-MIDI ON SK1 (M25, M27, M29) ===")
    for nm, bt0, bt1 in beats:
        print(f"\n{nm} [{bt0:.2f}..{bt1:.2f}s]")
        for mk, (ts, fp, op) in models.items():
            print(f"  {mk:9s}: {summarize_beat(ts, fp, op, bt0, bt1)}")


if __name__ == "__main__":
    main()
