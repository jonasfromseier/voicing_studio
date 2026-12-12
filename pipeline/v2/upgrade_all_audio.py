"""Full Option 4 Neural Audio Upgrade Pipeline for all 6 Voicing Studio recordings:
  1. BS-RoFormer Dedicated Violin separation (mix - violin = guitar) for tom & margaret1
  2. JusperLee/Apollo Neural Music Restoration (44.1 kHz, chunked w/ pad + per-chunk resume)
  3. 2-pass linear loudnorm (-16 LUFS, -1.5 dBTP) + gentle 75 Hz highpass
  4. Bungee time-stretching (75%, 50%, 25%) + mono MP3 encoding (96k / 64k / 64k / 48k)
  5. Surgical patch of data/recordings.js (audio + audioSlow) + cache-buster bump

Designed for deadline-bounded resumable slices (--max-seconds) so it never loses
partial work under a 600s command limit.
"""
import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml
from bungee_python.bungee import Bungee

sys.path.insert(0, "/home/antigravity/models/sep/bs_roformer_pkg")
sys.path.insert(0, "/tmp/Apollo")

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MEDIA_DIR = os.path.join(REPO, "media")
BACKUP_DIR = "/tmp/orig_media_mp3_backup"
WORK_DIR = "/tmp/voicing_audio_v2"
SR = 44100
CACHE_VER = "2"

RECORDING_SPECS = [
    {"id": "tom_anderson_auld_resting_chair", "prefix": "tom", "needs_bs": True},
    {"id": "margaret_robertson_set1", "prefix": "margaret1", "needs_bs": True},
    {"id": "margaret_robertson_set2", "prefix": "margaret2", "needs_bs": False},
    {"id": "margaret_robertson_jigs", "prefix": "margaret_jigs", "needs_bs": False},
    {"id": "margaret_robertson_reels", "prefix": "margaret_reels", "needs_bs": False},
    {"id": "django_reinhardt_alabamy_bound", "prefix": "django", "needs_bs": False},
]
STEMS = ("guitar", "mix", "violin")
SLOW_SPECS = [
    ("75", "0.75", 0.75, "64k"),
    ("50", "0.5", 0.5, "64k"),
    ("25", "0.25", 0.25, "48k"),
]


def run_cmd(cmd, capture=False):
    if capture:
        return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def atomic_write_wav(path: str, data: np.ndarray, sr: int = SR):
    tmp = path + ".tmp.wav"
    sf.write(tmp, data, sr, subtype="FLOAT")
    os.replace(tmp, path)


def atomic_write_npy(path: str, arr: np.ndarray):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def make_crossfade_window(chunk_len: int, fade_len: int) -> np.ndarray:
    w = np.ones(chunk_len, dtype=np.float32)
    t = np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(t))
    w[:fade_len] = np.maximum(ramp, 1e-4)
    w[-fade_len:] = np.maximum(ramp[::-1], 1e-4)
    return w


def prepare_source_wavs(spec: dict, bs_threads: int, deadline: float) -> bool:
    """Returns True if source WAVs for spec are complete, False if paused at deadline."""
    prefix = spec["prefix"]
    rdir = os.path.join(WORK_DIR, prefix)
    os.makedirs(rdir, exist_ok=True)
    src_mix = os.path.join(rdir, "src_mix.wav")
    src_gtr = os.path.join(rdir, "src_guitar.wav")
    src_vln = os.path.join(rdir, "src_violin.wav")

    mix_mp3 = os.path.join(BACKUP_DIR, f"{prefix}_mix.mp3")
    assert os.path.exists(mix_mp3), f"Missing backup {mix_mp3}"

    if not os.path.exists(src_mix):
        tmp = src_mix + ".tmp.wav"
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", mix_mp3, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_f32le", tmp])
        os.replace(tmp, src_mix)

    if not spec["needs_bs"]:
        for stem, dst in (("guitar", src_gtr), ("violin", src_vln)):
            if not os.path.exists(dst):
                mp3 = os.path.join(BACKUP_DIR, f"{prefix}_{stem}.mp3")
                assert os.path.exists(mp3), f"Missing backup {mp3}"
                tmp = dst + ".tmp.wav"
                run_cmd(["ffmpeg", "-y", "-v", "error", "-i", mp3, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_f32le", tmp])
                os.replace(tmp, dst)
        return True

    if os.path.exists(src_gtr) and os.path.exists(src_vln):
        return True

    from bs_roformer import BSRoformer

    mix_stereo_wav = os.path.join(rdir, "mix_stereo.wav")
    if not os.path.exists(mix_stereo_wav):
        tmp = mix_stereo_wav + ".tmp.wav"
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", mix_mp3, "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", tmp])
        os.replace(tmp, mix_stereo_wav)

    mix, sr = sf.read(mix_stereo_wav, dtype="float32")
    assert sr == SR
    if mix.ndim == 1:
        mix = np.stack([mix, mix], axis=-1)
    total = mix.shape[0]
    chunk_len = 176400
    fade_len = 26460
    step = chunk_len - fade_len
    win = make_crossfade_window(chunk_len, fade_len)
    positions = list(range(0, max(1, total - fade_len), step))
    if positions[-1] + chunk_len < total:
        positions.append(max(0, total - chunk_len))

    cdir = os.path.join(rdir, "bs_chunks")
    os.makedirs(cdir, exist_ok=True)
    missing = [i for i in range(len(positions)) if not os.path.exists(os.path.join(cdir, f"c_{i:04d}.npy"))]

    if missing:
        if time.time() >= deadline:
            return False
        print(f"[BS-RoFormer] {prefix}: {len(missing)}/{len(positions)} chunks remaining ({total/sr:.1f}s, th={bs_threads})", flush=True)
        cfg = yaml.load(Path("/home/antigravity/models/sep/bs_violin.yaml").read_text(), Loader=yaml.UnsafeLoader)
        mcfg = dict(cfg["model"])
        mcfg["flash_attn"] = False
        model = BSRoformer(**mcfg)
        sd = torch.load("/home/antigravity/models/sep/bs_violin.ckpt", map_location="cpu", weights_only=False)
        if "state_dict" in sd:
            sd = sd["state_dict"]
        model.load_state_dict(sd, strict=True)
        model.eval()
        torch.set_num_threads(bs_threads)

        t_start = time.time()
        with torch.inference_mode():
            for done_i, idx in enumerate(missing, 1):
                if done_i > 1 and time.time() >= deadline:
                    rem = len(missing) - (done_i - 1)
                    print(f"[BS-RoFormer {prefix}] slice deadline reached; {rem}/{len(positions)} chunks remaining.", flush=True)
                    return False
                pos = positions[idx]
                seg = mix[pos : pos + chunk_len].T  # (2, L)
                L = seg.shape[1]
                if L < chunk_len:
                    seg = np.pad(seg, ((0, 0), (0, chunk_len - L)), mode="reflect")
                x = torch.from_numpy(np.ascontiguousarray(seg)).unsqueeze(0)
                y = model(x).numpy().reshape(2, -1)[:, :L].astype(np.float32)
                atomic_write_npy(os.path.join(cdir, f"c_{idx:04d}.npy"), y)
                if done_i == 1 or done_i % 4 == 0 or done_i == len(missing):
                    el = time.time() - t_start
                    eta = el / done_i * (len(missing) - done_i)
                    print(f"  [BS-RoFormer {prefix}] +{done_i}/{len(missing)} elapsed={el:.0f}s eta={eta:.0f}s", flush=True)

    out_v = np.zeros((2, total), dtype=np.float32)
    w_sum = np.zeros((1, total), dtype=np.float32)
    for idx, pos in enumerate(positions):
        y = np.load(os.path.join(cdir, f"c_{idx:04d}.npy"))
        L = y.shape[1]
        w = win[:L][None, :]
        out_v[:, pos : pos + L] += y * w
        w_sum[:, pos : pos + L] += w

    vln = (out_v / np.maximum(w_sum, 1e-6)).T
    gtr = mix - vln
    vln_m = vln.mean(axis=1).astype(np.float32)
    gtr_m = gtr.mean(axis=1).astype(np.float32)
    atomic_write_wav(src_vln, vln_m, SR)
    atomic_write_wav(src_gtr, gtr_m, SR)
    shutil.rmtree(cdir, ignore_errors=True)
    print(f"[BS-RoFormer] {prefix} DONE: gtr_rms={np.sqrt(np.mean(gtr_m**2)):.4f}, vln_rms={np.sqrt(np.mean(vln_m**2)):.4f}", flush=True)
    return True


_APOLLO_MODEL = None


def _get_apollo_model(threads: int):
    global _APOLLO_MODEL
    if _APOLLO_MODEL is None:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
        torch.set_num_threads(threads)
        import look2hear.models
        _APOLLO_MODEL = look2hear.models.BaseModel.from_pretrain(
            "/tmp/Apollo/pytorch_model.bin",
            sr=SR, win=20, feature_dim=256, layer=6,
        ).to("cpu").eval()
    return _APOLLO_MODEL


def run_apollo_stem(prefix: str, stem: str, chunk_seconds: float, overlap_seconds: float, pad_seconds: float, threads: int, deadline: float) -> str:
    from inference import chunk_starts, crossfade_weights, resolve_chunking

    rdir = os.path.join(WORK_DIR, prefix)
    src_wav = os.path.join(rdir, f"src_{stem}.wav")
    out_wav = os.path.join(rdir, f"apollo_{stem}.wav")
    if os.path.exists(out_wav):
        return "DONE"
    if not os.path.exists(src_wav):
        return "WAITING_SRC"

    y_np, sr = sf.read(src_wav, dtype="float32")
    assert sr == SR
    if y_np.ndim > 1:
        y_np = y_np.mean(axis=1)
    audio = torch.from_numpy(np.ascontiguousarray(y_np[None, None, :]))
    total_samples = audio.shape[-1]

    chunk_samples, overlap_samples, chunk_pad_samples = resolve_chunking(chunk_seconds, overlap_seconds, pad_seconds)
    starts = chunk_starts(total_samples, chunk_samples, overlap_samples)
    padded_chunk_samples = chunk_samples + 2 * chunk_pad_samples

    cdir = os.path.join(rdir, f"apollo_{stem}_chunks")
    os.makedirs(cdir, exist_ok=True)
    missing = [i for i in range(len(starts)) if not os.path.exists(os.path.join(cdir, f"c_{i:04d}.npy"))]

    if missing:
        if time.time() >= deadline:
            return "MORE_WORK"
        model = _get_apollo_model(threads)
        t_start = time.time()
        print(f"[Apollo] {prefix}/{stem}: {len(missing)}/{len(starts)} chunks left ({total_samples/sr:.1f}s, cs={chunk_seconds}s, ov={overlap_seconds}s, pad={pad_seconds}s, th={threads})", flush=True)
        with torch.inference_mode():
            for done_i, idx in enumerate(missing, 1):
                if time.time() >= deadline:
                    rem = len(missing) - (done_i - 1)
                    print(f"  [Apollo {prefix}/{stem}] deadline reached; {rem}/{len(starts)} chunks left.", flush=True)
                    return "MORE_WORK"
                start = starts[idx]
                end = min(start + chunk_samples, total_samples)
                valid_samples = end - start
                padded_start = max(0, start - chunk_pad_samples)
                if chunk_pad_samples and end == total_samples:
                    padded_start = max(0, total_samples - padded_chunk_samples)
                chunk = audio[..., padded_start : padded_start + padded_chunk_samples]
                if chunk.shape[-1] < padded_chunk_samples:
                    chunk = F.pad(chunk, (0, padded_chunk_samples - chunk.shape[-1]))
                out_c = model(chunk).detach().cpu()
                valid_start = start - padded_start
                valid_out = out_c[0, 0, valid_start : valid_start + valid_samples].numpy().astype(np.float32)
                atomic_write_npy(os.path.join(cdir, f"c_{idx:04d}.npy"), valid_out)
                el = time.time() - t_start
                eta = el / done_i * (len(missing) - done_i)
                print(f"  [Apollo {prefix}/{stem}] +{done_i}/{len(missing)} ({len(starts)-len(missing)+done_i}/{len(starts)}) el={el:.0f}s eta={eta:.0f}s", flush=True)

    output_sum = torch.zeros((1, 1, total_samples), dtype=torch.float32)
    weight_sum = torch.zeros((1, 1, total_samples), dtype=torch.float32)
    for idx, start in enumerate(starts):
        valid_out = torch.from_numpy(np.load(os.path.join(cdir, f"c_{idx:04d}.npy"))).view(1, 1, -1)
        valid_samples = valid_out.shape[-1]
        end = start + valid_samples
        weights = crossfade_weights(
            valid_samples, overlap_samples,
            fade_in=idx > 0, fade_out=idx < len(starts) - 1,
            dtype=torch.float32,
        )
        output_sum[..., start:end] += valid_out * weights
        weight_sum[..., start:end] += weights

    assert not torch.any(weight_sum <= 0), "Uncovered Apollo samples!"
    restored = (output_sum / weight_sum)[0, 0].numpy().astype(np.float32)
    assert np.isfinite(restored).all(), f"NaN/Inf in Apollo output for {prefix}/{stem}"
    atomic_write_wav(out_wav, restored, SR)
    shutil.rmtree(cdir, ignore_errors=True)
    print(f"[Apollo] {prefix}/{stem} DONE: rms={np.sqrt(np.mean(restored**2)):.4f}", flush=True)
    return "DONE"


def _apollo_worker(task):
    return run_apollo_stem(*task)


def master_and_bungee_stem(prefix: str, stem: str, force: bool = False):
    rdir = os.path.join(WORK_DIR, prefix)
    in_wav = os.path.join(rdir, f"apollo_{stem}.wav")
    master_wav = os.path.join(rdir, f"master_{stem}.wav")
    done_marker = os.path.join(rdir, f"bungee_{stem}_done.ok")
    if not force and os.path.exists(done_marker):
        return

    if force or not os.path.exists(master_wav):
        p1 = run_cmd([
            "ffmpeg", "-y", "-i", in_wav,
            "-af", "highpass=f=75:poles=2,loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ], capture=True)
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, re.S)
        if m:
            st = json.loads(m.group(0))
            af2 = (
                f"highpass=f=75:poles=2,"
                f"loudnorm=I=-16:TP=-1.5:LRA=11:linear=true:"
                f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
                f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
                f"offset={st['target_offset']}"
            )
        else:
            af2 = "highpass=f=75:poles=2,loudnorm=I=-16:TP=-1.5:LRA=11"
        tmp_w = master_wav + ".tmp.wav"
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", in_wav, "-ac", "1", "-ar", str(SR), "-af", af2, "-c:a", "pcm_f32le", tmp_w])
        os.replace(tmp_w, master_wav)

    y, sr = sf.read(master_wav, dtype="float32")
    assert sr == SR
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.clip(y, -0.99, 0.99).astype(np.float32)
    orig_dur = len(y) / sr

    mp3_100 = os.path.join(MEDIA_DIR, f"{prefix}_{stem}.mp3")
    tmp_100 = mp3_100 + ".tmp.mp3"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", master_wav, "-ac", "1", "-ar", str(SR), "-b:a", "96k", tmp_100])
    os.replace(tmp_100, mp3_100)

    y_in = np.ascontiguousarray(y[:, None], dtype=np.float32)
    for lbl, _rk, spd, br in SLOW_SPECS:
        out_mp3 = os.path.join(MEDIA_DIR, f"{prefix}_{stem}_{lbl}.mp3")
        bg = Bungee(sr, 1, speed=float(spd), pitch=1.0)
        bg.preroll()
        y_out = bg.process(y_in)
        if y_out.ndim > 1:
            y_out = y_out[:, 0]
        target_n = int(round(len(y) / spd))
        if len(y_out) > target_n:
            y_out = y_out[:target_n]
        elif len(y_out) < target_n:
            y_out = np.pad(y_out, (0, target_n - len(y_out)))
        y_out = np.clip(y_out, -0.99, 0.99).astype(np.float32)
        tmp_bw = os.path.join(rdir, f"bungee_{stem}_{lbl}.tmp.wav")
        sf.write(tmp_bw, y_out, sr, subtype="FLOAT")
        tmp_mp3 = out_mp3 + ".tmp.mp3"
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", tmp_bw, "-ac", "1", "-ar", str(SR), "-b:a", br, tmp_mp3])
        os.replace(tmp_mp3, out_mp3)
        os.remove(tmp_bw)

        p_dur = float(run_cmd([
            "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out_mp3
        ], capture=True).stdout.strip())
        exp_dur = orig_dur / spd
        assert abs(p_dur - exp_dur) < 0.25, f"Duration mismatch {out_mp3}: got {p_dur:.3f}s vs exp {exp_dur:.3f}s"

    Path(done_marker).write_text("ok\n")
    rms = float(np.sqrt(np.mean(y ** 2)))
    print(f"[Master+Bungee] {prefix}/{stem} DONE: orig_dur={orig_dur:.2f}s, rms={rms:.4f}", flush=True)


def patch_recordings_and_index(prefixes_done: set):
    if not prefixes_done:
        return
    rec_path = os.path.join(REPO, "data/recordings.js")
    raw = Path(rec_path).read_text(encoding="utf-8")
    m = re.match(r"^(window\.__PRACTICE_RECORDINGS__\s*=\s*)([\s\S]*?)(;?\s*)$", raw)
    assert m, "Unexpected recordings.js format"
    prefix_js, body_js, suffix_js = m.group(1), m.group(2), m.group(3)
    recs = json.loads(body_js)

    by_id = {s["id"]: s["prefix"] for s in RECORDING_SPECS}
    patched = 0
    for rec in recs:
        pfx = by_id.get(rec["id"])
        if pfx not in prefixes_done:
            continue
        rec["audio"] = {stem: f"media/{pfx}_{stem}.mp3?v={CACHE_VER}" for stem in STEMS}
        rec["audioSlow"] = {
            stem: {rk: f"media/{pfx}_{stem}_{lbl}.mp3?v={CACHE_VER}" for lbl, rk, _spd, _br in SLOW_SPECS}
            for stem in STEMS
        }
        patched += 1

    new_js = prefix_js + json.dumps(recs, separators=(",", ":")) + (suffix_js or ";\n")
    tmp_js = rec_path + ".tmp"
    Path(tmp_js).write_text(new_js, encoding="utf-8")
    os.replace(tmp_js, rec_path)

    idx_path = os.path.join(REPO, "index.html")
    html = Path(idx_path).read_text(encoding="utf-8")
    new_v = "1797200000"
    html2, n = re.subn(r'data/recordings\.js\?v=\d+', f'data/recordings.js?v={new_v}', html, count=1)
    assert n == 1, "Could not find recordings.js cache-buster in index.html"
    Path(idx_path).write_text(html2, encoding="utf-8")
    print(f"[Patch] Updated {patched} recordings ({sorted(prefixes_done)}) in recordings.js (?v={new_v})", flush=True)


def print_status_table(specs):
    print("\n=== PROGRESS SUMMARY ===", flush=True)
    all_done = True
    ready_prefixes = set()
    for spec in specs:
        p = spec["prefix"]
        rdir = os.path.join(WORK_DIR, p)
        src_ok = all(os.path.exists(os.path.join(rdir, f"src_{st}.wav")) for st in STEMS)
        if not src_ok and spec["needs_bs"]:
            cdir = os.path.join(rdir, "bs_chunks")
            n_bs = len(os.listdir(cdir)) if os.path.isdir(cdir) else 0
            src_lbl = f"bs:{n_bs}c"
        else:
            src_lbl = "OK" if src_ok else "pending"
        st_lbls = []
        rec_done = True
        for st in STEMS:
            if os.path.exists(os.path.join(rdir, f"bungee_{st}_done.ok")):
                st_lbls.append(f"{st}:MP3")
            elif os.path.exists(os.path.join(rdir, f"apollo_{st}.wav")):
                st_lbls.append(f"{st}:APOLLO")
                rec_done = False
            else:
                cdir = os.path.join(rdir, f"apollo_{st}_chunks")
                nc = len(os.listdir(cdir)) if os.path.isdir(cdir) else 0
                st_lbls.append(f"{st}:{nc}c")
                rec_done = False
        if rec_done:
            ready_prefixes.add(p)
        else:
            all_done = False
        print(f"  {p:15s} | src={src_lbl:8s} | " + "  ".join(st_lbls), flush=True)
    print(f"STATUS: {'ALL_DONE' if all_done else 'MORE_WORK'}", flush=True)
    return all_done, ready_prefixes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated recording prefixes to process (default: all 6)")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker processes for Apollo")
    ap.add_argument("--threads", type=int, default=1, help="PyTorch threads per Apollo worker")
    ap.add_argument("--bs-threads", type=int, default=2, help="PyTorch threads for BS-RoFormer")
    ap.add_argument("--chunk-seconds", type=float, default=8.0)
    ap.add_argument("--overlap-seconds", type=float, default=0.4)
    ap.add_argument("--pad-seconds", type=float, default=0.6)
    ap.add_argument("--max-seconds", type=float, default=380.0, help="Soft slice deadline (keeps well under 600s cap)")
    ap.add_argument("--patch-only", action="store_true")
    args = ap.parse_args()

    wanted = [x.strip() for x in args.only.split(",") if x.strip()]
    specs = [s for s in RECORDING_SPECS if not wanted or s["prefix"] in wanted]
    assert specs, f"No recordings matched --only={args.only}"

    if args.patch_only:
        patch_recordings_and_index({s["prefix"] for s in specs})
        return

    os.makedirs(WORK_DIR, exist_ok=True)
    deadline = time.time() + args.max_seconds

    # Stage 1: Prepare source WAVs (including BS-RoFormer for tom & margaret1)
    for spec in specs:
        ok = prepare_source_wavs(spec, bs_threads=args.bs_threads, deadline=deadline)
        if not ok:
            break

    # Stage 2: Run Apollo on any ready stems whose output isn't complete yet
    if time.time() < deadline:
        apollo_tasks = []
        for spec in specs:
            p = spec["prefix"]
            rdir = os.path.join(WORK_DIR, p)
            for stem in STEMS:
                if os.path.exists(os.path.join(rdir, f"src_{stem}.wav")) and not os.path.exists(os.path.join(rdir, f"apollo_{stem}.wav")):
                    apollo_tasks.append((p, stem, args.chunk_seconds, args.overlap_seconds, args.pad_seconds, args.threads, deadline))
        if apollo_tasks:
            if args.workers > 1 and len(apollo_tasks) > 1:
                ctx = mp.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                    list(ex.map(_apollo_worker, apollo_tasks))
            else:
                for t in apollo_tasks:
                    if time.time() >= deadline:
                        break
                    _apollo_worker(t)

    # Stage 3 & 4: Immediately master + Bungee any completed Apollo stems
    for spec in specs:
        p = spec["prefix"]
        rdir = os.path.join(WORK_DIR, p)
        for stem in STEMS:
            if os.path.exists(os.path.join(rdir, f"apollo_{stem}.wav")) and not os.path.exists(os.path.join(rdir, f"bungee_{stem}_done.ok")):
                master_and_bungee_stem(p, stem)

    # Stage 5: Patch any fully completed recordings
    all_done, ready_prefixes = print_status_table(specs)
    if ready_prefixes:
        patch_recordings_and_index(ready_prefixes)


if __name__ == "__main__":
    main()
