"""Extract a clean traditional fiddle-melody chord skeleton from isolated violin stems.

Uses:
  1. Top-line pitch tracking (librosa.pyin) + upper-register CQT to reduce open-string
     fiddle drone bias (e.g. Tom Anderson's open D/A double-stops).
  2. Beat-accent weighting (notes on/near strong beats count more than passing 16ths).
  3. Repeat-phrase pooling (matches repeated A/B sections across the tune via fiddle
     chroma similarity so repeated bars share consistent harmony).
  4. Viterbi smoothing over half-bar slots to yield a clean session-style chord chart.
  5. Peerie Willie harmonic-family mapping: converts a skeleton chord into a gentle
     per-grip log-prior nudge (stronger on downbeats, lighter on passing beats) that
     never overrides clear guitar audio + hand evidence.
"""
import json
import os
import numpy as np
import librosa

PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Scale-degree skeleton chord templates relative to tonic (major or minor).
# Each entry: (label_suffix, root_offset_from_tonic, chord_tone_offsets, tone_weights, prior)
MAJOR_SKELETON_SPEC = [
    ("maj", 0,  [0, 4, 7],     [1.00, 0.92, 0.80],  0.04),  # I
    ("maj", 5,  [5, 9, 0],     [1.00, 0.92, 0.80],  0.03),  # IV
    ("maj", 7,  [7, 11, 2, 5], [1.00, 0.90, 0.82, 0.45], 0.03),  # V / V7
    ("m",   9,  [9, 0, 4],     [1.00, 0.88, 0.80],  0.01),  # vi
    ("m",   2,  [2, 5, 9],     [1.00, 0.88, 0.80],  0.01),  # ii
    ("m",   4,  [4, 7, 11],    [1.00, 0.88, 0.80], -0.01),  # iii
    ("maj", 10, [10, 2, 5],    [1.00, 0.92, 0.82],  0.01),  # bVII (classic Shetland/Scottish!)
    ("maj", 2,  [2, 6, 9, 0],  [1.00, 0.88, 0.80, 0.40], -0.03),  # II7 (V/V)
]

MINOR_SKELETON_SPEC = [
    ("m",   0,  [0, 3, 7],     [1.00, 0.92, 0.82],  0.05),  # i
    ("m",   5,  [5, 8, 0],     [1.00, 0.90, 0.80],  0.03),  # iv
    ("maj", 7,  [7, 11, 2, 5], [1.00, 0.90, 0.82, 0.45], 0.03),  # V / V7
    ("maj", 3,  [3, 7, 10],    [1.00, 0.90, 0.80],  0.03),  # bIII
    ("maj", 10, [10, 2, 5],    [1.00, 0.90, 0.80],  0.03),  # bVII
    ("maj", 8,  [8, 0, 3],     [1.00, 0.88, 0.80],  0.02),  # bVI
    ("m",   7,  [7, 10, 2],    [1.00, 0.88, 0.80],  0.01),  # v (natural minor)
]


def _chord_label(root_pc, qual):
    r = PC_NAMES[root_pc % 12]
    return r if qual == "maj" else f"{r}m"


def build_skeleton_templates(key_pc, is_minor=False):
    spec = MINOR_SKELETON_SPEC if is_minor else MAJOR_SKELETON_SPEC
    out = []
    for qual, roff, toffs, twts, prior in spec:
        rpc = (key_pc + roff) % 12
        pcs = [(key_pc + x) % 12 for x in toffs]
        out.append({
            "name": _chord_label(rpc, qual),
            "root_pc": rpc,
            "qual": qual,
            "pcs": pcs,
            "wts": twts,
            "prior": prior,
            "degree_off": roff,
            "is_minor_key": is_minor,
        })
    return out


def extract_melody_pc_frames(violin_mp3, sr=22050, hop=256):
    """Return (times, pc_mat [12 x T]) emphasizing the active melody line over drones."""
    y, _ = librosa.load(violin_mp3, sr=sr)
    # 1) Upper-register CQT (D4..E7) suppresses low open-string D/G drones slightly
    cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("G3"), n_bins=48, bins_per_octave=12))
    n_frames = cqt.shape[1]
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0][:n_frames]

    # Fold CQT into 12 pitch classes, weighting upper octaves (A4+ above open D4/A4 drones)
    cqt_pc = np.zeros((12, n_frames), dtype=np.float64)
    for b in range(cqt.shape[0]):
        midi = 55 + b  # G3 = 55
        pc = midi % 12
        # Give slightly higher weight to melody register (E4..E6) vs low drone strings
        oct_w = 1.25 if midi >= 64 else (1.0 if midi >= 59 else 0.75)
        cqt_pc[pc] += cqt[b] * oct_w
    # Subtract the slow median floor per pitch class (removes persistent open-string drones!)
    drone_floor = np.percentile(cqt_pc, 25, axis=1, keepdims=True)
    cqt_nodrone = np.maximum(0.0, cqt_pc - 0.55 * drone_floor)

    # 2) Monophonic top-line pitch via pyin (captures the actual bowed melody note cleanly!)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=librosa.note_to_hz("G3"), fmax=librosa.note_to_hz("E7"),
        sr=sr, hop_length=hop, frame_length=2048,
    )
    pyin_pc = np.zeros((12, n_frames), dtype=np.float64)
    for t_i in range(min(n_frames, len(f0))):
        if np.isfinite(f0[t_i]) and voiced_prob[t_i] > 0.25:
            midi_f = librosa.hz_to_midi(f0[t_i])
            pc_lo = int(np.floor(midi_f)) % 12
            frac = midi_f - np.floor(midi_f)
            w = float(voiced_prob[t_i]) * float(rms[t_i] ** 0.5)
            pyin_pc[pc_lo, t_i] += w * (1.0 - frac)
            pyin_pc[(pc_lo + 1) % 12, t_i] += w * frac

    # Normalize each stream per frame and blend (60% pyin melody + 40% drone-reduced CQT)
    cqt_n = cqt_nodrone / (np.sum(cqt_nodrone, axis=0, keepdims=True) + 1e-8)
    pyin_n = pyin_pc / (np.sum(pyin_pc, axis=0, keepdims=True) + 1e-8)
    has_pyin = (np.sum(pyin_pc, axis=0, keepdims=True) > 1e-6).astype(np.float64)
    pc_mat = has_pyin * (0.60 * pyin_n + 0.40 * cqt_n) + (1.0 - has_pyin) * cqt_n
    # Weight frames by RMS loudness so silences/bow lifts don't pollute
    pc_mat = pc_mat * (rms[None, :] ** 0.7)

    # Also return raw chroma for repeat-section matching
    chroma_raw = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)[:, :n_frames]
    return times, pc_mat, chroma_raw, sr, hop


def _slot_pc_vec(pc_mat, sr, hop, t0, t1, beat_times=None):
    """Aggregate melody pitch-class distribution over [t0, t1], weighting strong beats."""
    i0 = max(0, int(round(t0 * sr / hop)))
    i1 = min(pc_mat.shape[1], int(round(t1 * sr / hop)))
    if i1 <= i0:
        return np.ones(12) / 12.0
    seg = pc_mat[:, i0:i1]
    if beat_times:
        # Mild accent boost (+35%) near downbeats/quarter-note onsets inside the slot
        n = i1 - i0
        w = np.ones(n, dtype=np.float64)
        fr_ts = (np.arange(i0, i1) * hop) / float(sr)
        for bt in beat_times:
            w += 0.35 * np.exp(-0.5 * ((fr_ts - bt) / 0.08) ** 2)
        v = np.sum(seg * w[None, :], axis=1)
    else:
        v = np.sum(seg, axis=1)
    s = float(np.sum(v))
    return v / (s + 1e-8) if s > 1e-8 else np.ones(12) / 12.0


def _score_template(v, tmpl):
    pcs = tmpl["pcs"]
    wts = tmpl["wts"]
    # Chord-tone match (weighted fraction of melody energy inside chord)
    in_sum = sum(v[p] * w for p, w in zip(pcs, wts))
    # Crucial: penalize notes that clash a semitone with root/3rd, and mildly penalize other out-tones
    clash = 0.0
    for p in range(12):
        if p in pcs:
            continue
        # Semitone clash against root or 3rd is a strong signal against this chord
        if any(min((p - cp) % 12, (cp - p) % 12) == 1 for cp in pcs[:2]):
            clash += v[p] * 0.95
        elif any(min((p - cp) % 12, (cp - p) % 12) == 1 for cp in pcs[2:]):
            clash += v[p] * 0.45
        else:
            clash += v[p] * 0.25
    # Root + 3rd presence bonus (prevents chord from winning on 5th alone)
    core = v[pcs[0]] + 0.9 * v[pcs[1]]
    return 1.35 * in_sum + 0.35 * core - clash + tmpl["prior"]


def extract_tune_skeleton(rec, violin_mp3, key_fn):
    """Extract half-bar chord skeleton for every measure in rec.

    key_fn(measure_num) -> (key_pc, is_minor)
    Returns:
      slots: list of dicts {m, half (0 or 1), t0, t1, chord, root_pc, qual,
                            second, margin, top_notes, key_pc, is_minor, probs}
      by_m_half: dict[(m_num, half)] -> slot
    """
    times, pc_mat, chroma_raw, sr, hop = extract_melody_pc_frames(violin_mp3)
    measures = rec["measures"]

    # Build half-bar slots for every measure
    slots = []
    for m in measures:
        bts = m["beats"]
        n_q = len(bts) // 2
        kpc, is_min = key_fn(m["num"])
        if n_q >= 4:
            # Split into beats 1-2 (half=0) and beats 3-4 (half=1)
            t_mid = bts[4]["t"]
            b0 = [bts[0]["t"], bts[2]["t"]]
            b1 = [bts[4]["t"], bts[6]["t"]]
            slots.append({"m": m["num"], "half": 0, "t0": m["start"], "t1": t_mid, "bt": b0, "key_pc": kpc, "is_minor": is_min})
            slots.append({"m": m["num"], "half": 1, "t0": t_mid, "t1": m["end"], "bt": b1, "key_pc": kpc, "is_minor": is_min})
        else:
            b_all = [bts[i]["t"] for i in range(0, len(bts), 2)]
            slots.append({"m": m["num"], "half": 0, "t0": m["start"], "t1": m["end"], "bt": b_all, "key_pc": kpc, "is_minor": is_min})

    # Compute melody pitch-class vector per slot
    slot_vecs = [_slot_pc_vec(pc_mat, sr, hop, sl["t0"], sl["t1"], sl["bt"]) for sl in slots]

    # Pool repeated bars across the recording (bars with high fiddle chroma cosine sim >= 0.88)
    bar_chroma = {}
    for m in measures:
        i0 = max(0, int(round(m["start"] * sr / hop)))
        i1 = min(chroma_raw.shape[1], int(round(m["end"] * sr / hop)))
        if i1 - i0 < 4:
            continue
        # Resample bar chroma to 24 fixed frames so slightly different tempos still align
        idx = np.linspace(i0, i1 - 1, 24).astype(int)
        v = chroma_raw[:, idx].flatten()
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-6:
            bar_chroma[m["num"]] = v / nrm

    pooled_vecs = [v.copy() for v in slot_vecs]
    for i, sl in enumerate(slots):
        mi = sl["m"]
        if mi not in bar_chroma:
            continue
        vi = bar_chroma[mi]
        acc = slot_vecs[i].copy()
        w_tot = 1.0
        for j, sl2 in enumerate(slots):
            if j == i or sl2["half"] != sl["half"]:
                continue
            mj = sl2["m"]
            if abs(mj - mi) < 2 or mj not in bar_chroma:
                continue
            if sl2["key_pc"] != sl["key_pc"] or sl2["is_minor"] != sl["is_minor"]:
                continue
            sim = float(np.dot(vi, bar_chroma[mj]))
            if sim >= 0.87:
                w = 0.55 * ((sim - 0.85) / 0.15)
                acc += w * slot_vecs[j]
                w_tot += w
        pooled_vecs[i] = acc / w_tot

    # Run Viterbi smoothing per contiguous key segment
    seg_start = 0
    while seg_start < len(slots):
        kpc = slots[seg_start]["key_pc"]
        is_min = slots[seg_start]["is_minor"]
        seg_end = seg_start + 1
        while seg_end < len(slots) and slots[seg_end]["key_pc"] == kpc and slots[seg_end]["is_minor"] == is_min:
            seg_end += 1

        tmpls = build_skeleton_templates(kpc, is_min)
        n_st = len(tmpls)
        T = seg_end - seg_start
        emit = np.zeros((T, n_st), dtype=np.float64)
        for ti in range(T):
            v = pooled_vecs[seg_start + ti]
            for si, tmpl in enumerate(tmpls):
                emit[ti, si] = _score_template(v, tmpl)

        # Transition matrix: prefer staying on same chord within a bar, gentle penalty for changing
        dp = np.full((T, n_st), -1e9, dtype=np.float64)
        back = np.zeros((T, n_st), dtype=np.int32)
        dp[0] = emit[0]
        for ti in range(1, T):
            same_bar = (slots[seg_start + ti]["m"] == slots[seg_start + ti - 1]["m"])
            stay_bonus = 0.05 if same_bar else 0.02
            for sj in range(n_st):
                best_sc = -1e9
                best_pi = 0
                for si in range(n_st):
                    tr = stay_bonus if si == sj else 0.0
                    # Natural cadential resolution bonus (V -> I, IV -> I, IV -> V, bVII -> I)
                    di = tmpls[si]["degree_off"]
                    dj = tmpls[sj]["degree_off"]
                    if not same_bar:
                        if di == 7 and dj == 0:
                            tr += 0.08  # V -> I across barline
                        elif di == 10 and dj == 0:
                            tr += 0.05  # bVII -> I across barline
                        elif di == 5 and dj in (0, 7):
                            tr += 0.04  # IV -> I or IV -> V
                    sc = dp[ti - 1, si] + tr + emit[ti, sj]
                    if sc > best_sc:
                        best_sc = sc
                        best_pi = si
                dp[ti, sj] = best_sc
                back[ti, sj] = best_pi

        path = [0] * T
        path[-1] = int(np.argmax(dp[-1]))
        for ti in range(T - 2, -1, -1):
            path[ti] = int(back[ti + 1, path[ti + 1]])

        for ti in range(T):
            sl = slots[seg_start + ti]
            v = pooled_vecs[seg_start + ti]
            si = path[ti]
            # Softmax probabilities from emission scores for confidence/margin
            e_row = emit[ti]
            order = np.argsort(e_row)[::-1]
            sec_i = int(order[1]) if int(order[0]) == si else int(order[0])
            top_notes = [PC_NAMES[p] for p in np.argsort(v)[::-1][:3] if v[p] > 0.10]
            sl["chord"] = tmpls[si]["name"]
            sl["root_pc"] = tmpls[si]["root_pc"]
            sl["qual"] = tmpls[si]["qual"]
            sl["pcs"] = tmpls[si]["pcs"]
            sl["second"] = tmpls[sec_i]["name"]
            sl["margin"] = float(e_row[si] - e_row[sec_i])
            sl["top_notes"] = top_notes
            sl["melody_pc"] = v.tolist()

        seg_start = seg_end

    by_m_half = {(sl["m"], sl["half"]): sl for sl in slots}
    return slots, by_m_half


MAJ_QUALS = {"", "6", "6/9", "maj7", "maj9", "7", "9", "13", "7b9", "7#9", "7b5", "7#5", "aug"}
DOM_QUALS = {"7", "9", "13", "7b9", "7#9", "7b5", "7#5"}
MIN_QUALS = {"m", "m6", "m6/9", "m7", "m9", "m7b5", "m(maj7)"}


def skeleton_grip_bias(grip, slot, beat_sub, strength=0.45):
    """Compute a gentle Peerie-Willie-aware log-prior nudge for a grip given a fiddle skeleton slot.

    Rules:
      1. Positive gentle nudge (+strength on strong beats 1/3, +0.45*strength on weak beats)
         for chords in the skeleton's harmonic family (same root, relative minor/major, V7-dim7).
      2. Normal diatonic chords of the tune's key (I, ii, iii, IV, V, vi, bVII) are NEVER penalized
         (so moves like A -> D -> A/C# inside an A bar or Em -> Bm -> A stay completely free).
      3. Non-diatonic clash guard: if a non-diatonic chord puts a foreign note a half-step away
         from a strong note the fiddle is ACTUALLY bowing in this half-bar (e.g. F natural in
         Fmaj7 against fiddle F#, or Ab against fiddle A), apply a gentle clash penalty
         (except classic Peerie Willie dim7 / secondary-dominant passing chords on weak beats).
    """
    if slot is None:
        return 0.0
    is_strong = beat_sub in ("1", "3")
    w = strength * (1.0 if is_strong else 0.45)

    sk_root = slot["root_pc"]
    sk_qual = slot["qual"]  # 'maj' or 'm'
    key_pc = slot["key_pc"]
    is_minor_key = slot["is_minor"]
    g_root = grip["root_pc"] % 12
    g_pcs = set(grip["pcs"])
    g_qual = grip.get("quality", "")

    # 1. Exact harmonic family match (same root, compatible mode: D, D6, Dmaj7, D7, D/F#, D9)
    if g_root == sk_root:
        if sk_qual == "maj" and g_qual in MAJ_QUALS:
            return +1.00 * w
        if sk_qual == "m" and g_qual in MIN_QUALS:
            return +1.00 * w
        # Parallel minor/major (e.g. Gm6 on G skeleton — classic Peerie Willie move!)
        if sk_qual == "maj" and g_qual in MIN_QUALS:
            return +0.15 * w

    # 2. Relative minor/major substitution (e.g. Bm on D, Em/Em6 on G, D on Bm, G on Em)
    rel_pc = (sk_root - 3) % 12 if sk_qual == "maj" else (sk_root + 3) % 12
    if g_root == rel_pc:
        if (sk_qual == "maj" and g_qual in MIN_QUALS) or (sk_qual == "m" and g_qual in MAJ_QUALS):
            return +0.55 * w

    # 3. Diminished substitution for V7 (e.g. C#dim7 / Edim7 / Gdim7 on A skeleton!)
    if g_qual == "dim7":
        v7_dim_roots = {(sk_root + 4) % 12, (sk_root + 7) % 12, (sk_root + 10) % 12, (sk_root + 1) % 12}
        if g_root in v7_dim_roots:
            return +0.30 * w
        return 0.0

    # 4. Never penalize diatonic chords of the key (including Shetland bVII!)
    if is_minor_key:
        scale_pcs = {(key_pc + x) % 12 for x in (0, 2, 3, 5, 7, 8, 10, 11)}
    else:
        scale_pcs = {(key_pc + x) % 12 for x in (0, 2, 4, 5, 7, 9, 10, 11)}

    foreign_pcs = g_pcs - scale_pcs
    if not foreign_pcs:
        return 0.0

    # 5. Classic Peerie Willie passing chromatic chords (e.g. F#7 = V/vi, E7 = V/V, Gm6 = iv6)
    sec_dom_roots = {(key_pc + x) % 12 for x in (2, 4, 9, 11)}
    if not is_strong and ((g_qual in DOM_QUALS and g_root in sec_dom_roots) or (g_qual in ("m6", "m6/9") and g_root == (key_pc + 5) % 12)):
        return 0.0

    # 6. Check if any foreign pitch class in this chord clashes by a semitone with an active fiddle note
    mel_pc = slot.get("melody_pc")
    if mel_pc:
        clash_energy = 0.0
        for fp in foreign_pcs:
            clash_energy += float(mel_pc[(fp - 1) % 12]) + float(mel_pc[(fp + 1) % 12])
        if clash_energy >= 0.16:
            return -min(0.85, 1.8 * clash_energy) * (1.0 if is_strong else 0.70)
    return 0.0


def load_or_extract_skeleton(cache_path, rec, violin_mp3, key_fn):
    """Load cached fiddle skeleton JSON or extract and cache it."""
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            slots = json.load(f)
    else:
        slots, _ = extract_tune_skeleton(rec, violin_mp3, key_fn=key_fn)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(slots, f)
    by_m_half = {(sl["m"], sl["half"]): sl for sl in slots}
    return slots, by_m_half


def get_clip_skeleton_bias_fns(cache_path, rec, violin_mp3, key_fn, all_beats, strength=0.50):
    """Return (by_m_half, list_of_bias_fns) aligned 1-to-1 with all_beats."""
    _, by_m_half = load_or_extract_skeleton(cache_path, rec, violin_mp3, key_fn)
    fns = []
    for b in all_beats:
        half = 0 if b["sub"] in ("1", "1&", "2", "2&") else 1
        sl = by_m_half.get((b["m"], half)) or by_m_half.get((b["m"], 0))
        sub = b["sub"]
        fns.append(lambda g, _sl=sl, _sub=sub, _st=strength: skeleton_grip_bias(g, _sl, _sub, strength=_st))
    return by_m_half, fns


if __name__ == "__main__":
    REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    with open(os.path.join(REPO, "data/recordings.js"), "r", encoding="utf-8") as f:
        raw = f.read()
    recs = json.loads(raw[len("window.__PRACTICE_RECORDINGS__ = "):raw.rindex("]") + 1])

    # 1. Tom Anderson (D Major)
    rec_tom = recs[0]
    slots_t, _ = extract_tune_skeleton(
        rec_tom,
        os.path.join(REPO, "media/tom_violin.mp3"),
        key_fn=lambda mn: (2, False),
    )
    print("=== TOM ANDERSON FIDDLE SKELETON (D Major) ===")
    by_m = {}
    for sl in slots_t:
        by_m.setdefault(sl["m"], []).append(sl)
    for mn in sorted(by_m):
        parts = " | ".join(f"h{sl['half']+1}:{sl['chord']:4s}({','.join(sl['top_notes']):8s})" for sl in by_m[mn])
        print(f"  M{mn:2d}: {parts}")

    # 2. Skinner Set 1 (A Major M1..M66, Bb Major M67..M84)
    rec_sk = recs[1]
    slots_s, _ = extract_tune_skeleton(
        rec_sk,
        os.path.join(REPO, "media/margaret1_violin.mp3"),
        key_fn=lambda mn: (10, False) if mn >= 67 else (9, False),
    )
    print("\n=== SKINNER SET 1 FIDDLE SKELETON (sk1 M24..M36 & sk2 M60..M75) ===")
    by_ms = {}
    for sl in slots_s:
        by_ms.setdefault(sl["m"], []).append(sl)
    for mn in list(range(24, 37)) + list(range(60, 76)):
        if mn in by_ms:
            parts = " | ".join(f"h{sl['half']+1}:{sl['chord']:4s}({','.join(sl['top_notes']):8s})" for sl in by_ms[mn])
            ktag = "Bb" if mn >= 67 else "A "
            print(f"  M{mn:2d} [{ktag}]: {parts}")
