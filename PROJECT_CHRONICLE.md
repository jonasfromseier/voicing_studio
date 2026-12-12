# Voicing Studio — Complete Engineering & Musical Chronicle

> **Live Practice Studio:** <https://jonasfromseier.github.io/voicing_studio/>  
> **Hosted Diagnostic Tools:** [Chord A/B Evaluator](https://jonasfromseier.github.io/voicing_studio/ab.html) · [Boom-Chik Boundary Inspector](https://jonasfromseier.github.io/voicing_studio/boundaries.html) · [30-Second Lab](https://jonasfromseier.github.io/voicing_studio/lab/)  
> **Repository:** `https://github.com/jonasfromseier/voicing_studio`  
> **Timeline Covered:** December 5–12, 2026 (`99` commits, `219ef06` → `e5bc1fb`)

---

## Table of Contents

1. [Executive Summary & Headline Metrics](#1-executive-summary--headline-metrics)
2. [End-to-End System Architecture](#2-end-to-end-system-architecture)
3. [Complete Recording & Media Inventory](#3-complete-recording--media-inventory)
4. [Video Restoration, Gimbal Neck-Lock & Sync Auditing](#4-video-restoration-gimbal-neck-lock--sync-auditing)
5. [Neural Audio Restoration, Slow-Down & Beat Boundary Precision](#5-neural-audio-restoration-slow-down--beat-boundary-precision)
6. [Multimodal Voicing Detection Engine (3D Vision + Neural Audio + Musical Flow + Fiddle Skeleton)](#6-multimodal-voicing-detection-engine)
7. [Quantitative Evaluation & Independent Benchmarks](#7-quantitative-evaluation--independent-benchmarks)
8. [Soundslice-Style Practice Studio Web App (`index.html`)](#8-soundslice-style-practice-studio-web-app-indexhtml)
9. [Complete 99-Commit Chronology & Major Bug Postmortems](#9-complete-99-commit-chronology--major-bug-postmortems)
10. [Repository File Map, Reproducibility & Roadmap](#10-repository-file-map-reproducibility--roadmap)

---

## 1. Executive Summary & Headline Metrics

**Voicing Studio** is a browser-based, Soundslice-style transcription and practice studio built to reverse-engineer and study **Peerie Willie Johnson's** Shetland jazz-swing rhythm guitar accompaniment (alongside **Django Reinhardt** for gypsy-jazz comparison) from degraded archival BBC television and 1999 VHS school-concert footage.

Transcribing Peerie Willie is uniquely challenging because:
1. **Archival source quality is harsh:** blurry 1990s VHS / 720p BBC broadcast video with camera panning, motion blur, blown-out white hand highlights, and low-bitrate mono audio where fiddle dominates guitar.
2. **Guitar technique is dense and non-standard:** rapid **boom-chik** bass-plus-chord vamping at `108–140 BPM` (`~4` chord events per second), thumb-over 3- and 4-string swing shells (`6-4-3` voicings with muted A string), chromatic passing diminished chords, rootless inversions, and walking bass lines under traditional Scottish/Shetland fiddle melodies.
3. **Audio alone cannot determine fretboard grips, and video alone cannot determine muted strings:** accurate transcription requires fusing **3D hand pose estimation**, **polyphonic neural guitar-to-MIDI transcription**, **per-beat visual motion gating**, **clip-wide musical voice-leading**, and **fiddle melody harmonic context**.

### Headline Project Metrics (as of `e5bc1fb`, Dec 12, 2026)

| Category | Metric | Value |
|---|---|---|
| **Repository** | Total commits | **99** (`219ef06` → `e5bc1fb`) |
| **Media Library** | Total assets (`media/`) | **101 files** (~1.0 GB): `72` MP3 stems, `5` full videos, `9` HD close-ups, `9` AI-enhanced close-ups, `6` clean-neck textures |
| **Recordings** | Active practice recordings | **6** (`386` total bars, `3,060` eighth-note beats) |
| **Voicing Coverage** | Solved beat-level voicings | **`320` beats** across `44` bars (`tom.json`: `104` beats / `15` bars; `sk1.json`: `216` beats / `29` bars across `sk1` + `sk2`) |
| **Grip Repertoire** | Playable chord shapes | **`1,273` grips** across `38` families including **`22/22`** documented Peerie Willie shapes transposed frets `1–14` |
| **Joint A+V Benchmark** | Kaggle UT-Austin (62 chords) | **`93.5%` Top-1 (`58/62`)**, **`98.4%` Top-3**, **`100.0%` Top-5** |
| **Audio-Only Benchmark** | GuitarSet Jazz Comping (6 players) | **`87.7%` Top-1** / **`98.8%` Top-3** (`93.8%` with clip-wide musical flow on 81 in-dict chords; `55.8%` on all 208 incl. out-of-dict) |
| **Audio Quality** | Neural restoration & slow-speed | **BS-RoFormer + Apollo 44.1 kHz + Bungee** at `100% / 75% / 50% / 25%` across all 6 recordings (`Mix / Guitar / Fiddle`) |
| **Video Sync** | Every-frame A/V & AI-vs-Real audit | **`0` flagged drift windows** across all 9 HD/AI clips; **`12 ms`** browser PLL sync lock |
| **UI Alignment** | Vertical chord diagram vs beat column | **`<= 0.5 px`** horizontal error across `360 px`–`1280 px` viewports; **`0` console errors**, **`0` mobile overflow** |

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    RAW["Archival Video & Audio<br/>(BBC 720p / 1999 VHS / 1937 Django)"] --> SEP["1. Neural Audio Pipeline<br/>BS-RoFormer Violin Sep + Apollo 44.1kHz<br/>Loudnorm -16 LUFS + Bungee 75/50/25%"]
    RAW --> VID["2. Video Restoration Pipeline<br/>Highlight Recovery + FlashVSR+ 4x<br/>Kling O1 Pro AI + SAM2 Hand Masks"]

    SEP --> BEAT["3. Beat & Boundary Grid<br/>5ms Attack-Foot Spectrogram Snapping<br/>Musical Barline Alignment"]
    SEP --> AMT["4. Neural Guitar-to-MIDI Trio<br/>guitar-gaps 0.45 + guitar-fl 0.30<br/>Basic Pitch ONNX 0.25"]
    SEP --> FID["5. Fiddle Chord Skeleton<br/>pyin Top-Line + Drone Floor Removal<br/>Repeat Pooling + Viterbi Half-Bars"]

    VID --> NECK["6. Canonical Neck-Lock & Tracking<br/>12-TET 0..20 Fret Homography<br/>Aspect-Locked ECC + Zero-Seam Stitching"]
    NECK --> WILOR["7. 3D Hand Pose (WiLoR)<br/>21 Keypoints Projected to Fretboard u,v<br/>Optical-Flow BOOM/CHIK Motion Gate"]

    BEAT --> SOLVER
    AMT --> SOLVER["8. Joint Probabilistic Voicing Solver<br/>1,273-Grip Peerie Willie & La Pompe Dict<br/>Stage 1: Motion-Gated BOOM+CHIK Fusion<br/>Stage 2: Clip-Wide Forward-Backward Flow<br/>Stage 3: Fiddle Skeleton Tie-Breaker"]
    FID --> SOLVER
    WILOR --> SOLVER

    SOLVER --> JSON["Static Site Data<br/>data/recordings.js + data/voicings/*.json<br/>data/hands/*.json + media/*"]
    NECK --> JSON
    SEP --> JSON

    JSON --> APP["9. Soundslice-Style Web App (index.html)<br/>60fps Neck-Lock Canvas + PLL Audio Sync<br/>Vertical Beat-Aligned Diagrams + 6-Line TAB<br/>Interactive Voicing Editor & A-B Looper"]
```

---

## 3. Complete Recording & Media Inventory

All six recordings live in [`data/recordings.js`](data/recordings.js) (`window.__PRACTICE_RECORDINGS__`) with 3-stem neural audio (`mix`, `guitar`, `violin`) at 4 speeds (`100%`, `75%`, `50%`, `25%`) = **72 MP3 stems** total.

| # | ID & Title | Key / Meter | Dur | Bars | Beats | HD & AI Close-Up Clips (`t0..t1`) | Voicing Data | Notes & Special Audits |
|---|---|---|---|---:|---:|---|---|---|
| **1** | `tom_anderson_auld_resting_chair`<br/>*Tom Anderson & Peerie Willie* | D Major · 4/4 (`120 BPM`) | `57.5s` | `28` | `216` | `tom_hd_w1` (`9.5–26.2s`, gimbal)<br/>`tom_hd_w2` (`46.0–55.5s`, gimbal) | [`tom.json`](data/voicings/tom.json)<br/>`104` beats (`M5–M13`, `M23–M28`) | Source: YouTube `Xq5JBSu5tqY` (`01:48–02:45`, fast D-major Shetland reel in duo with Peerie Willie). Fixed live 3-beat turnarounds in `M4` & `M20` so B1 `M13` lands dead-on `24.811s` and B2 `M21` locks on `40.356s`. |
| **2** | `margaret_robertson_set1`<br/>*Skinner March, Strathspey & Reel* | A Maj → D Min / B♭ (`108 BPM`) | `184.5s` | `84` | `660` | `margaret1_hd_w1` (`57.0–84.7s`, canon)<br/>`margaret1_hd_w2` (`129.5–163.0s`, canon) | [`sk1.json`](data/voicings/sk1.json)<br/>`216` beats (`M24–M36` + `M60–M75`) | Source: Anderson High School concert 1999 (`youtu.be/oMvqwl6N-s8`, `05:25`). March Bar 1 aligned to `1.71s` (32-bar March); Bar 26 gap fixed; `sk2` handles key modulation at `M67`. |
| **3** | `margaret_robertson_set2`<br/>*Tom and Jerry* | A Maj / F♯m (`117 BPM`) | `119.0s` | `55` | `438` | `margaret2_hd_w1` (`51.5–70.0s`, canon) | Ready (`tj_ai.json` masks done) | Full close-up extended to `51.5–70.0s` with canonical Kling AI + FlashVSR+ 4×. |
| **4** | `margaret_robertson_reels`<br/>*Opening Reel Set* | D–G–D | `165.0s` | `72` | `572` | `margaret_reels_hd_w1a` (`33.0–45.0s`)<br/>`margaret_reels_hd_w1b` (`53.0–62.5s`)<br/>`margaret_reels_hd_w2` (`142.5–161.5s`) | Ready (`r1a/r1b/r2_ai.json` done) | Fixed `0.85`-fret squish on W1a and fine-snapped W2 onto exact fret wires. |
| **5** | `margaret_robertson_jigs`<br/>*Three-Jig Set* | 6/8 D–G–D | `118.0s` | `50` | `400` | `margaret_jigs_hd_w1` (`101.5–115.5s`) | Ready (`jig_ai.json` done) | Restored missing opening `36s` (`15:38–16:14`) in commit `3fd4194` with full neural audio & re-synced HD tracks. |
| **6** | `django_reinhardt_alabamy_bound`<br/>*Django Reinhardt & Grappelli* | G Major (`140 BPM`) | `173.6s` | `97` | `774` | Audio-only (1937 Paris recording) | Audio reference | 3-stem BS-RoFormer + Apollo + Bungee slow-speed stems for *la pompe* rhythm study. |

---

## 4. Video Restoration, Gimbal Neck-Lock & Sync Auditing

### 4.1 Physical Fretboard Geometry & Sub-Fret Tracking
- **12-TET Fret Spacing:** Every guitar neck is parameterized in normalized fretboard coordinates $(u, v)$ where $u(f) = 1 - 2^{-f/12}$ maps exact physical fret positions $f \in [0, 20]$ (nut $= 0$, body joint $= 14$, upper tongue $= 20$) and $v \in [0, 1]$ spans Low E6 ($v = 0$) to High e1 ($v = 1$) across a tapered trapezoidal fretboard (`wNut`, `w12`).
- **From Hand Keyframes to 25/30fps Lock:**
  1. Hand-labeled exact fret-wire keyframes across all 9 HD close-up clips using [`lab/fret_labeler.html`](lab/fret_labeler.html) (`1ff419b`, `e8d8c67`).
  2. Mathematically locked all 15 physical fret-wire brightness peaks (frets `0–14`) (`ce939ec`), then calibrated full `0..20` fretboards with true `6 mm` perspective-projected circular inlays (`615bf80`, `f8dcfcb`).
  3. Upgraded from 10fps Brownian-bridge interpolation (`0.04–0.07` fret error) to native **25/30fps hand-masked ECC tracking** (`501a184`, `d0e99b6`).
  4. **Aspect-Ratio Lock Fix (`6682692`):** Solved an intermittent ECC squash bug on `sk1` where the neck briefly narrowed and snapped back by enforcing a strict physical aspect-ratio lock + rigid anchor width (`W_anc`) fallback.

### 4.2 Upscaling & AI Video Restoration Shootout
We systematically tested and rolled out three generations of visual restoration across all **9 HD close-up clips**:
1. **Highlight-Crease Recovery (`0fe221a`):** Pre-processing pass to recover clipped white highlights on Peerie Willie's fingers so finger creases stay distinct before upscaling.
2. **Real-ESRGAN 4× → FlashVSR+ Base 4× (`af2d276`, `65e30ba`, `029e60b`, `3f8a2a0`):** Upgraded all 9 close-ups to native 25/30fps `960×540` `FlashVSR+ Base 4×` (the non-AI sharpened HD stream, toggled via `AI` button).
3. **Kling O1 Pro AI + SAM2 Hand Masks (`14ef7de`, `426df39`, `8993afa`, `c1d51f4`):**
   - Generated clean, temporally coherent AI-restored close-ups (`*_hd_*_ai.mp4`) across all 9 clips, keeping both the non-AI gimbaled HD stream and the Kling AI stream toggleable with one tap.
   - Extracted per-frame **SAM2** hand segmentation masks (`data/hands/*.json`, `16` files covering both HD and AI streams).
4. **Canonical Gimbal-Frozen AI & Artifact Eradication:**
   - **Canonical Neck-Lock (`b3c6b62`):** Warped all 7 Margaret AI clips into a single frozen horizontal canonical neck pose (`aiCanonPose`), eliminating all camera shake and breathing.
   - **Two-Tone VHS Bleed Erasure (`c6f8432`):** Erased residual VHS hand/neck bleed-through behind Kling hands using exact Kling `aiHand` polygons.
   - **Zero-Double-Hand Seam Stitching & Ghost-Gated Resampling (`7a4d0e1`, `b5b9a7b`):** Eliminated double-hand ghosting at chunk stitch seams (e.g., `sk1` Bars 27–28) by replacing cross-fades with hard seam cuts aligned to stationary frames + optical-flow ghost gating.

### 4.3 Strict Every-Frame A/V & AI-vs-Real Sync Auditing
Because frame sync between **Audio ↔ Main Video ↔ HD Video ↔ AI Video ↔ Fret Overlay** is mission-critical:
- **Bar 30 Drift Fix (`b5d3e5b`):** Caught and fixed a localized drift around `sk1` Bar 30 by regenerating a dedicated `4.8s` Kling chunk, achieving **`0` flagged drift windows** in `audit_all9_sync.py` across all 9 clips.
- **1-Second GOP Encoding (`66b7cb1`):** All streaming MP4s use 1-second keyframe intervals (`GOP = fps`) for instant, accurate seeking on mobile Safari/Chrome.
- **Browser PLL Sync Lock (`93a022b`, `79e271e`):** Tightened the browser clock loop (`requestVideoFrameCallback` + `12 ms` deadband, `160 ms` seek threshold, instant `onseeked` resume) so the AI neck, non-AI neck, audio playhead, and TAB stay frame-locked at every speed (`25%`–`100%`).

---

## 5. Neural Audio Restoration, Slow-Down & Beat Boundary Precision

### 5.1 Why Standard Slow-Down Failed & The Option 4 Neural Pipeline (`7ac8908`)
Browser `playbackRate = 0.25` / `0.50` produces metallic phase-vocoder smearing on archival mono guitar/fiddle recordings, making fast voicings hard to hear by ear. After a 4-way neural audio shootout (`sk1_neural_audio_shootout.html`), we built and rolled out **`upgrade_all_audio.py`** across **all 6 recordings** (`72` MP3 stems):

1. **Dedicated Violin Source Separation (BS-RoFormer):** Uses `BS-RoFormer` dedicated violin model to isolate the fiddle stem (`*_violin.mp3`) and cleanly subtract it (`mix - violin = guitar`) for Tom & Margaret Set 1, preserving guitar bass and strum transients far better than generic 4-stem separators (which smear acoustic guitar and fiddle together).
2. **Neural Music Restoration (`JusperLee/Apollo`, 44.1 kHz):** Restores high-frequency harmonic clarity, pick attack, and bandwidth lost in 1990s VHS / low-bitrate YouTube compression, processed in padded overlapping chunks with resumable checkpointing.
3. **Broadcast Loudness & Cleanup:** Gentle `75 Hz` highpass filter (removing stage rumble without hurting low `E2 = 82.4 Hz`) + 2-pass linear `loudnorm` (`-16 LUFS`, `-1.5 dBTP`).
4. **Bungee Neural Time-Stretching (`75%`, `50%`, `25%`):** Pre-renders crystal-clear mono MP3 slow-speed stems (`96k` at 100%, `64k` at 75%/50%, `48k` at 25%) for all 3 stems (`mix`, `guitar`, `violin`) across all 6 recordings so slow playback has zero metallic artifacts even at `25%` speed!

### 5.2 Beat Grids, Spectrogram Attack-Foot Snapping & Musical Bar Alignment
- **Spectrogram Bleed Discovery (`1da268c`, `78d4cae`, `143d82d`):** Auditioning individual boom/chik audio slices revealed that even `30–60 ms` of beat-boundary error caused the tail of the previous boom/chik to bleed into the next beat's audio analysis.
  - Built a **5 ms spectrogram onset attack-foot snapper** (`boundaries.json`) so every boom and chik window starts right at the clean transient attack foot and ends before the next attack.
  - Published the interactive WebAudio **[Boom-Chik Boundary Inspector (`boundaries.html`)](https://jonasfromseier.github.io/voicing_studio/boundaries.html)** to visually inspect spectrograms and audition individual beats before re-running voicing detection.
- **Musical Barline Audits:**
  - **Skinner Set 1 (`71af0ae`, `f76c0e0`):** Fixed a Bar 26 measure gap and aligned March Bar 1 cleanly to the true `1.71s` downbeat (exact 32-bar March).
  - **Three-Jig Set (`3fd4194`):** Restored the missing first `36s` (`15:38–16:14`) and re-aligned all 50 bars.
  - **Tom Anderson (`4d06cdb`):** Discovered via fiddle-melody self-similarity (`89%–98%` bar-to-bar match) that Tom plays two live **3-beat turnarounds** (`M4: 7.09–8.64s` and `M20: 38.72–40.36s`), which caused the old uniform 4/4 grid to slip 1 beat late through A2 & B1 before snapping back on B2 (`40.36s`). Re-aligned all **28 bars** (recovering the first 2 beats of Bar 1 at `1.045s`) with zero inter-bar gaps so **Bar 13 (`B1`) lands dead-on `24.811s` (`D`)** and **Bar 21 (`B2`) stays locked on `40.356s`**.

---

## 6. Multimodal Voicing Detection Engine

The voicing detector evolved from early CQT + 2D hand-blob prototypes into a **4-component Bayesian multimodal solver** (`poc_grip_solver_sk1.py` + `neural_amt.py` + `fiddle_skeleton.py`):

### 6.1 Grip Repertoire (`1,273` Playable Shapes + Peerie Willie Style Bias)
- Built programmatically in `build_playable_grip_dictionary()` (`poc_grip_solver_sk1.py`):
  - **Core CAGED, Swing & Gypsy-Jazz *La Pompe* Shapes (`142e145`):** `e_thumb`, `e_shell`, `a_shell`, `a_6`, `c_form`, `c_9`, `c_m6`, `c_m7`, `d_form`, `d_tri`, `g_form`, `pompe_69`, `pompe_9`, `pompe_13`, `pompe_m6`, `pompe_m9`, `pompe_aug`, `pompe_alt`, `slash_5`, `slash_inv`, `slash_min`, `open`, `open_slash`, `bar`, `e_barre`.
  - **All `22/22` Documented Peerie Willie Shapes (`25cb5a9`):** Added every shape from the Peerie Willie chord reference doc transposed across frets `1–14`, including:
    - 3-note thumb-over passing diminished (`dim_th3`, e.g., `x` muted A string) and A-string `dim7` (`dim_a`)
    - Rootless 1st-inversion dominant 7th (`slash_7_3_rl`, e.g. `A7/C# = x-4-5-6-5-x` using `root_pc_override`)
    - Open `Em6` (`0-x-2-0-2-x` with `root_s = 0` in `open_swing`)
    - Guarded **parallel tenths** (`tenth`, 2-note thumb+finger double-stops)
- **Gentle Peerie Willie Style Bias (`c4aefaf`, `apply_peerie_willie_style_bias`):**
  - Gives **`+0.35`** log-prior tie-breaker to all `240` transposed Peerie Willie doc grips and **`-0.20`** to stiff `79` 5/6-string movable barres.
  - Enabled **only** on Peerie Willie recordings (`solve_full_sk1.py`, `solve_sk2_and_tom.py`); independent benchmarks remain 100% neutral.

### 6.2 3D Hand Vision Scorer (`WiLoR` V5c → V6, `1ef9d90`, `dca8418`, `8aff649`)
- Runs **WiLoR** (`wilor_mini` MANO 3D hand pose estimator) on each beat's gimbal/canonical crop to obtain 21 3D hand keypoints, projected via the inverse fretboard homography $H^{-1}$ into exact fretboard coordinates `(fret, string_v)` for fingers `T, 1, 2, 3, 4`.
- **Multi-Fingering Evaluation:** Scores every valid physical fingering of each grip (e.g., thumb-over vs index-barre vs middle-finger bass) and takes the best fingering.
- **Pure `>1`-Fret Pairwise Ordering Constraint (`dca8418`):** Enforces that when WiLoR clearly sees one finger more than `1` fret ahead of or behind another finger along the neck, candidate grips violating that physical left-to-right finger order are cleanly penalized.
- **V6 Open-String Rule & Visibility Weighting (`8aff649`):**
  - Only penalizes an open string (`fret == 0`) if an **unassigned** (or flat-barre) finger clearly on the fretboard past the nut (`f_c >= 0.55`) sits directly on that string — preventing unfair penalties against open chords (`A7`, `D`, `Em6`, `C`)!
  - Down-weights visual score when a finger is heavily occluded (`vw = max(0.25, 1 - 5 * max(0, -0.45 - min_v))`).

### 6.3 Neural Guitar-to-MIDI Trio Audio Engine (`neural_amt.py`, `3bc9c2c`, `adfcc9e`)
Runs three pretrained polyphonic guitar transcription models on the cleaned BS-RoFormer+Apollo 100%-speed guitar stem and ensembles their 88-key frame & onset probability matrices:
1. **Xavier Riley High-Res Acoustic Guitar (`guitar-gaps.pth`):** trained on GAPS + GuitarSet (`weight = 0.45`)
2. **Xavier Riley Acoustic Guitar (`guitar-fl.pth`):** trained on François Leduc fingerstyle (`weight = 0.30`)
3. **Spotify Basic Pitch ONNX (`nmp.onnx`):** general polyphonic AMT (`weight = 0.25`)

**Scoring (`score_grip_neural_amt`):**
- **Bernoulli MIDI Log-Likelihood** over guitar range MIDI `40..76` (`E2..E5`), clipped to `[0.06, 0.94]`, rewarding sounded grip notes with high AMT probability and penalizing strong heard notes missing from the grip.
- **Lowest-Note Bass Pitch Scorer:** Uses dedicated bass-band MIDI probabilities (`P_bass_midi`) especially on `boom` beats to nail exact slash inversions (`D/F#`, `A/C#`, `D7/A`, `G/B`, `E7/Ab`).
- **Two-Voice Guard for Parallel Tenths (`25cb5a9`):** Because 2-note tenths otherwise exploit single-note boom beats, `family == "tenth"` carries `prior = -0.85` and requires **both** voices `>= 0.30` with `-0.90` penalty per strong sounding 3rd pitch class.

### 6.4 Two-Stage Joint Probabilistic Solver + Fiddle Skeleton Prior
1. **Stage 1 — Visual Motion-Gated BOOM↔CHIK Grip Lock (`06634e1`, `142e145`):**
   - Computes dense optical flow (`p90_fl`, `med_df`) over the masked hand region between every consecutive `BOOM` and `CHIK` frame.
   - **HOLD (`s_still >= 0.50`):** Fuses `BOOM` bass audio + `CHIK` treble audio (`fuse_boom_chik_amt`) and locks both beats into a **single shared chord node** so bass and chord notes combine to reveal the complete voicing!
   - **SOFT (`0.15 <= s_still < 0.50`):** Soft bidirectional message passing.
   - **MOVE (`s_still < 0.15`):** Beats remain independent so fast bass/chord changes are never smeared.
2. **Stage 2 — Clip-Wide Exact Forward-Backward Musical Flow (`8aff649`):**
   - Runs exact Forward-Backward inference across all logical chord nodes in a clip using cross-beat hand stillness, chromatic/walking bass step bonuses, passing `dim7` resolution walks, and classic swing/folk cadences (`V7 → I`, `ii → V`, `I → IV`).
3. **Stage 3 — Fiddle Melody Chord Skeleton Prior (`e5bc1fb`, `fiddle_skeleton.py`):**
   - Extracts a half-bar session chord chart straight from the isolated violin stem (`librosa.pyin` top melody + drone-floor subtraction + strong-beat weighting + repeat-section pooling + Viterbi smoothing).
   - **Extracted Tom Skeleton (D Major):**
     - `M5–M8`: `| A–G | A–G | A–G | A–G |` · `M9–M12`: `| D | D | G | G |`
     - `M13–M20` & `M21–M28` (B part): `| D–A | D | D–A | D–A | G–C | A–D | G–C | D |`
   - **Extracted Skinner Skeleton (`sk1` A Maj / `sk2` A Maj → D Min):**
     - `M24–M36`: `| Bm–A | A | A–E | A | A | A | A | A–D | A | A | A | D–G | A |`
     - `M60–M66`: `| A | D–E | A | F#m–E | A | E–A | A |` → `M67–M75`: `| Dm | C–Dm | Dm | C | Dm–Gm | Dm–Am | Dm–Bb | Bb | Bb |`
   - Acts as a gentle tie-breaker (`strength = 0.45` on strong beats `1, 3`; `0.45×` on weak beats): rewards the skeleton chord & its Peerie Willie family (`maj/6/maj7/7/9/slash`, relative minor/major, `V7-dim7`), **never penalizes normal diatonic chords** (`I, ii, iii, IV, V, vi, bVII`), and gently penalizes out-of-key half-step clashes against strong active fiddle notes.

---

## 7. Quantitative Evaluation & Independent Benchmarks

Every major solver upgrade was validated against **two independent external gold-standard datasets** (never tuned blindly on Peerie Willie alone):

### 7.1 Kaggle UT-Austin Guitar Chord Video + Audio Benchmark (`eval_ut_joint_av.py`)
- **Dataset:** 62 labeled guitar chords across Clips `18–23` with synced 44.1 kHz audio + camera video + exact fretboard homographies.

| Configuration | Top-1 Accuracy | Top-3 Accuracy | Top-5 Accuracy | Notes |
|---|---:|---:|---:|---|
| Vision-only (WiLoR V5c) | — | — | — | Upgraded from baseline WiLoR via multi-fingering + pairwise ordering (`1ef9d90`) |
| Joint A+V (V6 + A2 Fixes, `8aff649`) | **`93.5%` (`58/62`)** | **`98.4%`** | **`100.0%`** | Fair V6 open-string rule + visibility weighting + calibrated A2 Bernoulli audio |
| + Peerie Willie Doc Grips & Guarded Tenths (`25cb5a9`) | **`93.5%` (`58/62`)** | **`98.4%`** | **`100.0%`** | Zero regression across expanded `1,273`-grip repertoire |

### 7.2 GuitarSet Hexaphonic Jazz Comping Benchmark (`eval_guitarset_goldens.py`)
- **Dataset:** Exact hexaphonic string/fret JAMS ground-truth across **6 different jazz guitarists** (`3× Jazz1-130-D_comp`, `3× Jazz3-150-C_comp`, `208` total chord strikes, `81` in-dictionary grips).

| Configuration | In-Dict Top-1 (`n=81`) | In-Dict Top-3 | All-208 Top-1 | Notes |
|---|---:|---:|---:|---|
| Neural Trio + Bernoulli + Bass (`adfcc9e`, single-frame) | `87.7%` | **`98.8%`** | `55.8%` | Huge jump over legacy CQT & uncalibrated Basic Pitch |
| + Clip-Wide Musical Flow (`8aff649`) | **`93.8%`** | **`98.8%`** | — | Forward-Backward voice-leading across consecutive comping strikes |
| + Peerie Willie Doc Grips & Guarded Tenths (`25cb5a9`) | **`87.7%` / `93.8%` Flow** | **`98.8%`** | `55.8%` | Two-voice tenth guard recovered `0` stolen chords (down from `8` unguarded) |

### 7.3 Hosted Interactive Evaluation Pages
- **[`ab.html`](ab.html) (`260c9fa`, `143d82d`):** WebAudio-powered side-by-side chord auditioner allowing real-ear listening tests between vision-heavy vs audio-boosted solver configs on live clips.
- **[`boundaries.html`](boundaries.html) (`78d4cae`):** Sample-accurate spectrogram & WebAudio beat-slice auditor showing exact boom/chik start and end boundaries (`data/boundaries.json`).

---

## 8. Soundslice-Style Practice Studio Web App (`index.html`)

Built as a zero-dependency single-page app ([`index.html`](index.html), `3,723` lines, `151 KB`) optimized for both desktop (`1280px+`) and mobile (`360px–430px`):

### 8.1 Video Stage & Neck-Lock Renderer
- **60fps Canvas Stage (`drawStage`):** Preserves strict `1:1` pixel aspect ratio (`89437b8`), runs atomic `requestVideoFrameCallback` neck-lock gimbal stabilization (`79e271e`, `bce10e8`), and switches seamlessly between full-frame video, HD close-up, and Kling AI close-up (`AI` dock pill).
- **Video Zoom (`Full` | `Neck` | `Hand`):** Dynamic neck-welded crop that stays locked onto Peerie Willie's fretting hand even during wide two-shots (`5b7bf32`, `9592c37`).
- **Streamlined View Menu (`22ac011`, `87ce020`):** Cleaned up experimental clutter (removed Finger X-Ray, Neon, Spotlight, False Colour, Frame Step, and redundant dock buttons); defaulted **Fret Markers** to `OFF` (`OFF → Numbers → Grid`).

### 8.2 Vertical Beat-Aligned Chord Diagrams, 6-Line TAB & Rhythm Notation
- **Engraved Rhythm Staff (`drawBarWaveform`):** Pure white Soundslice-style bars with beamed eighth-note pairs (filled `●` Boom noteheads + `×` Chik noteheads), variable bar lengths (`2/4`, `3/4`, `4/4`, `6/8`), orange playhead needle, and Soundslice draggable sub-bar / multi-bar **A–B loop handles** (`87854cf`).
- **6-Line Guitar TAB:** Crisp monospace fret numbers knocked out over the 6 string lines directly under each beat, colored orange when active and emerald green when user-edited.
- **Classic Vertical Beat-Aligned Chord Diagrams (`ffea210`, `4312a71`, `e6c15f8`):**
  - Low E6 left → High e1 right, nut at top, frets descending, symmetric `46×51` SVG viewBox (grid `x=11..35`, center `23 = W/2`, rendered `34×38`).
  - [`layoutChordStrip`](index.html#L2465-L2525) aligns every chord grid center within **`<= 0.5 px`** of its exact beat & TAB column across all screen widths (`360px`–`1280px`).
  - Automatic **staggered second lane + vertical hairline connector stems** prevent adjacent cards from ever overlapping on rapid eighth-note changes while keeping normal bars compact on a single row.
- **Interactive Voicing Dropdown & Fretboard Editor (`71af0ae`, `ffea210`):**
  - Tap any chord diagram to open the voicing popover (`#popVoicing`) with Top-4 ranked solver candidates, an interactive vertical fretboard editor (tap strings/frets to toggle notes, `▲`/`▼` shift window, auto-chord-naming), and instant `localStorage` persistence.
- **Audio & Loop Controls:**
  - Instant `100% / 75% / 50% / 25%` neural slow-speed selector, `Mix / Guitar / Fiddle` 3-stem toggle, combined **Loop dropdown (`🔁 ▾`)** with top `Loop ON/OFF` toggle + `1b / 2b / 4b / A–B` modes (plus `Space` play/pause and `L` loop keyboard shortcuts).

---

## 9. Complete 99-Commit Chronology & Major Bug Postmortems

### Era-by-Era Timeline

| Dates | Commits | Major Milestone |
|---|---|---|
| **Dec 5–6** | `219ef06` → `e24b3e6` (`15` commits) | Initial GitHub Pages streaming app, 30s lab (`v13`), 1s-GOP + PLL A/V sync lock, Soundslice-style engraved rhythm sheet, 10fps Brownian-bridge fret tracking across 3 videos. |
| **Dec 7** | `89437b8` → `1ce8b26` (`27` commits) | Added *Opening Reels* & *Three-Jig Set* (6 recordings total), 25/30fps GPU neck-welded gimbal (`Full/Neck/Hand`), hand-labeled `0–14` fret-wire peak locks across all 9 HD clips, **Real-ESRGAN 4× → FlashVSR+ Base 4×**, Highlight-Crease Recovery, draggable A–B loop box, Optical Finger X-Ray experiments. |
| **Dec 8–9** | `fd236ae` → `5772853` (`14` commits) | Full `0..20` ECC tracking + `6 mm` physical inlays, **Kling O1 Pro AI** rollout across all **9/9 HD close-ups**, **Canonical Gimbal-Frozen AI** (`aiCanonPose`), two-tone VHS hand-bleed erasure, SAM2 hand masks. |
| **Dec 10–11** | `71af0ae` → `142e145` (`17` commits) | Integrated TAB + chord diagrams + interactive voicing editor, fixed `sk1` neck-narrowing ECC squash & March Bar 1 (`1.71s`), restored missing `36s` of *Three-Jig Set*, **BS-RoFormer + Apollo + Bungee** neural audio across all 6 recordings, **zero-double-hand stitching & Bar 30 sync fix** (`0` drift across all 9 clips), **WiLoR 3D + Motion-Gated BOOM↔CHIK + Neural Guitar-to-MIDI Trio + Bernoulli/Bass + La Pompe 1,193 grips** validated on **GuitarSet** & **UT-Austin**. |
| **Dec 12** | `260c9fa` → `e5bc1fb` (`14` commits) | Hosted `ab.html` & `boundaries.html`, 5ms spectrogram attack-foot snapping, **V6+A2 (`93.5%` UT-Austin) + Clip-Wide Musical Flow (`93.8%` GuitarSet)**, all **22/22 Peerie Willie doc shapes + guarded tenths + style bias**, UI controls cleanup, **symmetric vertical beat-aligned chord diagrams (`<= 0.5px`)**, **Tom Anderson 28-bar alignment (`B1 Bar 13 @ 24.81s`)**, and **Fiddle Melody Chord Skeleton Prior**. |

### Key Bugs Squashed & Lessons Learned

| Bug / Failure Mode | Root Cause | Fix & Commit |
|---|---|---|
| **Mobile video freeze / seek loop** | Rapid `currentTime` writes while decoding long-GOP MP4s | Re-encoded 1s-GOP MP4s + `12ms` PLL deadband + `onseeked` resume (`66b7cb1`, `4ca7125`, `93a022b`) |
| **Two-tone VHS ghost hands & double-hand seams** | Blending old VHS pixels / cross-fading Kling chunks during fast hand moves | Erased VHS neck/hand behind exact `aiHand` polygons + hard stationary-frame seam cuts + ghost-gated resampling (`c6f8432`, `7a4d0e1`, `b5b9a7b`) |
| **Kling neck suddenly narrowing mid-clip** | Unconstrained affine ECC drifting horizontally under finger occlusion | Added physical aspect-ratio lock + rigid `W_anc` width fallback (`6682692`) |
| **`sk1` Bar 30 AI/Real drift** | Accumulated chunk timing offset in long Kling rollout | Dedicated `4.8s` Bar 30 Kling chunk + mandatory every-frame sync audit (`b5d3e5b`) |
| **Previous boom/chik bleeding into next beat** | Nominal beat grid boundaries missed true transient attack feet by `30–60 ms` | 5 ms spectrogram attack-foot snapping + WebAudio `boundaries.html` inspector (`1da268c`, `78d4cae`, `143d82d`) |
| **2-note parallel tenths stealing 8 GuitarSet chords** | Single-note bass booms scored high on 2-note grips without full-chord penalty | Added two-voice audio guard (`p_lo, p_hi >= 0.30`, `-0.90` extra-PC penalty) + `prior = -0.85` (`25cb5a9`) |
| **Vertical chord grid shifted `+6–11 px` right of beat** | Asymmetric SVG margins (`xL=19, xR=51, W=56` → grid center `35 != 28`) | Symmetric `46×51` SVG (`xL=11, xR=35`, center `23 = W/2`) → `<= 0.5 px` error (`e6c15f8`) |
| **Tom Anderson off by 1 beat on B1 (`24.81s`)** | Two live 3-beat turnarounds (`M4`, `M20`) slipped fixed 4/4 grid by `-1` beat twice | Re-aligned to 28 musical bars (3/4 bars at `M4`, `M20`; recovered Bar 1 `1.045s`) (`4d06cdb`) |
| **Fiddle skeleton bonus silently returning `0.0`** | Checked `grip["family"]` (shape name like `c_form`) instead of `grip["quality"]` | Switched to exact `grip["quality"]` sets (`MAJ_QUALS`, `MIN_QUALS`, `dim7`) (`e5bc1fb`) |

---

## 10. Repository File Map, Reproducibility & Roadmap

### Repository Structure (`/home/antigravity/voicing-studio`)

```text
voicing-studio/
├── index.html                   # Main Soundslice-style Practice Studio SPA (3,723 lines)
├── ab.html                      # Hosted WebAudio Chord A/B Evaluator
├── boundaries.html              # Hosted Sample-Accurate Spectrogram Boom-Chik Inspector
├── PROJECT_CHRONICLE.md         # This complete engineering & musical chronicle
├── README.md                    # Quickstart & original 30s-lab architecture overview
├── requirements.txt             # Python dependencies for pipeline reproduction
├── run_pipeline.py              # CLI runner for the legacy 30s-lab pipeline
├── data/
│   ├── recordings.js            # All 6 recordings: measures, beats, boardTracks, hdClips, audioSlow
│   ├── voicings/
│   │   ├── tom.json             # Tom Anderson voicings (tom1 + tom2, 104 beats, D Major)
│   │   └── sk1.json             # Margaret Skinner voicings (sk1 + sk2, 216 beats, A Maj / D Min)
│   ├── hands/                   # 16 SAM2 hand-mask JSONs (hd + ai across all 9 close-up clips)
│   ├── ab_eval.json             # Data bundle for ab.html
│   └── boundaries.json          # Spectrogram attack-foot boundary data for boundaries.html
├── media/                       # 101 files: 72 neural MP3 stems (4 speeds x 3 stems x 6 recs),
│                                # 5 full MP4s, 9 FlashVSR+ HD MP4s, 9 Kling AI MP4s, 6 clean necks
├── lab/                         # Original 30s standalone lab + fret_labeler.html + audit proofs
└── pipeline/                    # End-to-end media extraction, audio analysis, tracking & verification scripts
    └── experiments/             # serve_voicing_studio.py, sync diagnostics, Playwright verifiers
```

### Verification Checklist (Standard Before Every Push)
Every production change to `index.html`, `data/recordings.js`, or `data/voicings/*.json` is verified locally with headless **Playwright** (`verify_tom_sk2_pw.py` / `verify_sk1_tab_pw.py`) against a threaded local HTTP server:
1. `0` console errors, `0` uncaught page errors, `0` HTTP `>= 400` responses.
2. `0 px` horizontal overflow across mobile (`360px`, `390px`, `412px`) and desktop (`1280px`).
3. Vertical chord grid center alignment `<= 0.5 px` vs beat noteheads & TAB columns, with `0` overlapping or clipped cards.
4. Visual screenshot inspection of both mobile and desktop layouts.

### Natural Next Steps (Roadmap)
1. **Roll out voicing detection to the remaining 5 HD+AI close-up clips:** *Tom and Jerry* (`tj`, `51.5–70.0s`), *Opening Reels* (`r1a`, `r1b`, `r2`), and *Three-Jig Set* (`jig`, `101.5–115.5s`) — all already have canonical AI video, SAM2 hand masks, and BS-RoFormer+Apollo+Bungee audio ready on disk.
2. **Audio-only voicing detection for full recordings & Django:** Extend the Neural Guitar-to-MIDI Trio + Fiddle Skeleton + Musical Flow solver (audio-only mode, `87.7%–93.8%` on GuitarSet) to fill in chords on wide-shot bars where close-up hand video isn't available, and on *Django Reinhardt — Alabamy Bound*.
3. **Export / Share User Voicing Edits:** Add JSON export/import (or URL-encoded state) for user-edited voicings currently stored in `localStorage`, so verified human corrections can be folded straight back into `data/voicings/*.json`.
4. **Access Gate (Optional):** Add lightweight client-side password / Cloudflare Access protection if sharing privately beyond public GitHub Pages.
