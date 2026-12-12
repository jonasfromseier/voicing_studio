# Voicing Studio — Peerie Willie Johnson & Django Reinhardt

An interactive Soundslice-style guitar voicing study player and **joint audio + computer-vision transcription pipeline** built to transcribe and study Shetland rhythm guitar pioneer **Peerie Willie Johnson** (and **Django Reinhardt**).

- **Agent / Developer Handoff Guide (start here!):** [**`AGENT_HANDOFF.md`**](AGENT_HANDOFF.md) *(runnable commands using bundled WiLoR + Neural AMT + Fiddle caches in `pipeline/v2/`, user rules, and verified musical anchors)*
- **Complete Up-to-Date Engineering Chronicle (99 commits, Dec 5–12, 2026):** [**`PROJECT_CHRONICLE.md`**](PROJECT_CHRONICLE.md) *(covers all 6 recordings, BS-RoFormer + Apollo + Bungee neural audio, FlashVSR+ 4× & Kling O1 Pro AI neck-lock video, WiLoR 3D + Neural Guitar-to-MIDI Trio + Fiddle Skeleton voicing solver, UT-Austin 93.5% & GuitarSet 87.7%/93.8% benchmarks, and vertical beat-aligned TAB/diagram UI)*
- **Live Multi-Recording Player (GitHub Pages):** https://jonasfromseier.github.io/voicing_studio/
- **Hosted Diagnostic Tools:** [Chord A/B Evaluator (`ab.html`)](https://jonasfromseier.github.io/voicing_studio/ab.html) · [Boom-Chik Boundary Inspector (`boundaries.html`)](https://jonasfromseier.github.io/voicing_studio/boundaries.html)
- **Live 30-Second Close-Up Lab (Margaret Set 1, `00:57–01:27`, v13):** https://jonasfromseier.github.io/voicing_studio/lab/
- **Interactive 8-Keyframe Fretboard Labeler:** https://jonasfromseier.github.io/voicing_studio/lab/fret_labeler.html

![Mobile Single-Line Scrolling TAB & Follow Hand View](lab/audit/mobile_scroll_tab_check.png)

---

## Table of Contents
1. [Project Goal & Recordings](#1-project-goal--recordings)
2. [Why Transcribing Shetland Rhythm Guitar Is Hard](#2-why-transcribing-shetland-rhythm-guitar-is-hard)
3. [What We Tried That Failed (and Why)](#3-what-we-tried-that-failed-and-why)
4. [The Final Working Architecture (Audio + Vision Joint Solver v13)](#4-the-final-working-architecture-audio--vision-joint-solver-v13)
   - [4.1 Dedicated Violin/Guitar Source Separation (BS-RoFormer)](#41-dedicated-violinguitar-source-separation-bs-roformer)
   - [4.2 Sub-Fret 25-fps Tapered Fretboard Tracking](#42-sub-fret-25-fps-tapered-fretboard-tracking)
   - [4.3 Stage-1 CHIK-First Metronome & Bass-Line Extractor](#43-stage-1-chik-first-metronome--bass-line-extractor)
   - [4.4 Dreadnought Body-Cavity Thump Suppression (`196 Hz`)](#44-dreadnought-body-cavity-thump-suppression-196-hz)
   - [4.5 Open Low `E2` vs. Fretted `E3` Missing-Fundamental Discriminator](#45-open-low-e2-vs-fretted-e3-missing-fundamental-discriminator)
   - [4.6 Exposure-Invariant Per-Frame Finger Detection & 2D Footprint Matching](#46-exposure-invariant-per-frame-finger-detection--2d-footprint-matching)
   - [4.7 Compact Damped-String Thumb-Over Voicing Library](#47-compact-damped-string-thumb-over-voicing-library)
   - [4.8 Global Recurring-Shape Pooling & 25-fps Viterbi Smoothing](#48-global-recurring-shape-pooling--25-fps-viterbi-smoothing)
5. [Soundslice-Style Interactive UI & UX Iterations](#5-soundslice-style-interactive-ui--ux-iterations)
6. [Repository Structure & Helper Script Reference](#6-repository-structure--helper-script-reference)
7. [Reproducing the 30-Second Lab Locally](#7-reproducing-the-30-second-lab-locally)

---

## 1. Project Goal & Recordings

Peerie Willie Johnson's Shetland rhythm guitar style combines driving **BOOM–CHIK** bass/chord alternation, thumb-over-the-neck E6 grips, chromatic passing chords (`Bbdim7`, `G#dim7`, `C#7`, `F#7`), and rapid walking bass lines under a solo Shetland fiddle. Standard audio-only chord recognizers fail badly on these recordings because:
- The fiddle dominates the mid/high frequencies (`200 Hz – 4 kHz`).
- Archival VHS / BBC broadcast audio rolls off heavily below `150 Hz`.
- The same chord can be voiced in multiple neck positions, and Peerie Willie frequently dampens the D4 string on compact thumb-over grips.

### Active Recordings
1. **Tom Anderson & Peerie Willie Johnson — *The Auld Resting Chair*** (720p BBC, `01:48–02:45`, D Major, whole-neck Hand PiP)
2. **Peerie Willie Johnson & Margaret Robertson — *Set 1 (`05:25`)*** (`March, Strathspey & Reel`, A / Bb Major, whole-neck Hand PiP)
3. **Peerie Willie Johnson & Margaret Robertson — *Set 2 (`20:42`)*** (`A Major / F#m`, BS-RoFormer Dedicated Violin 3-stem separation + whole-neck Hand PiP)
4. **Django Reinhardt & Stéphane Grappelli — *Alabamy Bound*** (Audio-only, BS-RoFormer Dedicated Violin 3-stem separation)

### The 30-Second Lab (`lab/`)
Before scaling every algorithmic upgrade to all 4 full recordings, we built a rapid iteration lab on a **30-second close-up stretch of Margaret Set 1** (`00:57–01:27`, extracted from `68.0–98.0s` of the source video) where Peerie Willie's fretting hand is visible in detail across zoom changes, spotlight glare, walking bass runs, and thumb-over chord shifts.

---

## 2. Why Transcribing Shetland Rhythm Guitar Is Hard

Through iterative spectrogram inspection and frame-by-frame fretboard overlays, we isolated six specific physical/recording phenomena that broke naive pipelines:

1. **Fiddle bleed:** Generic 4-stem music splitters (`htdemucs`, `spleeter`) have no violin stem — they dump the fiddle straight into `other` alongside the acoustic guitar.
2. **Boom vs. Chik phase flips:** On a 1999 VHS camcorder mic, percussive CHIK strums have sharp broadband attack transients while BOOM bass notes have softer, low-frequency attacks. Standard beat/onset trackers lock onto CHIKs as "beat 1", shifting entire bars by half a beat.
3. **Missing-fundamental `E2` (`82.4 Hz`):** The camcorder mic rolls off `82.4 Hz` by ~20 dB, so an open low `E2` (E6 fret `0`) has more energy at its 2nd harmonic `E3` (`164.8 Hz`) than at its fundamental `E2`, tricking pitch trackers into notating open `E2` as fretted `E3` (A5 fret `7`).
4. **`196 Hz` dreadnought body-cavity resonance:** Damped percussive CHIK strums excite the guitar's Helmholtz/top-plate cavity around `196 Hz` (`G3`) with **zero `G4` 2nd harmonic**, causing audio classifiers to hallucinate `A7` on plain `A` major chords.
5. **Rosewood + stage spotlight vision traps:**
   - Reddish-brown rosewood fretboards have `Cr = 140..146, Cb = 108..117` — dead-center inside standard human YCrCb skin-color bounds!
   - Under bright stage spotlights, real fingers clip to white (`Y = 240..255, Cr ≈ 128`), failing `Cr >= 133` skin detectors.
   - Camera zoom-in triggers auto-exposure darkening (`Y_wood` drops from `~149` to `~96`), breaking any global background-subtraction model.
6. **Damped-string thumb-over grips:** Peerie Willie frequently frets `A` major as `T5 x x 6 5 x` (thumb on E6 fret 5, middle on G3 fret 6, index on B2 fret 5, with A5 & D4 muted — **fret 7 completely bare wood**). If the voicing library only contains full barres requiring fret 7 (`T5 7 7 6 5 x`), any bare-wood penalty forces the solver to pick `A7 (T5 x 5 6 5 x)` instead.

---

## 3. What We Tried That Failed (and Why)

Recording dead ends is just as important as recording wins. Every item below was implemented, tested on the 30-second lab, visually/audibly audited, and **explicitly abandoned**:

| Attempted Approach | What Happened | Why It Failed | What Replaced It |
|---|---|---|---|
| **Generic `htdemucs` 4-stem separation** | Fiddle stayed welded to the guitar stem | Demucs has no violin head; acoustic guitar + fiddle both land in `other` | **BS-RoFormer Dedicated Violin** (`audio-separator`) cleanly isolates `violin` vs `guitar` |
| **Per-bin `p96` z-score on bass CQT** | Hallucinated random `F2`, `G2`, `Eb3`, `Bb2` bass notes | Z-scoring quiet frequency bins amplified room rumble and camcorder hum to equal loud guitar fundamentals | Raw 36-bin/octave CQT + smooth monotonic `<150 Hz` rolloff EQ + harmonic-confirmed scoring (`MIDI 40..54`) |
| **8th-note onset grid + Viterbi BOOM/CHIK classifier** | Phase-flipped on `18.5–21.3s`, labeling BOOMs as CHIKs and starting bars on CHIK | Soft BOOM attacks lost to sharp CHIK transients in broadband onset flux | **CHIK-first metronome tracker** on `700–4500 Hz` flux only, placing each BOOM halfway before its CHIK snapped to `75–210 Hz` bass flux |
| **Unconfirmed chroma/CQT color-tone peaks** | Plain `A` major chords constantly labeled `A7` | Dreadnought body thump at `196 Hz` (`G3`) spiked the `G` pitch class with zero `G4` 2nd harmonic | 2nd-harmonic confirmation in `165–311 Hz` + tightened color-tone bonus (`0.58 × pc_max`) |
| **`Cr >= 133` YCrCb skin mask for fretboard fingers** | Bare rosewood lit up at `0.55–0.85` while spotlight-blown-out white fingers scored `0.07–0.16` | Rosewood is reddish-brown (`Cr = 140..146`); spotlighted skin clips to neutral white (`Cr ≈ 128`) | **Per-frame bare-wood luminance contrast** (`y_lum - row_bg`) with `(5×5)` morphological opening |
| **Global `p10` luminance background across 30s** | Bare wood in `00:57–01:16` scored `0.70–0.90` orange/yellow in the heatmap | Zoom-in at `01:18` darkened auto-exposure (`Y_wood ≈ 60`), pulling global `p10` way below the earlier `Y_wood ≈ 145` frames | Per-frame `p45` of the fretboard interior (`v ∈ [0.0..0.75]`), clamped per row to `fb_wood + 12` |
| **Purely visual `vis_sc = 1.85 × fp` without strong bass gate** | Picked `Eb` and `E6` on clear `A2` bass beats | Hand/wrist blobs at adjacent frets outweighed a `-0.8` bass mismatch penalty | Balanced `vis_sc = 1.45 × fp` paired with hard-soft Stage-1 bass gate (`-2.60 × b_conf`) |
| **WebAudio harmonic-comb `Real / Synth / Multi` single-note isolator in UI** | Sounded thin/artificial and wasn't useful for ear-training | Narrow comb filters over a mono archival guitar mix can't cleanly separate overlapping acoustic harmonics | Removed cleanly; restored single-tap synth note pills + `▶ Real Boom` / `▶ Real Chik` + zoomed 2-band soundwave |
| **Multi-line `Sheet` TAB as default on mobile** | Pushed the Chord Visualizer & fretboard diagram off the bottom of the phone screen | Two stacked TAB systems took ~300px vertically | Single-line horizontal **`Scroll`** TAB (`138px` tall, sticky `T/A/B` clef) as default, with `Sheet` toggle preserved |

---

## 4. The Final Working Architecture (Audio + Vision Joint Solver v13)

### 4.1 Dedicated Violin/Guitar Source Separation (BS-RoFormer)
- Script: [`pipeline/08_bs_roformer_violin_django.py`](pipeline/08_bs_roformer_violin_django.py), [`pipeline/lab_m1_30s_prep.py`](pipeline/lab_m1_30s_prep.py)
- Uses BS-RoFormer Dedicated Violin to split each recording into three synchronized stems:
  - **Mix** (original archival audio)
  - **Guitar** (default playback stem — clean isolated acoustic guitar for both DSP analysis and user study)
  - **Violin** (isolated fiddle stem)

### 4.2 Sub-Fret 25-fps Tapered Fretboard Tracking
- Scripts: [`pipeline/build_fret_labeler.py`](pipeline/build_fret_labeler.py), [`pipeline/fret_labeler_template.html`](pipeline/fret_labeler_template.html), [`pipeline/lab_m1_30s_track.py`](pipeline/lab_m1_30s_track.py)
- Built from **8 user-labelled keyframes** ([`lab/data/fret_labels.json`](lab/data/fret_labels.json)) using a physically tapered neck model (`W_NUT = 0.0670`, `W_12 = 0.0830`) and equal-temperament fret spacing $u(f) = 1 - 2^{-f/12}$.
- Uses connected-skin-seed masking (so the moving hand never drags the fretboard lock) and SVD-guarded 4-DOF/6-DOF planar tracking across all 750 frames (`25 fps`):
  - **Interior tracking accuracy:** `median = 0.041 frets`, `max = 0.152 frets`.
- Also exports a Gaussian-smoothed (`σ = 10` frames) `16:9` **`Follow Hand`** crop trajectory (`boardTracks.crop`) so the player zooms into the hand while keeping live sub-fret lines (`0..15`) aligned.

### 4.3 Stage-1 CHIK-First Metronome & Bass-Line Extractor
- Script: [`pipeline/lab_m1_30s_solve.py`](pipeline/lab_m1_30s_solve.py) (`detect_dum_and_chik_events`)
- In `guitar_clean.wav`, every `CHIK` is an unmistakable `700–4500 Hz` broadband stripe spaced like a metronome (`~0.56s`, `103.4 BPM`), while every `BOOM` sits halfway between them in a dark valley above `500 Hz`.
- Running `librosa.beat.beat_track` **strictly on `700–4500 Hz` CHIK flux** (`start_bpm=108, tightness=120`), snapping each CHIK (`±55 ms`) to `flux_chik`, placing each BOOM halfway before its CHIK snapped (`±55 ms`) to `75–210 Hz` `flux_bass`, and dropping any leading pickup CHIK yields **51 strict `BOOM → CHIK` pairs (`102` slots, `13` bars, `100%` of bars starting on beat `1 = BOOM`)**.

![CHIK-First Metronome Spectrogram Verification](lab/audit/boom_chik_spec_v8.png)

### 4.4 Dreadnought Body-Cavity Thump Suppression (`196 Hz`)
- During damped strums, the dreadnought body rings at `G3 = 196 Hz` (`1.7–1.96` amplitude) with almost zero `G4` 2nd harmonic (`0.04–0.16`).
- Requiring 2nd-harmonic confirmation across `165–311 Hz` (`MIDI 52..63`) cleanly suppresses the body-cavity resonance while preserving real fretted notes.

### 4.5 Open Low `E2` vs. Fretted `E3` Missing-Fundamental Discriminator
- Because the 1999 VHS mic attenuates `E2` (`82.4 Hz`) by ~20 dB, `E3` (`164.8 Hz`) dominates the spectrum on open low-E bass notes.
- However, `E2`'s 3rd harmonic is **`B3` (`247 Hz`)**, whereas `E3`'s 3rd harmonic is **`B4` (`494 Hz`)**. On open low-E beats, `B3` is `4×–28×` louder than `B4`.
- Combining this `B3 / B4` discriminator with allowing open `E2` as an alternating bass on `A`/`E` chords cleanly separates open `E2 (0)` (`00:57.6, 01:03.4, 01:06.8, 01:07.4, 01:12.6, 01:16.1, 01:19.8`) from fretted `E3 (7)` (`01:18.0, 01:18.6, 01:19.1`).

### 4.6 Exposure-Invariant Per-Frame Finger Detection & 2D Footprint Matching
- Every frame is warped into uniform `(fret, string)` space (`240 × 84`, `f ∈ [0.2..12.2]`, `v ∈ [-0.25..1.05]`).
- Because at least `60%` of the 12-fret interior (`v ∈ [0.0..0.75]`) is bare wood in every frame, computing the per-frame `p45` bare-wood luminance (`fb_wood`) and row baseline clamped to `fb_wood + 12` (so the player's wrist along the bottom edge can't pull the baseline up) makes `raw_fg = clip((Y - row_bg - 28) / 52, 0, 1)` completely invariant to camera zoom, auto-exposure, rosewood redness, and stage spotlight clipping.
- `(5×5)` elliptical morphological opening removes thin shiny fret wires and neck inlay dots while keeping real fingertips solid.
- [`score_2d_footprint`](pipeline/lab_m1_30s_solve.py) scores each candidate voicing by:
  - Sampling every front fingertip at `(f - 0.42, STR_V[s])` and wrapped thumb-over E6 at the top neck rail `(f - 0.35, v ∈ [-0.25..+0.04], p80)`.
  - Applying a **bare-wood penalty** (`-0.78` per front finger with `fg < 0.28`, up to `-1.75`) for any claimed finger landing on empty wood.
  - Measuring fretboard hand mass coverage and center-of-mass alignment over `v ∈ [0.0..0.68]` (excluding the bottom palm/wrist).

![v13 Visual Finger-vs-Voicing Audit Sheet](lab/audit/finger_vs_voicing_audit_v13.jpg)

*Audit result (v13): **9/12 green panels**, **median `minHit = 0.73`** on the exposure-invariant black-wood heatmap (`00:57.6 A T5 x x 6 5 x` = `1.00`, `01:05.1 C#7 x 4 3 4 2 x` = `0.82`, `01:19.1 A T5 7 7 6 5 x` = `0.82`, `01:21.8 Bm7 T7 x 7 7 7 x` = `1.00`).*

### 4.7 Compact Damped-String Thumb-Over Voicing Library
- Expanded the acoustic rhythm library to **320 voicings**, including:
  - Full 6-string, 5-string, and **compact damped-D thumb-over major/minor grips** (`[f, None, None, f+1, f, f]`, `[f, None, None, f+1, f, None]`, `[f, None, None, f, f, f]`, `[f, None, None, f, f, None]`).
  - Thumb-over 7ths, 1st/2nd inversions (`D/F#`, `E/G#`, `D/A`, `C#m/G#`), A-string barres, C-shape majors/7ths (`D = x 5 4 2 3 x`, `C#7 = x 4 3 4 2 x`), and diminished passing chords (`Bbdim7`, `G#dim7`).

### 4.8 Global Recurring-Shape Pooling & 25-fps Viterbi Smoothing
- Normalized hand-patch cosine similarity (`≥ 0.78`) across the entire clip pools evidence whenever Peerie Willie returns to the exact same grip (`30/51` events anchored).
- A 25-fps visual transition classifier (`HOLD`, rigid `SLIDE ±k` frets, or `CHANGE`) drives a Viterbi decoder over the 320-voicing state space.

---

## 5. Soundslice-Style Interactive UI & UX Iterations

Template: [`pipeline/standalone_template.html`](pipeline/standalone_template.html)

- **Top — Follow Hand Video Player:** Defaults to **`Follow Hand`** (smooth 25-fps `16:9` crop tracking the fretting hand with live transformed `Frets` overlay `0..15`, hiding PiP while active), **`0.5×`** playback speed, and **`Guitar`**-only audio stem.
- **Middle — Single-Line Scrolling TAB Score:** Defaults to horizontal single-line **`Scroll`** mode (`138px` tall, sticky engraved `T/A/B` clef, beamed eighth-note stems `|__|`, 8 slots per bar with every bar starting on beat `1 = BOOM`), with a **`Sheet`** toggle (`1` bar/line on mobile `<560px`, `2` on tablet, `4` on desktop).
- **Bottom — Chord Visualizer & Boom/Chik Audition Bar:** Sits directly on screen below the single-line scrolling TAB on mobile (`412×915`), showing:
  - Active chord symbol, fret readout, and interactive 6-string fretboard diagram.
  - **Strict Boom-only / Chik-only auditioning:** Boom slots show only the bass note + `▶ Real Boom`; Chik slots show only the strummed upper-string chord notes + `▶ Real Chik` + single-tap synth note pills.
  - **Zoomed `1.6s` 2-Band Soundwave:** `50 Hz` envelopes (`▲ Chik` teal / `▼ Bass` amber) inside the audition bar with tap-to-hear `0.25s` real audio slice so you can visually verify every Boom and Chik beat at a glance.

---

## 6. Repository Structure & Helper Script Reference

```
voicing-studio/
├── index.html                        # Live 4-recording GitHub Pages player
├── requirements.txt                  # Python dependencies (librosa, opencv, torch, etc.)
├── run_pipeline.py                   # End-to-end multi-recording pipeline runner
├── data/recordings.js                # Multi-recording timeline & voicing data
├── media/                            # +faststart streaming video & stems for 4 recordings
├── lab/
│   ├── index.html                    # Standalone 30-second Lab player (v13, 3.35 MiB)
│   ├── fret_labeler.html             # Interactive 8-keyframe fretboard labeler
│   ├── data/                         # Runnable inputs (clip.mp4, guitar_clean.wav), JSONs (fret_labels, board_tracks, vision_tracks, transcription v1/v2), label_frames/, and web media
│   └── audit/                        # Visual proof sheets (v9 before vs v13 after, boom_chik_spec_v8.png, lab_30s_frets_audit_v4.jpg, verify_user_8keys.jpg, mobile_scroll_tab_check.png)
└── pipeline/                         # All 24 Python helper scripts & HTML templates
    └── experiments/                  # Exploratory vision/sync/Playwright scripts (RTMPose, v3/v4 canonical fingers, A/V sync diagnostics, local range server)
```

### `pipeline/experiments/` Diagnostic & Prototype Scripts

| Script | Purpose |
|---|---|
| `test_rtmpose_and_quad.py` | Prototype testing RTMPose hand-keypoint detection + neck quad warping across all 4 recordings (abandoned in favor of direct fretboard homography + 2D fingertip luminance maps because RTMPose jittered on blurry 1999 VHS hands) |
| `test_v3_fret_and_fingers.py` | Early v3 fret-line & fingertip localization prototype |
| `test_v4_canon_fingers.py` | v4 canonical fretboard-space finger detector prototype |
| `diagnose_sync.py` | Measures A/V and main-vs-PiP frame sync drift (`1s`-GOP re-encode + PLL clock lock diagnostic) |
| `verify_sync_fix.py` | Playwright test verifying zero-drift canvas PiP & A/V sync |
| `verify_study_only.py` | Playwright test verifying Study-only UI layout |
| `verify_live_gh_pages.py` | Automated smoke-test against the live GitHub Pages deployment |
| `serve_voicing_studio.py` | Local HTTP server with `Range` byte-request support for testing streaming `.mp4` locally |

### `pipeline/` Script Reference

| Script / Template | Purpose |
|---|---|
| `01_extract_media.py` | Extracts audio/video segments and normalizes frame rates from source recordings |
| `02_audio_analysis.py` | Initial multi-recording beat tracking, CQT/chroma extraction, and chord estimation |
| `03_closeup_crop.py` | Detects and crops close-up fretting-hand regions for PiP overlays |
| `04_voicing_mapper.py` | Maps audio chord/bass estimates to playable guitar fretboards |
| `05_build_ai_pip_video.py` | Renders synchronized Picture-in-Picture hand-closeup video streams |
| `06_fuse_guitab.py` | Early experiment fusing external guitar tab/model outputs with local audio |
| `07_audio_only_transcribe.py` | Audio-only transcription pipeline (used for Django Reinhardt *Alabamy Bound*) |
| `08_bs_roformer_violin_django.py` | Runs BS-RoFormer Dedicated Violin 3-stem separation (`mix`, `guitar`, `violin`) |
| `09_process_clip5_couper.py` | Archive script for an earlier 5th clip experiment (excluded from final 4-recording set) |
| `10_vision_shell_synthesis.py` | Vision-assisted shell/barre voicing synthesis across full recordings |
| `11_recrop_whole_neck.py` | Re-crops Hand PiP to show the full guitar neck rather than a tight hand-only box |
| `12_process_margaret_set2.py` | Full 20-minute Margaret Set 2 processing with BS-RoFormer + whole-neck PiP |
| `detect_msr_sections.py` | Detects March / Strathspey / Reel tempo & section boundaries in Margaret Set 1 |
| `make_contact_sheets.py` | Generates video contact sheets for visual hand/fret inspection |
| `lab_m1_30s_prep.py` | Extracts the 30-second Margaret Set 1 lab clip (`68–98s`) and separates stems via BS-RoFormer |
| `build_fret_labeler.py` | Embeds 8 keyframes into `fret_labeler.html` for manual nut/fret-12 corner annotation |
| `fret_labeler_template.html` | Interactive HTML canvas tool for labelling tapered fretboard corners |
| `lab_m1_30s_track.py` | 25-fps tapered fretboard planar tracker (`W_NUT=0.0670, W_12=0.0830`) + SVD guard + `board_tracks.json` |
| `lab_m1_30s_vision.py` | Early 30s lab vision feature extractor (superseded by `lab_m1_30s_solve.py` v13) |
| **`lab_m1_30s_solve.py`** | **Core v13 joint audio + vision solver** (CHIK-first metronome, `E2/E3` 3rd-harmonic discriminator, `196 Hz` thump suppression, per-frame bare-wood finger map, damped-D thumb-over library, 2D footprint + bass-gated Viterbi) |
| **`standalone_template.html`** | **Main Soundslice-style UI template** (Follow Hand 25fps crop, single-line scrolling TAB, Chord Visualizer, Boom/Chik audition bar, zoomed 2-band soundwave) |
| `audio_only_template.html` | Earlier audio-only player template |
| `build_lab_30s_artifact.py` | Compiles `lab_transcription_v2.json`, `board_tracks.json`, 50 Hz 2-band soundwave, and base64 web media into standalone `margaret1_30s_lab.html` (`< 4.00 MiB`) |
| `build_standalone_artifact.py` | Builds standalone single-file HTML for all 4 recordings |
| `build_gh_pages_site.py` | Builds the multi-file streaming GitHub Pages site (`index.html`, `data/recordings.js`, `media/`) |

---

## 7. Reproducing the 30-Second Lab Locally

```bash
# 1. Run 25-fps tapered fretboard tracking from lab/data/fret_labels.json
python3 pipeline/lab_m1_30s_track.py

# 2. Run the v13 joint audio + vision solver
python3 pipeline/lab_m1_30s_solve.py

# 3. Build the standalone interactive 30s lab HTML (< 4 MiB)
python3 pipeline/build_lab_30s_artifact.py
```

### Deploying to GitHub Pages
Push to `main` — `.github/workflows/pages.yml` automatically publishes both the main 4-recording player (`/`) and the 30-second lab (`/lab/` and `/lab/fret_labeler.html`).
