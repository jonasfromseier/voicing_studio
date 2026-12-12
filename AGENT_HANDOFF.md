# Agent Handoff Guide — Voicing Studio

> **Start here if you are an AI agent or developer taking over this repository.**  
> Read this file first, then read [`PROJECT_CHRONICLE.md`](PROJECT_CHRONICLE.md) for the full technical history, architecture, and benchmark numbers.

---

## 1. User Preferences & Non-Negotiable Rules

1. **Plain English in user-facing replies — avoid jargon.** Explain changes musically and visually rather than dumping DSP/ML jargon (`chroma`, `CQT`, `Viterbi`, `log-sum-exp`, `marginals`, `std`).
2. **A/V & Video Sync is sacred.** Never push video, beat-grid, or track changes without auditing sync across the full clip (main video ↔ HD close-up ↔ AI close-up ↔ audio ↔ beat markers ↔ TAB).
3. **Always Playwright-verify + inspect screenshots before pushing.** Every change to `index.html`, `data/recordings.js`, or `data/voicings/*.json` must pass `pipeline/v2/verify_tom_sk2_pw.py` (`ERRORS COUNT: 0`, `horizontal overflow: 0`, `<= 0.5 px` vertical chord alignment).
4. **Always bump cache-busters in `index.html`.** GitHub Pages caches static assets (`max-age=600`). Whenever you update `data/recordings.js`, `data/voicings/tom.json`, or `data/voicings/sk1.json`, increment the `?v=` query parameter in `index.html` and remind the user to pull-to-refresh.
5. **Never touch or expose credentials/tokens.** No secrets exist in this repo; never hardcode API keys or print env vars (`GH_PUSH_PAT`, `KAGGLE_API_TOKEN`, `FAL_KEY`).
6. **Keep benchmarks neutral.** Peerie Willie style bias (`apply_peerie_willie_style_bias`) and fiddle-skeleton priors are applied ONLY on Peerie Willie recordings (`solve_full_sk1.py`, `solve_sk2_and_tom.py`), never inside `eval_ut_joint_av.py` or `eval_guitarset_goldens.py`.

---

## 2. Instant Runnable Commands (Caches Already Bundled!)

All 96 v2 pipeline scripts **plus** precomputed caches for `sk1`, `sk2`, `tom1`, `tom2` live in **`pipeline/v2/`** with portable relative paths:
- **WiLoR 3D hand poses:** `sk1_full_wilor_cache.json`, `sk2_wilor_cache.json`, `tom1_wilor_cache.json`, `tom2_wilor_cache.json`
- **Neural Guitar-to-MIDI Trio probabilities:** `amt_cache_sk1.npz`, `amt_cache_sk2.npz`, `amt_cache_tom1.npz`, `amt_cache_tom2.npz`
- **Fiddle Melody Chord Skeletons:** `fiddle_skel_skinner.json`, `fiddle_skel_tom.json`
- **Peerie Willie Chord Reference Notes:** `peerie_willie_chord_hints.txt`
- **UT-Austin Vision Caches:** `ut_wilor_cache.json`, `ut_eval_quads.json`

Because those caches are bundled, you can **re-solve and iterate on the voicing solver immediately without downloading any GPU/neural weights**:

```bash
# 1. Re-solve Skinner Set 1 clip 1 (M24..M36) -> data/voicings/sk1.json
python3 pipeline/v2/solve_full_sk1.py

# 2. Re-solve Skinner clip 2 (M60..M75, merged into sk1.json) + Tom (tom1+tom2 -> tom.json)
python3 pipeline/v2/solve_sk2_and_tom.py --target both
# (or --target tom / --target sk2 individually)

# 3. A/B test solver changes before overwriting production JSONs
python3 pipeline/v2/ab_fiddle_skeleton.py

# 4. Run headless Playwright UI verification (desktop 1280px + mobile 390px)
python3 pipeline/v2/verify_tom_sk2_pw.py
```

*(Note: When running on **new** uncached clips like `tj`, `r1a`, `r1b`, `r2`, or `jig`, you will need `wilor_mini` weights, `guitar-gaps.pth` / `guitar-fl.pth` via `piano_transcription_inference`, and Spotify `basic-pitch` `nmp.onnx`.)*

---

## 3. Verified Musical Ground-Truth Anchors

Never regress these user-verified musical facts:
- **Skinner Set 1 (`margaret_robertson_set1`, `sk1`):**
  - March Bar 1 starts at **`1.71s`** (32-bar March).
  - **Bar 27 (`M27`):** Beat 1 is **`A`** (not E7), followed by **`D`** (10th fret / C-form), then **`C#7` / `A/C#`**, then **`A` / `A7`**.
  - **Bar 28 (`M28`):** **`Bm6` → `E7` → `A6`**.
  - **`sk2` Modulation:** Bars `60–66` are **A Major**; Bar `67–75` modulate into **D Minor / B♭**.
- **Tom Anderson (`tom_anderson_auld_resting_chair`, `28` bars):**
  - Note: Despite the legacy recording ID, this clip (`01:48–02:45` of YouTube `Xq5JBSu5tqY`) is a fast **120 BPM D-Major Shetland reel** in duo with Peerie Willie (not the slow air *Da Auld Resting Chair* in G).
  - Tom plays two live **3-beat turnarounds**: **Bar 4 (`7.094–8.638s`)** and **Bar 20 (`38.719–40.356s`)**.
  - **Bar 13 (`24.811s`)** is **Beat 1 of the B part (`D | D7/A – D/F# | Em6`)**, preceded by **Bar 12 (`G | F#7 | G/D | A7`)** — verified directly by the user.
  - **Bar 21 (`40.356s`)** is **Beat 1 of the B-part repeat**, staying locked on Beat 1 through **Bar 28 (`54.207s`, final `D`)**.

---

## 4. Key Files Map (`pipeline/v2/` & `docs/`)

### Core Voicing Solver & Audio/Fiddle Engines (`pipeline/v2/`)
| File | Purpose |
|---|---|
| `poc_grip_solver_sk1.py` | Master `1,273`-grip Peerie Willie & *La Pompe* dictionary, `apply_peerie_willie_style_bias`, WiLoR V6 vision scorer (`>1`-fret pairwise constraint + fair open-string rule), Stage-1 motion-gated BOOM↔CHIK fusion, Stage-2 Forward-Backward musical flow (`solve_sequence`). |
| `neural_amt.py` | Neural Guitar-to-MIDI Trio (`guitar-gaps` 0.45 + `guitar-fl` 0.30 + `Basic Pitch ONNX` 0.25), Bernoulli MIDI log-likelihood, lowest-note bass scorer, guarded parallel tenths (`score_grip_neural_amt`, `fuse_boom_chik_amt`). |
| `fiddle_skeleton.py` | Extracts half-bar chord skeleton from isolated violin stems (`pyin` top-line + drone-floor subtraction + repeat pooling + Viterbi) and computes Peerie Willie family prior (`skeleton_grip_bias`). |
| `solve_full_sk1.py` | Runs full solver on Skinner `sk1` (`M24–M36`) and writes `data/voicings/sk1.json`. |
| `solve_sk2_and_tom.py` | Runs full solver on Skinner `sk2` (`M60–M75`, merged into `sk1.json`) and Tom (`tom1 + tom2` → `data/voicings/tom.json`). |
| `upgrade_all_audio.py` | Option 4 neural audio pipeline: BS-RoFormer violin separation → Apollo 44.1 kHz restoration → `-16 LUFS` loudnorm → Bungee `75%/50%/25%` slow-speed stems. |

### Benchmarks, Sync & Verification (`pipeline/v2/`)
| File | Purpose |
|---|---|
| `eval_ut_joint_av.py` / `eval_ut_vision_goldens.py` | Kaggle UT-Austin 62-chord Joint A+V benchmark (`93.5%` Top-1, `98.4%` Top-3, `100.0%` Top-5). |
| `eval_guitarset_goldens.py` | GuitarSet 6-player hexaphonic jazz comping benchmark (`87.7%` single / `93.8%` flow Top-1, `98.8%` Top-3). |
| `audit_all9_sync.py` / `audit_marg7_canon_everyframe.py` | Strict every-frame AI-vs-Real sync & seam auditing across all 9 HD/AI clips. |
| `build_boundaries_inspector.py` / `build_gh_ab_v2.py` | Generates `data/boundaries.json` (`boundaries.html`) and `data/ab_eval.json` (`ab.html`). |
| `verify_tom_sk2_pw.py` / `verify_sk1_tab_pw.py` | Automated Playwright desktop + mobile regression checks. |

### Video Restoration & Tracking (`pipeline/v2/`)
| File | Purpose |
|---|---|
| `run_flashvsr_all8.py` / `hl_recover.py` | Highlight-Crease Recovery + FlashVSR+ Base 4× upscaling. |
| `run_kling_o1.py` / `rollout_all8_kling.py` / `build_all7_marg_canon.py` | Kling O1 Pro AI generation, canonical gimbal-frozen neck-lock, VHS bleed erasure, zero-double-hand stitching. |
| `run_sam2_all.py` / `ecc_track3.py` / `refine_tom_homog.py` | SAM2 hand segmentation & aspect-locked ECC fretboard tracking. |

### Supporting Docs (`docs/`)
- [`docs/LABEL_BRIEF.md`](docs/LABEL_BRIEF.md) — Physical fret-wire keyframe labeling specification.
- [`docs/sk1_gimbal_proof.md`](docs/sk1_gimbal_proof.md), [`docs/sk1_kling_review.md`](docs/sk1_kling_review.md), [`docs/tom_kling_review.md`](docs/tom_kling_review.md) — Video stabilization & AI restoration audit notes.

---

## 5. Ready-to-Pick-Up Next Tasks

1. **Extend voicing detection to the remaining 5 HD+AI close-ups:** `margaret_robertson_set2` (*Tom and Jerry*, `51.5–70.0s`), `margaret_robertson_reels` (`r1a`, `r1b`, `r2`), and `margaret_robertson_jigs` (`101.5–115.5s`) — canonical AI videos, SAM2 hand masks (`data/hands/*_ai.json`), and neural audio stems are all ready on disk.
2. **Audio-only voicing fill-in:** Run Neural Guitar-to-MIDI Trio + Fiddle Skeleton + Musical Flow on wide-shot bars without close-up hand video and on *Django Reinhardt — Alabamy Bound*.
3. **Export/Import user chord edits:** Let the user export their `localStorage` voicing overrides from `index.html` cleanly into `data/voicings/*.json`.
