import json, re, time, sys
from pathlib import Path
import cv2
import numpy as np
import librosa

sys.path.insert(0, '/home/antigravity/pipeline')
import track_all_from_labels as TA
import track_hand_along_neck as TH

ROOT = Path('/home/antigravity/voicing-studio')
MEDIA = ROOT / 'media'
SCRATCH = Path('/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch')
LABELS_FILE = ROOT / 'lab/data/fret_labels_all.json'

# 1. Save new 3x-loupe keyframes into fret_labels_all.json
labels = json.loads(LABELS_FILE.read_text())
new_keys = {
    'reels_35.0':  {'ok': True, 'A': 0, 'B': 14, 'p': [[485.0, 270.0], [490.0, 287.0], [317.0, 290.0], [323.0, 312.0]]},
    'reels_42.0':  {'ok': True, 'A': 0, 'B': 14, 'p': [[490.0, 288.0], [497.0, 307.0], [322.0, 303.0], [328.0, 326.0]]},
    'reels_54.0':  {'ok': True, 'A': 0, 'B': 14, 'p': [[497.0, 277.0], [508.0, 298.0], [297.0, 303.0], [308.0, 329.0]]},
    'reels_58.0':  {'ok': True, 'A': 0, 'B': 14, 'p': [[575.0, 258.0], [592.0, 291.0], [242.0, 299.0], [259.0, 342.0]]},
    'reels_61.5':  {'ok': True, 'A': 0, 'B': 14, 'p': [[602.0, 362.0], [615.0, 388.0], [367.0, 379.0], [379.0, 408.0]]},
    'reels_144.0': {'ok': True, 'A': 0, 'B': 14, 'p': [[459.0, 232.0], [472.0, 245.0], [305.0, 276.0], [321.0, 296.0]]},
    'reels_152.0': {'ok': True, 'A': 0, 'B': 14, 'p': [[465.0, 213.0], [478.0, 227.0], [318.0, 265.0], [335.0, 285.0]]},
    'reels_160.0': {'ok': True, 'A': 0, 'B': 14, 'p': [[595.0, 297.0], [623.0, 323.0], [315.0, 392.0], [347.0, 427.0]]},
    'jigs_67.0':   {'ok': True, 'A': 0, 'B': 14, 'p': [[461.0, 209.0], [474.0, 222.0], [314.0, 257.0], [332.0, 277.0]]},
    'jigs_73.0':   {'ok': True, 'A': 0, 'B': 14, 'p': [[410.0, 212.0], [422.0, 223.0], [283.0, 258.0], [300.0, 277.0]]},
    'jigs_78.5':   {'ok': True, 'A': 0, 'B': 12, 'p': [[586.0, 322.0], [620.0, 353.0], [315.0, 425.0], [351.0, 463.0]]},
}
labels.update(new_keys)
LABELS_FILE.write_text(json.dumps(labels, indent=2))
print(f"Saved {len(new_keys)} new keyframes to fret_labels_all.json")

def get_keys(prefix, t_lo, t_hi):
    out = []
    for k, v in labels.items():
        if k.startswith(prefix + "_") and isinstance(v, dict) and v.get("ok"):
            t = float(k.split("_", 1)[1])
            if t_lo <= t <= t_hi:
                out.append((t, v))
    return out

# 2. Track Opening Reel Set (3 close-up windows @ native 25fps)
reels_vid = MEDIA / 'margaret_reels_video.mp4'
rw1a = TA.track_window_brownian(reels_vid, 33.0, 45.0, get_keys('reels', 32.0, 46.0))
rw1b = TA.track_window_brownian(reels_vid, 53.0, 62.5, get_keys('reels', 52.0, 63.0))
rw2  = TA.track_window_brownian(reels_vid, 142.5, 161.5, get_keys('reels', 141.0, 162.5))
reels_bt, reels_aud = TA.assemble_board_tracks("reels", reels_vid, [rw1a, rw1b, rw2], sample_fps=0.0)

# 3. Track Three-Jig Set (1 close-up window @ native 25fps)
jigs_vid = MEDIA / 'margaret_jigs_video.mp4'
jw1 = TA.track_window_brownian(jigs_vid, 65.5, 79.5, get_keys('jigs', 64.5, 80.5))
jigs_bt, jigs_aud = TA.assemble_board_tracks("jigs", jigs_vid, [jw1], sample_fps=0.0)

# Save audit sheet
grid = np.vstack([np.hstack(reels_aud), np.hstack(jigs_aud)])
aud_out = SCRATCH / 'audit_reels_and_jigs.jpg'
cv2.imwrite(str(aud_out), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
print(f"Saved {aud_out}")

# 4. Beat-track measures (4/4 Boom-Chik for Reels; 4-beat or 2-dotted-quarter 6/8 feel for Jigs)
def build_measures(wav_path, dur, beats_per_bar=4, start_bpm=115.0):
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, start_bpm=start_bpm)
    bt = librosa.frames_to_time(beat_frames, sr=sr).tolist()
    if len(bt) < 8:
        step = 60.0 / start_bpm
        bt = [i * step for i in range(int(dur / step))]
    measures = []
    for mi in range(0, len(bt), beats_per_bar):
        chunk = bt[mi:mi + beats_per_bar]
        if len(chunk) < 2:
            break
        t_start = float(chunk[0])
        t_end = float(bt[mi + beats_per_bar]) if (mi + beats_per_bar) < len(bt) else min(dur, t_start + beats_per_bar * (chunk[-1] - chunk[0]) / max(1, len(chunk) - 1))
        beats_out = []
        for bi, tb in enumerate(chunk):
            tb_next = float(chunk[bi + 1]) if bi + 1 < len(chunk) else t_end
            beats_out.append({"t": round(float(tb), 3), "type": "boom", "lbl": str(bi + 1)})
            beats_out.append({"t": round(float(0.5 * (tb + tb_next)), 3), "type": "chik", "lbl": f"{bi + 1}&"})
        measures.append({
            "num": len(measures) + 1,
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "beats": beats_out,
        })
    t_val = float(tempo[0]) if hasattr(tempo, '__len__') else float(tempo)
    print(f"Beat-tracked {wav_path.name}: {t_val:.1f} BPM, {len(measures)} bars")
    return measures

reels_measures = build_measures(SCRATCH / 'margaret_reels_mix.wav', 165.0, beats_per_bar=4, start_bpm=112.0)
jigs_measures  = build_measures(SCRATCH / 'margaret_jigs_mix.wav', 82.0, beats_per_bar=4, start_bpm=120.0)

# 5. Build recording entries + run hand tracker on both!
def make_rec(rec_id, short_tag, label, vid_rel, mix_rel, gtr_rel, vln_rel, dur, measures, bt):
    audio = {"mix": mix_rel}
    if (ROOT / gtr_rel).is_file(): audio["guitar"] = gtr_rel
    if (ROOT / vln_rel).is_file(): audio["violin"] = vln_rel
    rec = {
        "id": rec_id,
        "shortTag": short_tag,
        "label": label,
        "audioOnly": False,
        "video": vid_rel,
        "audio": audio,
        "timeline": {"duration": dur},
        "measures": measures,
        "boardTracks": bt,
    }
    TH.track_rec_hand(rec)
    return rec

rec_reels = make_rec(
    "margaret_robertson_reels",
    "4. Margaret & Willie · Opening Reels",
    "Margaret Robertson & Peerie Willie — Opening Reel Set (00:37 · D–G–D)",
    "media/margaret_reels_video.mp4",
    "media/margaret_reels_mix.mp3",
    "media/margaret_reels_guitar.mp3",
    "media/margaret_reels_violin.mp3",
    165.0, reels_measures, reels_bt
)
rec_jigs = make_rec(
    "margaret_robertson_jigs",
    "5. Margaret & Willie · Three-Jig Set",
    "Margaret Robertson & Peerie Willie — Three-Jig Set (16:14 · 6/8 D–G–D)",
    "media/margaret_jigs_video.mp4",
    "media/margaret_jigs_mix.mp3",
    "media/margaret_jigs_guitar.mp3",
    "media/margaret_jigs_violin.mp3",
    82.0, jigs_measures, jigs_bt
)

# 6. Upsert into data/recordings.js (keeping Django at the end as #6!)
raw = (ROOT / 'data/recordings.js').read_text()
m = re.search(r'(window\.__PRACTICE_RECORDINGS__\s*=\s*)(\[.*\])(;?\s*)$', raw, re.S)
recs = json.loads(m.group(2))
recs = [r for r in recs if r['id'] not in ('margaret_robertson_reels', 'margaret_robertson_jigs')]
# Insert right before Django (audio-only)
ins_idx = next((i for i, r in enumerate(recs) if r.get('audioOnly')), len(recs))
recs.insert(ins_idx, rec_reels)
recs.insert(ins_idx + 1, rec_jigs)
# Update Django shortTag number if present
for i, r in enumerate(recs):
    if r['id'] == 'django_reinhardt_alabamy_bound':
        r['shortTag'] = f"{i+1}. Django · Alabamy Bound"

new_js = m.group(1) + json.dumps(recs, separators=(',', ':')) + m.group(3)
(ROOT / 'data/recordings.js').write_text(new_js)
print(f"Updated data/recordings.js ({len(recs)} recordings, {len(new_js)/1024:.1f} KB)")

idx_path = ROOT / 'index.html'
ts = int(time.time())
idx_path.write_text(re.sub(r'data/recordings\.js(\?v=\d+)?', f'data/recordings.js?v={ts}', idx_path.read_text()))
print(f"Bumped cache-buster to ?v={ts}")
