"""Generate A/B/C slow-speed audio cleanup samples for Skinner M28-M30 (66.293..73.166s)
using rubberband-r3 (--fine) and ffmpeg cleanup EQ, then inject into sk1_audio_cleanup_ab.html.
"""
import base64
import json
import os
import subprocess
import tempfile

ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HTML_PATH = os.path.join(ART, "sk1_audio_cleanup_ab.html")

T0 = 66.293  # M28 Beat 1
DUR = 6.873  # M28 + M29 (A -> D -> C#dim7 -> Bdim7) + M30 (A -> B13 -> E7)


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def encode_b64_mp3(in_wav, out_mp3, bitrate="80k"):
    run([
        "ffmpeg", "-y", "-v", "error", "-i", in_wav,
        "-ac", "1", "-ar", "44100", "-b:a", bitrate, out_mp3,
    ])
    raw = open(out_mp3, "rb").read()
    return "data:audio/mpeg;base64," + base64.b64encode(raw).decode("ascii"), len(raw)


def main():
    tracks = {}
    sizes = {}

    with tempfile.TemporaryDirectory(prefix="sk1_ab_") as tmp:
        for stem, rel in [("guitar", "media/margaret1_guitar.mp3"), ("mix", "media/margaret1_mix.mp3")]:
            src = os.path.join(REPO, rel)
            raw_wav = os.path.join(tmp, f"{stem}_raw.wav")
            clean_wav = os.path.join(tmp, f"{stem}_clean.wav")

            # Slice exact mono 44.1kHz WAV (with tiny 15ms fade in/out so looping is click-free)
            fade_out_t = DUR - 0.015
            run([
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{T0:.3f}", "-t", f"{DUR:.3f}", "-i", src,
                "-ac", "1", "-ar", "44100",
                "-af", f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_t:.3f}:d=0.015",
                raw_wav,
            ])

            # Mode A: original untouched source played via browser playbackRate (0.5x / 0.25x)
            b64, sz = encode_b64_mp3(raw_wav, os.path.join(tmp, f"{stem}_A.mp3"), bitrate="96k")
            tracks[f"{stem}_A_orig"] = b64
            sizes[f"{stem}_A_orig"] = sz

            # Cleanup DSP chain for Mode C BEFORE Rubberband R3 stretching
            if stem == "guitar":
                af_clean = (
                    "highpass=f=75:poles=2,"
                    "lowpass=f=5500:poles=2,"
                    "afftdn=nf=-28:nr=8:tn=1,"
                    "equalizer=f=240:t=q:w=1.0:g=-2.0,"
                    "equalizer=f=1500:t=q:w=1.1:g=4.0,"
                    "loudnorm=I=-16:TP=-1.5:LRA=11,"
                    f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_t:.3f}:d=0.015"
                )
            else:
                af_clean = (
                    "highpass=f=75:poles=2,"
                    "lowpass=f=6500:poles=2,"
                    "afftdn=nf=-30:nr=6:tn=1,"
                    "equalizer=f=1600:t=q:w=1.2:g=1.5,"
                    "loudnorm=I=-16:TP=-1.5:LRA=11,"
                    f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_t:.3f}:d=0.015"
                )
            run([
                "ffmpeg", "-y", "-v", "error", "-i", raw_wav,
                "-ac", "1", "-ar", "44100", "-af", af_clean, clean_wav,
            ])

            for spd_lbl, ratio, br in [("50", "2.0", "80k"), ("25", "4.0", "64k")]:
                # Mode B: Rubberband R3 (--fine default) on raw audio
                b_wav = os.path.join(tmp, f"{stem}_B_{spd_lbl}.wav")
                run(["rubberband-r3", "-q", "-t", ratio, raw_wav, b_wav])
                b64, sz = encode_b64_mp3(b_wav, os.path.join(tmp, f"{stem}_B_{spd_lbl}.mp3"), bitrate=br)
                tracks[f"{stem}_B_{spd_lbl}"] = b64
                sizes[f"{stem}_B_{spd_lbl}"] = sz

                # Mode C: Rubberband R3 (--fine default) on cleaned + EQ'd + leveled audio
                c_wav = os.path.join(tmp, f"{stem}_C_{spd_lbl}.wav")
                run(["rubberband-r3", "-q", "-t", ratio, clean_wav, c_wav])
                b64, sz = encode_b64_mp3(c_wav, os.path.join(tmp, f"{stem}_C_{spd_lbl}.mp3"), bitrate=br)
                tracks[f"{stem}_C_{spd_lbl}"] = b64
                sizes[f"{stem}_C_{spd_lbl}"] = sz

    payload = {"origDur": DUR, "t0": T0, "tracks": tracks}
    html = open(HTML_PATH, "r", encoding="utf-8").read()
    marker = "/*__AUDIO_DATA_JSON__*/ {}"
    assert marker in html, "Placeholder marker not found in HTML!"
    html = html.replace(marker, json.dumps(payload, separators=(",", ":")), 1)
    open(HTML_PATH, "w", encoding="utf-8").write(html)

    print("Injected A/B/C audio into", HTML_PATH, f"({os.path.getsize(HTML_PATH)/1024:.1f} KB)")
    for k, sz in sorted(sizes.items()):
        print(f"  {k:16s}: {sz/1024:6.1f} KB")


if __name__ == "__main__":
    main()
