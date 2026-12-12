# Fret-grid hand-labelling brief

Goal: hand-label the REAL fret-wire positions on keyframes of ONE HD close-up clip so the live fret grid in the Practice Studio sits exactly on the real frets. The user has rejected all automatic tracking ("still way off"). You are the human-quality labeller. Do NOT edit anything in /home/antigravity/voicing-studio. Only write your labels file.

Scratch dir (cd here for all commands):
/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch

Clip keys: tom1 tom2 sk1 sk2 tj r1a r1b r2 jig  (frames at 12.5 fps, 960x540; frame index = array index).

## Tools
- `python3 sheet.py CLIP 0,40,80,120 /tmp/sheet_CLIP.jpg` - overview of several frames (1x, rulers every 20px / labelled every 100px). Use it first to see how the neck moves over the clip and how many frames the clip has (see `python3 -c "import fretview as F;d=F.load();print({k:len(d[r][c]['p']) for k,(r,c) in F.CLIPS.items()})"`).
- `python3 zoom.py CLIP IDX x0,y0,x1,y1 4 /tmp/z_CLIP_IDX.jpg` - 4x zoomed crop with rulers (tick every 10px, number every 50px, in ORIGINAL 960x540 coords). Use this to read coordinates precisely. Keep crops ~480x160 so the image is legible. **IMPORTANT:** Always include your `CLIP` name in `/tmp/` filenames so you never collide with other parallel labellers!
- Write labels to `labels/CLIP.json` as `{"IDX": {"FRET": [[xTop,yTop],[xBot,yBot]], ...}, ...}` (string keys). Top = where that fret wire meets the upper fretboard edge in the image; Bot = where it meets the lower fretboard edge.
- `python3 labtool.py fit CLIP IDX` - fits a homography (equal-temperament spacing + perspective) to that keyframe's labels, prints P and per-point residuals, and writes `/tmp/fit_CLIP_IDX.jpg` (2x overlay: orange=0 nut, yellow=3,5,7,9,12, red=14, white others). VIEW IT and make sure every drawn line sits on its real wire.
- `python3 labtool.py check CLIP` - fits all keyframes, linearly interpolates between them and writes `/tmp/check_CLIP.jpg` showing frames midway between keyframes. VIEW IT; where the interpolated grid is off by more than ~1/4 of a fret spacing, add a keyframe there.

Worked example (already in labels/r1a.json, frame 132; overlay /tmp/fit_r1a_132.jpg): nut 0 [[854,225],[896,301]], 1 [[784,237.5],[822.5,305]], 2 [[717.5,244],[755,312.5]], 3 [[646,247.5],[684,317.5]], 4 [[585,250],[621,325]], 14 [[90,280],[155,390]]. Residuals 2-9px = good.

## What the guitar looks like (read carefully)
- Footage is blurry 1999 camcorder upscaled 4x. The fretboard is DARK; fret wires appear as THICK LIGHT/CREAM BARS (glare). Label the CENTRE of each bar.
- Fret 0 = the fretboard-side edge of the white nut (the bright white block at the headstock end; usually at the right of the frame).
- Count wires outward from the nut: 1, 2, 3 ... Dot inlays sit in the SPACES between wires: dots in space 3 (between wire 2 and 3), 5, 7, 9, double dot at 12 (on Willie's Gibson). Use dots to confirm your count. (Tom Anderson clips tom1/tom2: verify the inlay pattern yourself; count from the nut regardless.)
- Fret 14 sits flush with the guitar body join (where the neck meets the body's upper edge, usually left of frame). Label 14 only when the join is clearly visible; the fretboard continues over the body beyond 14, so do not confuse those wires.
- Wires are slanted in the image (perspective); label Top and Bot separately, don't assume vertical.
- Use at least 4 different frets per keyframe and spread them out (nut + 2-3 near the nut + something far like 7/9/12/14). The hand will cover some; label only wires you can actually see. Never guess a covered wire. If the nut is off-frame, use the clearest wires with a confident count (confirmed by dots).
- Residuals above ~10px mean a mislabel or miscount - recheck.

## Keyframes
- Frame 0, the last frame, and roughly every 12 frames (~1s) in between. Add extra keyframes wherever the guitar moves quickly (check the `check` sheet). The first and last few frames of a window may be mid-camera-cut/zoom: label them honestly or as close as you can.
- Quality over speed, but keep moving: a typical keyframe = 1-2 zoom crops + 1 fit view.

## Done
When `check` shows the grid on the wires at all midpoints, reply to the parent with: clip key, number of keyframes, any frames where the neck was not visible / unlabelable, and anything ambiguous (e.g. unsure about the count). Do not modify any other clip's labels file.
