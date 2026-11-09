"""Assemble the final video from the recording made by record.py.

Usage: python assemble.py <work_dir> <out_dir>
Produces in <out_dir>:
  TTF_demo_en.mp4            video with narration and burned-in English subtitles
  TTF_demo_en_softsubs.mp4   the same video without burned-in subtitles, with a selectable subtitle track
  TTF_demo_en.srt            English subtitles
  TTF_demo_narration.txt     full narration text
"""
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import soundfile as sf

WORK = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
REC = WORK / "rec"
ev = json.loads((REC / "events.json").read_text(encoding="utf-8"))
# remove the intervals marked as cuts (waiting for computations, with no narration) and close the gap
cuts, open_t = [], None
for t, n in ev["marks"]:
    if n == "cut:start":
        open_t = t
    elif n == "cut:end" and open_t is not None and t > open_t:
        cuts.append((open_t, t))
        open_t = None


def f(t):
    return t - sum(max(0.0, min(t, b) - a) for a, b in cuts)


if cuts:
    ev["frames"] = [(i, f(ts)) for i, ts in ev["frames"] if not any(a <= ts < b for a, b in cuts)]
    ev["audio"] = [(f(t), w) for t, w in ev["audio"]]
    ev["cues"] = [(f(s), f(e), x) for s, e, x in ev["cues"]]
    ev["marks"] = [(f(t), n) for t, n in ev["marks"]]
    ev["t_stop"] = f(ev["t_stop"])
frames = ev["frames"]
t0 = frames[0][1]
t_end = ev["t_stop"] - 0.0
total = t_end - t0
SR = 24000
FPS = 30
VW, VH, BAND = 1920, 1080, 110
CONTENT_H = VH - BAND
CHAPTERS = {
    "say:title": "Introduction", "say:welcome": "Welcome and data preparation", "say:data": "Step 1. Data",
    "say:population": "Step 2. Population", "say:timezero": "Steps 3 to 5. Study design",
    "say:covariates": "Step 6. Baseline covariates and DAG", "say:ps": "Steps 7 and 8. Propensity score and weighting",
    "say:diagnostics": "Step 9. Diagnostics", "say:survival": "Step 10. Survival analysis",
    "say:sensitivity": "Steps 11 and 11b. Sensitivity and multiverse", "say:cea": "Step 12. Cost-effectiveness",
    "say:report": "Step 13. Report and reproducibility", "say:report_html": "The automated report",
    "say:end": "Availability",
}

# ---- 1. frame list with exact durations -------------------------------------------------------------
lst = REC / "frames.txt"
with open(lst, "w") as fh:
    for i, (idx, ts) in enumerate(frames):
        nxt = frames[i + 1][1] if i + 1 < len(frames) else t_end
        d = max(nxt - ts, 0.001)
        fh.write(f"file 'frames/{idx:06d}.jpg'\nduration {d:.5f}\n")
    fh.write(f"file 'frames/{frames[-1][0]:06d}.jpg'\n")

# ---- 2. narration track -----------------------------------------------------------------------------
track = np.zeros(int((total + 2) * SR), dtype=np.float32)
for t, wav in ev["audio"]:
    x, sr = sf.read(wav, dtype="float32")
    assert sr == SR
    s = int(round((t - t0) * SR))
    track[s:s + len(x)] += x[: len(track) - s]
sf.write(WORK / "narration_raw.wav", track, SR)

# ---- 3. subtitles -----------------------------------------------------------------------------------
LINE = 72          # characters per line
MAX_CUE = 2 * LINE  # characters per cue (two lines)


def split_text(text: str) -> list[str]:
    if len(text) <= MAX_CUE:
        return [text]
    # prefer a break near the middle at a clause boundary
    mid = len(text) / 2
    cands = [m.end() for m in re.finditer(r"[,;:] ", text)]
    cands += [m.end() for m in re.finditer(r"\. ", text)]
    if cands:
        k = min(cands, key=lambda c: abs(c - mid))
    else:
        k = text.rfind(" ", 0, int(mid) + 1)
    return split_text(text[:k].strip()) + split_text(text[k:].strip())


cues = []
for s, e, text in ev["cues"]:
    parts = []
    for sentence in re.split(r"(?<=[.!?]) (?=[A-Z0-9])", text):
        parts += split_text(sentence)
    # merge very short fragments with their neighbour
    merged = []
    for p in parts:
        if merged and len(merged[-1]) + len(p) + 1 <= MAX_CUE and len(p) < 26:
            merged[-1] += " " + p
        else:
            merged.append(p)
    weights = [len(p) for p in merged]
    tot = sum(weights)
    cur = s
    for p, w in zip(merged, weights):
        dur = (e - s) * w / tot
        cues.append((cur - t0, cur - t0 + dur - 0.03, p))
        cur += dur


def wrap(text: str) -> list[str]:
    if len(text) <= LINE:
        return [text]
    lines = textwrap.wrap(text, width=int(len(text) / 2) + 6)
    return lines[:2] if len(lines) <= 2 else textwrap.wrap(text, width=LINE)


def ts_srt(x):
    h, r = divmod(max(x, 0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s - int(s)) * 1000)):03d}"


def ts_ass(x):
    h, r = divmod(max(x, 0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


srt = []
ass_events = []
for i, (a, b, text) in enumerate(cues, 1):
    lines = wrap(text)
    srt.append(f"{i}\n{ts_srt(a)} --> {ts_srt(b)}\n" + "\n".join(lines) + "\n")
    ass_events.append(f"Dialogue: 0,{ts_ass(a)},{ts_ass(b)},Default,,0,0,0,,{'\\N'.join(lines)}")
(OUT / "TTF_demo_en.srt").write_text("\n".join(srt), encoding="utf-8")
ass = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {VW}
PlayResY: {VH}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Inter,37,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,2,60,60,12,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""" + "\n".join(ass_events) + "\n"
(WORK / "subs.ass").write_text(ass, encoding="utf-8")

# plain-text transcript, one paragraph per narrated segment
paragraphs, current, last_end = [], [], None
for s_, e_, text in ev["cues"]:
    if last_end is not None and s_ - last_end > 2.5:
        paragraphs.append(" ".join(current))
        current = []
    current.append(text)
    last_end = e_
paragraphs.append(" ".join(current))
(OUT / "TTF_demo_narration.txt").write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")

# ---- 4. chapters ------------------------------------------------------------------------------------
seen = set()
chap = [";FFMETADATA1"]
marks = [(t - t0, name) for t, name in ev["marks"] if name in CHAPTERS and name not in seen and not seen.add(name)]
for i, (t, name) in enumerate(marks):
    start = 0 if i == 0 else int(max(t - 0.5, 0) * 1000)
    end = int((marks[i + 1][0] - 0.5) * 1000) if i + 1 < len(marks) else int(total * 1000)
    chap += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={end}", f"title={CHAPTERS[name]}"]
(WORK / "chapters.txt").write_text("\n".join(chap) + "\n", encoding="utf-8")

# ---- 5. encode --------------------------------------------------------------------------------------
vf_base = (f"fps={FPS},scale={VW}:{CONTENT_H}:flags=lanczos,pad={VW}:{VH}:0:0:color=0x0b1220")
af = "aresample=48000,loudnorm=I=-16:TP=-1.5:LRA=11"
common = ["-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
          "-movflags", "+faststart"]


def run(cmd):
    print(" ".join(cmd[:6]), "...", flush=True)
    subprocess.run(cmd, check=True)


burn = ["ffmpeg", "-y", "-loglevel", "error", "-nostats", "-f", "concat", "-safe", "0", "-i", str(lst), "-i",
        str(WORK / "narration_raw.wav"), "-i", str(WORK / "chapters.txt"), "-map_metadata", "2",
        "-vf", f"{vf_base},subtitles={WORK / 'subs.ass'}:fontsdir=/usr/share/fonts/opentype/inter,format=yuv420p",
        "-af", af, "-map", "0:v", "-map", "1:a", "-t", f"{total:.3f}", *common, str(OUT / "TTF_demo_en.mp4")]
run(burn)
soft_base = ["ffmpeg", "-y", "-loglevel", "error", "-nostats", "-f", "concat", "-safe", "0", "-i", str(lst), "-i",
             str(WORK / "narration_raw.wav"), "-i", str(WORK / "chapters.txt"), "-i", str(OUT / "TTF_demo_en.srt"),
             "-map_metadata", "2", "-vf", vf_base + ",format=yuv420p", "-af", af, "-map", "0:v", "-map", "1:a",
             "-map", "3:s", "-t", f"{total:.3f}", *common, "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
             "-metadata:s:s:0", "title=English", str(OUT / "TTF_demo_en_softsubs.mp4")]
if "--no-soft" not in sys.argv:
    run(soft_base)
print(f"duration {total / 60:.2f} min; cues {len(cues)}")
