"""Synthesize the narration sentence by sentence with Kokoro (offline neural TTS, ONNX).

Usage: python tts.py <models_dir> <out_dir>
The models directory must contain kokoro-v1.0.onnx and voices-v1.0.bin (kokoro-onnx release files).
Writes one WAV per sentence and timing.json with the duration of every sentence.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

sys.path.insert(0, str(Path(__file__).parent))
from script import PRONUNCIATION, SEGMENTS, SUBTITLE_OVERRIDES  # noqa: E402

VOICE = "af_heart"
SPEED = 1.1
LANG = "en-us"


def spoken(text: str) -> str:
    for a, b in PRONUNCIATION:
        text = text.replace(a, b)
    return text


def subtitle(text: str) -> str:
    for a, b in SUBTITLE_OVERRIDES.items():
        text = text.replace(a, b)
    return text


def main(models: str, out: str):
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    k = Kokoro(str(Path(models) / "kokoro-v1.0.onnx"), str(Path(models) / "voices-v1.0.bin"))
    timing = {}
    for seg, sentences in SEGMENTS.items():
        timing[seg] = []
        for i, sent in enumerate(sentences):
            tts_text = spoken(sent)
            key = hashlib.sha1(f"{VOICE}|{SPEED}|{tts_text}".encode()).hexdigest()[:12]
            wav = out_dir / f"{seg}_{i}_{key}.wav"
            if not wav.exists():
                samples, sr = k.create(tts_text, voice=VOICE, speed=SPEED, lang=LANG)
                # trim silence at both ends, keep a short natural tail
                thr = 0.004
                idx = np.where(np.abs(samples) > thr)[0]
                if len(idx):
                    samples = samples[max(0, idx[0] - int(0.03 * sr)): idx[-1] + int(0.12 * sr)]
                sf.write(wav, samples.astype(np.float32), sr)
            info = sf.info(wav)
            timing[seg].append({"text": subtitle(sent), "wav": str(wav), "dur": info.frames / info.samplerate,
                                "sr": info.samplerate})
            print(f"{seg}[{i}] {info.frames / info.samplerate:5.1f}s  {len(sent.split()):3d} words", flush=True)
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
    total = sum(s["dur"] for v in timing.values() for s in v)
    words = sum(len(s["text"].split()) for v in timing.values() for s in v)
    print(f"total speech {total / 60:.1f} min, {words} words")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
