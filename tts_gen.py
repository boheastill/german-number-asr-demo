"""Generate the German number-word test set with piper (offline neural TTS).

HONEST FRAME: this is ONE synthetic voice (piper de_DE-thorsten), clean studio
audio. It is a controlled test harness to measure the *relative* gain of
constrained decoding — NOT a claim about real children's speech in a noisy
classroom. Drop real .wav recordings into samples/ with the same naming
(<number>.wav) and compare.py measures those instead. Real tuning happens on the
client's real audio.
"""
import subprocess
import sys
from pathlib import Path
from german_numbers import UNITS

VOICE = "tts/de_DE-thorsten-medium.onnx"
OUT = Path("samples")


def gen(max_n=20):
    OUT.mkdir(exist_ok=True)
    for n in range(max_n + 1):
        word = UNITS[n]
        out = OUT / f"{n:02d}_{word}.wav"
        p = subprocess.run([sys.executable, "-m", "piper", "-m", VOICE, "-f", str(out)],
                           input=word.encode(), capture_output=True)
        if p.returncode != 0:
            print("FAIL", word, p.stderr.decode()[-200:]); return
        print("ok", out.name)


if __name__ == "__main__":
    gen()
