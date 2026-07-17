"""Vosk recognizer, two modes on the SAME audio:
  - unconstrained: full German model, may emit any word
  - constrained  : grammar = number words only

Plus a 16 kHz mono loader (Vosk's acoustic model is 16 kHz) and an optional
white-noise injector to measure robustness — the real question for a classroom
app is not "does it work in a silent room" but "how fast does it degrade."
"""
import json
import wave
import numpy as np
from vosk import Model, KaldiRecognizer, SetLogLevel

SetLogLevel(-1)  # silence kaldi chatter


def load_wav_16k_mono(path, snr_db=None, seed=0):
    w = wave.open(path, "rb")
    rate, ch = w.getframerate(), w.getnchannels()
    data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
    w.close()
    if ch == 2:
        data = data[::2]
    if rate != 16000:  # linear resample to 16 kHz
        n = int(round(len(data) * 16000 / rate))
        data = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(data)), data)
    if snr_db is not None:  # add white noise at a target SNR
        rng = np.random.default_rng(seed)
        sig_p = np.mean(data ** 2) + 1e-9
        noise_p = sig_p / (10 ** (snr_db / 10))
        data = data + rng.normal(0, np.sqrt(noise_p), len(data))
    return np.clip(data, -32768, 32767).astype(np.int16).tobytes()


def recognize(model, pcm16k, grammar=None):
    rec = KaldiRecognizer(model, 16000, grammar) if grammar else KaldiRecognizer(model, 16000)
    rec.AcceptWaveform(pcm16k)
    return json.loads(rec.FinalResult()).get("text", "").strip()


def load_model(path="models/vosk-model-small-de-0.15"):
    return Model(path)


def grammar_dropped_words(model, grammar, words):
    """Vosk logs 'Ignoring word missing in vocabulary' to C-level stderr when a
    grammar word isn't in the model's runtime symbol table. Capture that once so
    we can report the limitation honestly and score a fair head-to-head on the
    words the grammar actually supports. Returns the set of dropped words."""
    import os, tempfile, re
    with tempfile.TemporaryFile(mode="w+") as tmp:
        old = os.dup(2)
        os.dup2(tmp.fileno(), 2)
        SetLogLevel(0)  # re-enable warnings just for this probe
        try:
            KaldiRecognizer(model, 16000, grammar)
        finally:
            SetLogLevel(-1)
            os.dup2(old, 2); os.close(old)
        tmp.seek(0)
        log = tmp.read()
    dropped = set()
    for m in re.findall(r"Ignoring word missing in vocabulary: '([^']+)'", log):
        w = m.encode().decode("unicode_escape")  # 'f\\u00fcnf' -> 'fünf'
        if w in words:
            dropped.add(w)
    return dropped
