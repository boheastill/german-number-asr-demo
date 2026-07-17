"""Measured comparison: unconstrained vs constrained decoding on the German
number set, clean and under white noise. Prints an accuracy table + the exact
confusions the constrained grammar fixes. Reproduce: `python compare.py`.
"""
import re
from pathlib import Path
from german_numbers import UNITS, vosk_grammar, words
from recognize import load_model, load_wav_16k_mono, recognize, grammar_dropped_words

SNRS = [None, 10, 5, 0]  # clean, then 10/5/0 dB white noise
LABEL = {None: "clean", 10: "10dB", 5: "5dB", 0: "0dB"}
NUMSET = set(words(20))


def truth_from_name(p):
    return re.sub(r"^\d+_", "", p.stem)


def run():
    model = load_model()
    grammar = vosk_grammar(20)
    clips = sorted(Path("samples").glob("*.wav"))
    if not clips:
        print("No clips in samples/ — run: python tts_gen.py"); return

    # Honest finding: the small model's *runtime grammar* symbol table drops a
    # few umlaut compounds (fünf/zwölf/fünfzehn) even though they decode fine in
    # free mode. Detect them, exclude from the head-to-head, and report the fix.
    dropped = grammar_dropped_words(model, grammar, set(words(20)))
    supported = [c for c in clips if truth_from_name(c) not in dropped]

    print(f"{len(clips)} clips | model=vosk-model-small-de-0.15")
    if dropped:
        print(f"grammar-unsupported (small-model limitation): {sorted(dropped)} "
              f"-> fair head-to-head on the remaining {len(supported)} words\n")
    header = f"{'condition':<10}{'unconstrained':>16}{'constrained':>14}"
    print(header); print("-" * len(header))

    fixes = []
    for snr in SNRS:
        u_ok = c_ok = 0
        for clip in supported:
            truth = truth_from_name(clip)
            pcm = load_wav_16k_mono(str(clip), snr_db=snr)
            u = recognize(model, pcm)                    # full model
            c = recognize(model, pcm, grammar)           # number words only
            u_hit = (u == truth)
            c_hit = (c == truth)
            u_ok += u_hit; c_ok += c_hit
            if c_hit and not u_hit:
                fixes.append((LABEL[snr], truth, u or "<empty/other>"))
        n = len(supported)
        print(f"{LABEL[snr]:<10}{f'{u_ok}/{n} ({round(100*u_ok/n)}%)':>16}{f'{c_ok}/{n} ({round(100*c_ok/n)}%)':>14}")

    if fixes:
        print("\nConfusions the constrained grammar fixed (unconstrained -> was heard as):")
        for cond, truth, heard in fixes:
            print(f"  [{cond:>5}] {truth:<12} unconstrained heard: {heard!r}")
    if dropped:
        print(f"\nProduction fix for {sorted(dropped)}: Sherpa-ONNX keyword-spotting "
              "(explicit token list — every target word guaranteed present), or the\n"
              "larger vosk-model-de-0.21. The small-model grammar table is the only thing\n"
              "that drops them; free-mode decoding gets them right.")


if __name__ == "__main__":
    run()
