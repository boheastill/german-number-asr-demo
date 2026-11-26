# German number-word ASR — constrained decoding, measured

A runnable demo for one specific problem: **recognising spoken German number
words** (`null`…`zwanzig`) reliably, on-device, on Windows — the kind of thing a
numbers-teaching app needs.

The point it proves: for a *closed* vocabulary, a general-purpose recogniser is
the wrong tool. It can emit any German word, so it hears `sieben` → `bieten`,
`zehn` → `den`, `fünf` → `van`. Restrict the decoder to exactly the number words
(a **constrained grammar** / keyword spotting) and those confusions become
impossible. The payoff shows up where it matters — under noise, i.e. a real
classroom, not a silent studio.

![accuracy](docs/accuracy.png)

## Measured result (reproduce with `python compare.py`)

Same audio, same model (`vosk-model-small-de-0.15`), scored on German numbers
0–20, then re-scored with white noise added at three SNRs:

| condition | unconstrained (full model) | constrained (number words) |
|-----------|:--------------------------:|:--------------------------:|
| clean     | 86 % | 81 % |
| 10 dB     | 43 % | **57 %** |
| 5 dB      | 14 % | **52 %** |
| 0 dB      | 10 % | **38 %** |

On pristine audio a general model is fine (marginally ahead). The instant noise
enters, constrained decoding pulls away — at 5 dB it recognises **52 % vs 14 %**,
because the errors the general model makes are all *other real German words* that
the grammar forbids.

## Honest frame (please read before trusting a number)

- The test set is **one synthetic voice** (piper `de_DE-thorsten`), clean studio
  audio + synthetic white noise. This measures the **relative** gain of
  constrained decoding — it is **not** a claim about real children's speech in a
  real room. Drop real `.wav` recordings into `samples/` (named `NN_word.wav`)
  and `compare.py` scores those instead.
- Small model, on purpose (fast, ~45 MB, ships in an app). A larger model or a
  fine-tune moves the absolute numbers; the *shape* (constraint wins under noise)
  is the transferable finding.
- One real gotcha I hit and fixed, documented in `german_numbers.py`: Vosk's
  grammar must carry **real UTF-8 umlauts** — `json.dumps` with its default
  `ensure_ascii=True` escapes `fünf` to a literal `fünf`, and Vosk then
  silently drops it as "missing in vocabulary". A one-line trap that quietly
  kills three of your target words.

## The production approaches (what I'd actually recommend)

1. **Constrained grammar** (this demo, Vosk) — simplest, offline, and already
   robust. Good default.
2. **Sherpa-ONNX keyword spotting** — an explicit keyword/token list, so every
   target word is guaranteed present and you get per-word confidence to reject
   uncertain input instead of guessing. Best when the vocabulary is truly fixed.
3. **Streaming** for instant feedback (recognise as the child speaks), plus a
   confidence threshold so the app can say "say it again" rather than accept a
   low-confidence wrong number.

Cloud AI ASR is deliberately *not* the lead here: a children's app wants
on-device (privacy/GDPR, offline classroom, zero per-call cost, low latency). It
stays a selectable fallback for open-vocabulary needs, not the default.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/fetch_assets.sh                      # vosk German model (+ piper voice)
python compare.py                                 # the measured table above
```
`samples/` (the 21 generated clips) is committed, so `compare.py` runs after
fetching just the model. To regenerate the audio: `python tts_gen.py`.

## Files
- `german_numbers.py` — German number lexicon 0–20 (0–99 ready) + Vosk grammar builder (umlaut fix)
- `recognize.py` — 16 kHz loader + white-noise injector + unconstrained/constrained recognisers
- `compare.py` — the measured head-to-head, clean and under noise
- `tts_gen.py` — regenerate the German number test set with piper

MIT.

---

**Need reliable on-device / noisy-environment speech recognition for a dedicated workflow?** I build constrained offline ASR pipelines and hardware-facing prototypes with measured benchmarks before you commit. **[3-day Feasibility Sprint ($750)](https://boheastill.com/sprint/?r=gh-german-asr)** · **[hi@boheastill.com](mailto:hi@boheastill.com)** · **[boheastill.com](https://boheastill.com/?r=gh-german-asr)**
