"""German number-word lexicon + Vosk grammar builder.

The whole point of the client's problem: the vocabulary is tiny and *closed*
(spoken number words), so a general-purpose recognizer that can emit any German
word is the wrong tool — it invents neighbours (zwei->drei, vier->für). Restrict
the recognizer to exactly these words and most confusions become impossible.

German spelling has traps a generic bidder misses:
  sechs -> sechzehn  (not "sechszehn")
  sieben -> siebzehn (not "siebenzehn")
Getting the lexicon right is half the accuracy.
"""
import json

# 0..20 — the core closed set for a numbers-teaching app. Extends to 0..99 by
# composing units + "und" + tens (einundzwanzig = ein+und+zwanzig).
UNITS = {
    0: "null", 1: "eins", 2: "zwei", 3: "drei", 4: "vier", 5: "fünf",
    6: "sechs", 7: "sieben", 8: "acht", 9: "neun", 10: "zehn",
    11: "elf", 12: "zwölf", 13: "dreizehn", 14: "vierzehn", 15: "fünfzehn",
    16: "sechzehn", 17: "siebzehn", 18: "achtzehn", 19: "neunzehn", 20: "zwanzig",
}

# Acoustically confusable pairs on this set — where a general recognizer bleeds.
# These are exactly the pairs a constrained grammar protects.
CONFUSION_PAIRS = [
    ("zwei", "drei"), ("vier", "fünf"), ("sechs", "sieben"),
    ("neun", "zehn"), ("dreizehn", "vierzehn"), ("sechzehn", "siebzehn"),
]


def words(max_n=20):
    return [UNITS[i] for i in range(max_n + 1)]


def vosk_grammar(max_n=20):
    """Vosk accepts a JSON grammar: a list with one space-joined phrase of the
    allowed words plus '[unk]' so out-of-set audio is rejected, not forced onto
    the nearest number."""
    vocab = " ".join(words(max_n))
    # ensure_ascii=False is load-bearing: with the default, json.dumps escapes
    # 'fünf' to the literal 6-char string 'fünf', and Vosk then reports the
    # word "missing in vocabulary". The grammar must carry real UTF-8 umlauts.
    return json.dumps([vocab, "[unk]"], ensure_ascii=False)


if __name__ == "__main__":
    print("words:", words())
    print("grammar:", vosk_grammar())
