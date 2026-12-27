"""Lyrics alignment test without a speech recognizer.

Speech recognition can't run offline here, so this simulates it: invented words with known
syllables are laid on a test song's true sung notes (1-3 notes per word, sometimes a melisma),
given realistic timing jitter (+/- 60 ms, words ending early or late), and fed to the pipeline
in place of the recognizer.  The score is: how many true notes end up carrying exactly the
syllable that was sung on them.
    python tests/test_lyrics.py tests/out/pop_keychange.mp3
"""
import json
import os
import sys

import music21 as m21
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import arrangr.pipeline as P  # noqa: E402
from arrangr.lyrics import Word  # noqa: E402

VOCAB = {1: ["love", "night", "fire", "you", "go", "heart", "time", "down", "light", "stay"],
         2: ["ba-by", "hon-ey", "mo-ment", "fall-ing", "lov-er", "danc-ing", "sum-mer"],
         3: ["ev-ery-thing", "pas-sion-fruit", "sat-ur-day", "beau-ti-ful", "mem-o-ry"]}


def fake_words(gt, rng):
    B = 60.0 / gt["tempo"]
    T0 = gt["first_downbeat_time"]
    notes = gt["voice_notes"]
    words, truth = [], {}                 # truth: note start beat -> syllable
    i = 0
    while i < len(notes):
        k = int(rng.choice([1, 1, 2, 2, 3]))
        grp = notes[i:i + k]
        # notes of one word must be contiguous (no rest inside a word)
        j = 1
        while j < len(grp) and abs(grp[j - 1][0] + grp[j - 1][1] - grp[j][0]) < 1e-6:
            j += 1
        grp = grp[:j]
        melisma = len(grp) >= 2 and rng.random() < 0.2      # last two notes on one syllable
        n_syl = len(grp) - 1 if melisma else len(grp)
        word = str(rng.choice([w for w in VOCAB[n_syl] if w.count("-") + 1 == n_syl] or VOCAB[n_syl]))
        syl = [s for s in word.split("-") if s] or [word]
        syl = (syl + [syl[-1]] * 3)[:n_syl]
        text = "".join(syl)
        st, en = grp[0][0], grp[-1][0] + grp[-1][1]
        jit = lambda: rng.uniform(-0.06, 0.06)
        words.append(Word(text, T0 + st * B + jit(), T0 + (en - 0.1) * B + jit()))
        for q, (s0, d, mm) in enumerate(grp[:n_syl]):
            truth[round(s0, 3)] = syl[q]
        i += len(grp)
    return words, truth


def main(audio):
    gt = json.load(open(audio[:-4] + ".json"))
    rng = np.random.default_rng(3)
    words, truth = fake_words(gt, rng)
    P.transcribe_words = lambda *a, **k: words           # stand in for the recognizer
    out = audio[:-4] + "_lyrics.musicxml"
    s = P.run(audio, out, P.Options(lyrics="auto"), log=lambda x: None)
    B = 60.0 / gt["tempo"]
    off = int(round((s["bar1_time"] - gt["first_downbeat_time"]) / B))
    sc = m21.converter.parse(out)
    got = {}
    for n in sc.parts[0].flatten().notes:
        if isinstance(n, m21.note.Note) and n.lyrics:
            got[round(float(n.offset) + off, 3)] = n.lyrics[0].text
    hit = sum(got.get(k) == v for k, v in truth.items())
    hyph = sum(1 for n in sc.parts[0].flatten().notes if isinstance(n, m21.note.Note) and n.lyrics
               and n.lyrics[0].syllabic in ("begin", "middle", "end"))
    print(f"{gt['name']:14} words {len(words):3}   syllables on the right note {hit}/{len(truth)} = "
          f"{hit / max(1, len(truth)):.0%}   hyphenated syllables {hyph}   summary {s['lyrics']}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(a)
