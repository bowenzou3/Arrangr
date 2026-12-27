"""
Synthetic song generator with exact ground truth, for testing Arrangr.

A song is a spec: key, tempo, meter, groove (genre-like accompaniment), a form
(sections with optional transposition = a real key change), chord progressions that
may change on any beat, and a sung melody generated from the chords.

Ground truth written next to the audio as JSON: beat-level chords, key per bar,
section starts/types, every sung note.
"""
from __future__ import annotations

import json
import subprocess

import numpy as np
import soundfile as sf

SR = 44100
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
QUAL = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "dim": (0, 3, 6)}
SUNG = {"verse", "pre", "chorus", "bridge"}


def hz(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=float) - 69) / 12)


def env(n, a, r):
    e = np.ones(n)
    na, nr = min(n, int(a * SR)), min(n, int(r * SR))
    e[:na] = np.linspace(0, 1, na)
    if nr:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def add(mix, sig, t):
    j = int(t * SR)
    if j >= len(mix) or j < 0:
        return
    k = min(len(sig), len(mix) - j)
    mix[j:j + k] += sig[:k]


def piano(m, dur, vel, decay=1.2):
    n = int((dur + 0.4) * SR)
    t = np.arange(n) / SR
    f = float(hz(m))
    s = sum((1 / k) * np.sin(2 * np.pi * f * k * np.sqrt(1 + 0.0004 * k * k) * t) * np.exp(-t * (decay + 0.7 * k))
            for k in range(1, 9) if f * k < SR / 2)
    cut = int(dur * SR)
    e = env(n, 0.004, 0.05)
    e[cut:] *= np.exp(-np.arange(n - cut) / SR * 25)
    return vel * s * e


def bass(m, dur, vel):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = float(hz(m))
    s = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t) + 0.25 * np.sin(6 * np.pi * f * t)
    return vel * s * env(n, 0.01, 0.06) * np.exp(-t * 0.5)


def kick():
    t = np.arange(int(0.25 * SR)) / SR
    return 0.9 * np.sin(2 * np.pi * (50 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 12)


def snare(rng):
    t = np.arange(int(0.2 * SR)) / SR
    return 0.35 * rng.standard_normal(len(t)) * np.exp(-t * 22)


def hat(rng):
    n = int(0.05 * SR)
    return 0.08 * np.diff(rng.standard_normal(n + 1)) * np.exp(-np.arange(n) / SR * 80)


def voice(notes, beat_s, t0, total_n, rng):
    out = np.zeros(total_n)
    for start, d, m in notes:
        dur = d * beat_s * 0.94
        n = int(dur * SR)
        t = np.arange(n) / SR
        vib = 0.35 * np.clip((t - 0.15) / 0.25, 0, 1) * np.sin(2 * np.pi * 5.6 * t)
        drift = 0.08 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6))
        scoop = -0.4 * np.exp(-t / 0.04)
        f = hz(m + vib + drift + scoop)
        ph = 2 * np.pi * np.cumsum(f) / SR
        s = np.zeros(n)
        for k in range(1, 16):
            fk = f * k
            g = (np.exp(-((fk - 750) / 180) ** 2) + 0.7 * np.exp(-((fk - 1150) / 200) ** 2)
                 + 0.25 * np.exp(-((fk - 2800) / 300) ** 2) + 0.15 / k)
            s += g * np.sin(k * ph)
        add(out, s * env(n, 0.05, 0.07), t0 + start * beat_s)
    return out


# ---------------------------------------------------------------------------
def chord_pcs(root, q):
    return [(root + i) % 12 for i in QUAL[q]]


def make_melody(chords, meter, groove, register, rng):
    """chords: list of (start_beat, beats, root_pc, quality) relative to the section.
    Returns [(start, dur, midi)] relative to the section; ends each 4 bars with a long note."""
    lo, hi = register
    t3 = 1 / 3
    if groove in ("ballad", "waltz"):
        pats = [[1, 1, 1], [2, 1], [1, 2], [3]] if meter == 3 else \
            [[1, 1, 2], [2, 2], [t3, t3, t3, 1, 2], [1.5, .5, 2], [1, t3, t3, t3, 2]]
    elif groove == "upbeat":
        pats = [[.5, .5, 1, .5, .5, 1], [1, .5, .5, 2], [.5, 1, .5, 1, 1], [1, 1, 1, 1]]
    else:
        pats = [[1, .5, .5, 1, 1], [1.5, .5, 1, 1], [1, 1, 2], [.5, .5, 1, 2], [1, 1, 1, 1],
                [t3, t3, t3, 1, 2]]
    total = sum(c[1] for c in chords)
    bar = meter
    notes = []
    prev = (lo + hi) // 2
    t = 0.0
    while t < total - 1e-6:
        bar_idx = int(t // bar)
        last_of_phrase = (bar_idx % 4) == 3
        if last_of_phrase:
            # end of a 4-bar phrase: a held note, often followed by a breath (rest)
            r = rng.random()
            rhythm = [2, -(bar - 2)] if r < 0.6 else ([bar - 1, 1] if t + bar < total else [bar])
        else:
            rhythm = pats[rng.integers(len(pats))]
            if abs(sum(rhythm) - bar) > 1e-6:
                rhythm = [1] * bar
        for d in rhythm:
            if t >= total - 1e-6:
                break
            if d < 0:                                       # a rest
                t += -d
                continue
            ch = next(c for c in chords if c[0] <= t + 1e-6 < c[0] + c[1])
            pcs = chord_pcs(ch[2], ch[3])
            t = round(t * 12) / 12                         # keep triplet arithmetic exact
            strong = abs(t - round(t)) < 1e-6 and (d >= 1)
            cands = [p for p in range(lo, hi + 1) if (p % 12) in pcs] if strong else \
                [p for p in range(lo, hi + 1) if (p % 12) in pcs or abs(p - prev) <= 2]
            cands = [p for p in cands if abs(p - prev) <= 5] or cands
            w = np.array([1.0 / (1 + abs(p - prev)) for p in cands])
            p = int(rng.choice(cands, p=w / w.sum()))
            notes.append((t, d, p))
            prev = p
            t += d
    return notes


def render(spec: dict, out_base: str):
    rng = np.random.default_rng(spec.get("seed", 1))
    bpm, meter, groove = spec["bpm"], spec["meter"], spec["groove"]
    B = 60.0 / bpm
    T0 = 0.5
    tonic, mode = spec["tonic"], spec["mode"]
    scale = [0, 2, 4, 5, 7, 9, 11] if mode == "major" else [0, 2, 3, 5, 7, 8, 10]

    # lay out sections
    sections, bar = [], 0
    for typ, nb, tr in spec["form"]:
        sections.append(dict(type=typ, start_bar=bar, bars=nb, transpose=tr))
        bar += nb
    n_bars = bar
    total_beats = n_bars * meter
    N = int((T0 + total_beats * B + 2.5) * SR)
    mix = np.zeros(N)
    vocal_notes, beat_chords, bar_keys = [], [None] * total_beats, [None] * n_bars
    mel_cache = {}

    for sec in sections:
        typ, tr = sec["type"], sec["transpose"]
        prog = spec["progressions"][typ]
        span = sec["bars"] * meter
        chords, t, i = [], 0.0, 0
        while t < span - 1e-6:
            deg, q, d = prog[i % len(prog)]
            d = min(d, span - t)
            chords.append((t, d, (tonic + deg + tr) % 12, q))
            t += d
            i += 1
        s0 = sec["start_bar"] * meter
        for c in chords:
            for b in range(int(c[0]), int(c[0] + c[1])):
                beat_chords[s0 + b] = NAMES[c[2]] + c[3]
        k = (tonic + tr) % 12
        for b in range(sec["bars"]):
            bar_keys[sec["start_bar"] + b] = NAMES[k] + (" major" if mode == "major" else " minor")

        loud = {"intro": .5, "verse": .6, "pre": .75, "chorus": 1.0, "bridge": .7, "outro": .5}[typ]
        drums = groove in ("pop", "upbeat") and typ in ("chorus", "pre", "bridge") or \
            (groove == "upbeat" and typ != "intro" and typ != "outro")
        for (cs, cd, root, q) in chords:
            pcs = QUAL[q]
            base = 55 + (root - 7) % 12
            if base > 62:
                base -= 12
            ch_notes = [base + iv for iv in pcs[:3]] + [base + 12]
            bm = 36 + (root % 12)
            if bm > 47:
                bm -= 12
            ts = T0 + (s0 + cs) * B
            if groove == "ballad":
                for mm in ch_notes:
                    add(mix, piano(mm, cd * B, .13 * loud, 0.8), ts)
                for j, mm in enumerate((ch_notes * 4)[: int(cd * 3)]):          # soft triplet arpeggio (12/8 feel)
                    add(mix, piano(mm + 12, B / 3, .11 * loud), ts + j * B / 3)
                add(mix, bass(bm, cd * B * .98, .3 * loud), ts)
            elif groove == "waltz":
                for bb in range(int(cd)):
                    pos = (cs + bb) % meter
                    if pos == 0:
                        add(mix, bass(bm, B * .95, .4 * loud), ts + bb * B)
                    else:
                        for mm in ch_notes[:3]:
                            add(mix, piano(mm, B * .9, .12 * loud), ts + bb * B)
            elif groove == "acoustic":
                strum = [0, 1, 1.5, 2.5, 3, 3.5] if meter == 4 else [0, 1, 2]
                for st in strum:
                    if st < cd:
                        for jj, mm in enumerate(ch_notes):
                            add(mix, piano(mm, .45 * B, .09 * loud, 4.0), ts + st * B + jj * 0.008)
                add(mix, bass(bm, cd * B * .9, .25 * loud), ts)
            elif groove == "upbeat":
                for e8 in np.arange(0.5, cd, 1.0):                            # off-beat stabs
                    for mm in ch_notes:
                        add(mix, piano(mm, .3 * B, .12 * loud, 3.0), ts + e8 * B)
                for e8 in np.arange(0, cd, .5):
                    add(mix, bass(bm, .45 * B, .3 * loud), ts + e8 * B)
            else:  # pop
                for bb in range(int(np.ceil(cd))):
                    for mm in ch_notes:
                        add(mix, piano(mm, B * .95, .1 * loud), ts + bb * B)
                add(mix, bass(bm, cd * B * .95, .33 * loud), ts)
        if drums:
            for bb in range(span):
                tb = T0 + (s0 + bb) * B
                pos = bb % meter
                if groove == "upbeat" or pos in (0, 2):
                    add(mix, kick() * loud, tb)
                if pos in (1, 3) and meter == 4:
                    add(mix, snare(rng) * loud, tb)
                for h in (0, .5):
                    add(mix, hat(rng) * loud, tb + h * B)

        if typ in SUNG:
            if typ not in mel_cache:
                reg = {"verse": (62, 72), "pre": (64, 74), "chorus": (67, 77), "bridge": (64, 74)}[typ]
                base_chords = [(c[0], c[1], (c[2] - tr) % 12, c[3]) for c in chords]
                mel_cache[typ] = make_melody(base_chords, meter, groove, reg, np.random.default_rng(sum(map(ord, typ)) + spec.get("seed", 1)))
            for (st, d, p) in mel_cache[typ]:
                if st < span:
                    vocal_notes.append((s0 + st, min(d, span - st), p + tr))

    gain = 0.11 * 10 ** (spec.get("vocal_db", 14) / 20)
    mix += gain * voice(vocal_notes, B, T0, N, rng)
    mix /= np.max(np.abs(mix)) * 1.05
    sf.write(out_base + ".wav", mix.astype(np.float32), SR)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out_base + ".wav", "-b:a", "192k",
                    out_base + ".mp3"], check=True)
    gt = dict(name=spec["name"], tempo=bpm, beats_per_bar=meter, first_downbeat_time=T0, groove=groove,
              key=NAMES[tonic] + (" major" if mode == "major" else " minor"),
              sections=[dict(type=s["type"], start_bar=s["start_bar"] + 1, bars=s["bars"], transpose=s["transpose"])
                        for s in sections],
              beat_chords=beat_chords, bar_keys=bar_keys,
              voice_notes=[list(v) for v in vocal_notes])
    json.dump(gt, open(out_base + ".json", "w"), indent=1)
    return gt


# ---------------------------------------------------------------------------
# The test songs
# ---------------------------------------------------------------------------
I, IV, V, vi, ii, iii = (0, ""), (5, ""), (7, ""), (9, "m"), (2, "m"), (4, "m")


def P(*items):
    return [(d, q, beats) for (d, q), beats in items]


SPECS = [
    # mid-tempo pop with pre-chorus, bridge and a real +2 key change for the last chorus;
    # verse has a chord change on beat 4 (3+1) and a push on beat 3
    dict(name="pop_keychange", seed=4, tonic=7, mode="major", bpm=100, meter=4, groove="pop",
         form=[("intro", 4, 0), ("verse", 8, 0), ("pre", 4, 0), ("chorus", 8, 0), ("verse", 8, 0), ("pre", 4, 0),
               ("chorus", 8, 0), ("bridge", 4, 0), ("chorus", 8, 2), ("outro", 4, 2)],
         progressions={"intro": P((I, 4), (IV, 4)), "verse": P((I, 3), (V, 1), (vi, 4), (IV, 2), (I, 2), (V, 4)),
                       "pre": P((ii, 4), (IV, 2), (V, 2)), "chorus": P((I, 4), (V, 4), (vi, 4), (IV, 4)),
                       "bridge": P((vi, 4), (IV, 4), (I, 4), (V, 4)), "outro": P((IV, 4), (I, 4))}),
    # slow ballad, no drums, half-bar harmonic rhythm
    dict(name="ballad", seed=7, tonic=3, mode="major", bpm=68, meter=4, groove="ballad",
         form=[("intro", 2, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0), ("outro", 2, 0)],
         progressions={"intro": P((I, 4), (IV, 4)), "verse": P((I, 2), (iii, 2), (IV, 2), (V, 2), (vi, 2), (IV, 2), (ii, 2), (V, 2)),
                       "chorus": P((IV, 4), (V, 4), (iii, 2), (vi, 2), (ii, 2), (V, 2)), "outro": P((IV, 4), (I, 4))}),
    # fast four-on-the-floor dance-pop in minor
    dict(name="upbeat_minor", seed=9, tonic=4, mode="minor", bpm=124, meter=4, groove="upbeat",
         form=[("intro", 4, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={"intro": P(((0, "m"), 4), ((8, ""), 4)), "verse": P(((0, "m"), 4), ((8, ""), 4), ((3, ""), 4), ((10, ""), 4)),
                       "chorus": P(((8, ""), 4), ((3, ""), 4), ((10, ""), 4), ((0, "m"), 4)), "outro": P(((0, "m"), 8))}),
    # 3/4 waltz
    dict(name="waltz", seed=2, tonic=2, mode="minor", bpm=84, meter=3, groove="waltz",
         form=[("intro", 4, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={"intro": P(((0, "m"), 3), ((5, "m"), 3), ((7, ""), 3), ((0, "m"), 3)),
                       "verse": P(((0, "m"), 3), ((5, "m"), 3), ((10, ""), 3), ((7, ""), 3)),
                       "chorus": P(((3, ""), 3), ((10, ""), 3), ((5, "m"), 3), ((7, "7"), 3)),
                       "outro": P(((5, "m"), 3), ((7, ""), 3), ((0, "m"), 6))}),
    # strummed acoustic, no drums
    dict(name="acoustic", seed=5, tonic=0, mode="major", bpm=104, meter=4, groove="acoustic",
         form=[("intro", 4, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={"intro": P((I, 4), (V, 4)), "verse": P((I, 4), (vi, 4), (IV, 4), (V, 4)),
                       "chorus": P((IV, 4), (I, 4), (V, 4), (vi, 2), (V, 2)), "outro": P((IV, 4), (I, 4))}),
]

if __name__ == "__main__":
    import os
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "songs"
    os.makedirs(out, exist_ok=True)
    for s in SPECS:
        if len(sys.argv) > 2 and s["name"] not in sys.argv[2:]:
            continue
        gt = render(s, os.path.join(out, s["name"]))
        print(s["name"], gt["key"], len(gt["voice_notes"]), "notes")
