"""
Synthetic song generator with exact ground truth, for testing Arrangr.

A song is a spec: key, tempo, meter, groove (genre-like accompaniment), a form
(sections with optional transposition = a real key change), chord progressions that
may change on any beat, and a sung melody generated from the chords.

Grooves (one per genre): pop, ballad, upbeat, waltz, acoustic (the original five) and
hiphop, passion (a Passionfruit-like tropical-house / R&B-rap hybrid), rock, rnb, latin
(reggaeton dembow), country (boom-chick), edm (four-on-the-floor with build-ups and an
instrumental drop).

Ground truth written next to the audio as JSON: beat-level chords, key per bar,
section starts/types, every sung note, the genre.
"""
from __future__ import annotations

import json
import subprocess

import numpy as np
import soundfile as sf

SR = 44100
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
QUAL = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "dim": (0, 3, 6),
        "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11), "5": (0, 7)}
SUNG = {"verse", "pre", "chorus", "bridge"}
LOUD = {"intro": .5, "verse": .6, "pre": .75, "chorus": 1.0, "bridge": .7, "outro": .5, "drop": 1.0,
        "talk": .4}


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


# ---------------------------------------------------------------- instruments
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


def rhodes(m, dur, vel):
    """Electric piano: few harmonics, bell-ish attack, long sustain."""
    n = int((dur + 0.3) * SR)
    t = np.arange(n) / SR
    f = float(hz(m))
    s = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) * np.exp(-t * 3) \
        + 0.15 * np.sin(2 * np.pi * 7 * f * t) * np.exp(-t * 18)
    cut = int(dur * SR)
    e = env(n, 0.006, 0.05) * np.exp(-t * 0.6)
    e[cut:] *= np.exp(-np.arange(n - cut) / SR * 18)
    return vel * s * e


def guitar_dist(ms, dur, vel):
    """Distorted power chord (clipped saws)."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.zeros(n)
    for m in ms:
        f = float(hz(m))
        s += 2 * ((t * f) % 1.0) - 1
    s = np.tanh(3.0 * s / len(ms))
    return vel * s * env(n, 0.003, 0.02)


def saw_pad(ms, dur, vel, pump_beat=None):
    """Detuned supersaw pad, optionally side-chain pumped every beat."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    s = np.zeros(n)
    for m in ms:
        for det in (-0.08, 0, 0.08):
            f = float(hz(m + det))
            s += 2 * ((t * f) % 1.0) - 1
    s /= 3 * len(ms)
    # gentle low-pass (one-pole) so it is a pad, not a buzz
    from scipy.signal import lfilter
    out = lfilter([0.12], [1, -0.88], s)
    e = env(n, 0.08, 0.15)
    if pump_beat:
        ph = (t % pump_beat) / pump_beat
        e *= 0.25 + 0.75 * np.clip(ph / 0.45, 0, 1)
    return vel * out * e


def lead_synth(m, dur, vel):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = float(hz(m))
    s = 0.6 * np.sign(np.sin(2 * np.pi * f * t)) + 0.4 * (2 * ((t * f) % 1.0) - 1)
    return vel * s * env(n, 0.004, 0.03)


def bass(m, dur, vel):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = float(hz(m))
    s = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t) + 0.25 * np.sin(6 * np.pi * f * t)
    return vel * s * env(n, 0.01, 0.06) * np.exp(-t * 0.5)


def bass808(m, dur, vel):
    """808: a sine with a pitch drop at the start and a long tail."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = float(hz(m)) * (1 + 0.5 * np.exp(-t * 40))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    return vel * np.tanh(1.5 * s) * env(n, 0.003, 0.08) * np.exp(-t * 0.8)


def kick():
    t = np.arange(int(0.25 * SR)) / SR
    return 0.9 * np.sin(2 * np.pi * (50 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 12)


def snare(rng, g=0.35):
    t = np.arange(int(0.2 * SR)) / SR
    return g * rng.standard_normal(len(t)) * np.exp(-t * 22)


def rim(rng):
    t = np.arange(int(0.05 * SR)) / SR
    return 0.25 * (np.sin(2 * np.pi * 1700 * t) + 0.5 * rng.standard_normal(len(t))) * np.exp(-t * 90)


def hat(rng, g=0.08):
    n = int(0.05 * SR)
    return g * np.diff(rng.standard_normal(n + 1)) * np.exp(-np.arange(n) / SR * 80)


def open_hat(rng):
    n = int(0.18 * SR)
    return 0.07 * np.diff(rng.standard_normal(n + 1)) * np.exp(-np.arange(n) / SR * 18)


def voice(notes, beat_s, t0, total_n, rng, formant_shift=1.0):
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
            F = formant_shift
            g = (np.exp(-((fk - 750 * F) / 180) ** 2) + 0.7 * np.exp(-((fk - 1150 * F) / 200) ** 2)
                 + 0.25 * np.exp(-((fk - 2800 * F) / 300) ** 2) + 0.15 / k)
            s += g * np.sin(k * ph)
        add(out, s * env(n, min(0.05, dur / 4), min(0.07, dur / 4)), t0 + start * beat_s)
    return out


def rap_voice(notes, beat_s, t0, total_n, rng, formant_shift=1.0):
    """Rapped syllables: the pitch slides through 1-3 semitones and never settles, with a
    consonant burst at each onset (rhythm is exact, pitch is only a contour)."""
    out = np.zeros(total_n)
    for start, d, m in notes:
        dur = d * beat_s * 0.85
        n = int(dur * SR)
        t = np.arange(n) / SR
        slide = rng.choice([-1, 1]) * rng.uniform(1.0, 3.0)
        f = hz(m + slide * (t / max(dur, 1e-3) - 0.5) + 0.6 * np.sin(2 * np.pi * rng.uniform(3, 7) * t))
        ph = 2 * np.pi * np.cumsum(f) / SR
        s = np.zeros(n)
        F = formant_shift
        for k in range(1, 16):
            fk = f * k
            g = (np.exp(-((fk - 700 * F) / 200) ** 2) + 0.7 * np.exp(-((fk - 1200 * F) / 220) ** 2) + 0.15 / k)
            s += g * np.sin(k * ph)
        s += 1.5 * rng.standard_normal(n) * np.exp(-t * 60)            # consonant
        add(out, s * env(n, min(0.01, dur / 4), min(0.04, dur / 4)), t0 + start * beat_s)
    return out


def speech(dur, rng):
    """Unpitched talking + room noise (no beat, no harmony): a spoken intro sample."""
    n = int(dur * SR)
    out = 0.02 * rng.standard_normal(n)
    t = 0.0
    while t < dur - 0.3:
        L = rng.uniform(0.12, 0.35)
        m = int(L * SR)
        tt = np.arange(m) / SR
        f0 = rng.uniform(95, 140) * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(2, 5) * tt))   # glides, no notes
        ph = 2 * np.pi * np.cumsum(f0) / SR
        s = sum(np.exp(-((f0 * k - rng.uniform(500, 900)) / 250) ** 2) * np.sin(k * ph) for k in range(1, 20))
        s += 0.5 * rng.standard_normal(m) * np.exp(-tt * 30)                     # consonant
        add(out, 0.25 * s * env(m, 0.02, 0.05), t)
        t += L + rng.uniform(0.03, 0.4)
    return out


def reverb(x, secs=1.6, wet=0.45, rng=None):
    rng = rng or np.random.default_rng(0)
    n = int(secs * SR)
    ir = rng.standard_normal(n) * np.exp(-np.arange(n) / SR * (6.9 / secs))
    ir /= np.sqrt(np.sum(ir ** 2))
    from scipy.signal import fftconvolve
    w = fftconvolve(x, ir)[:len(x)]
    return (1 - wet) * x + wet * w


# ---------------------------------------------------------------------------
def chord_pcs(root, q):
    return [(root + i) % 12 for i in QUAL[q]]


T3 = 1 / 3
MELODY_RHYTHMS = {
    # straight genres: eighths and sixteenths, NO triplets (real pop/rock/country/latin/EDM tunes rarely use them)
    "pop": [[1, .5, .5, 1, 1], [1.5, .5, 1, 1], [1, 1, 2], [.5, .5, 1, 2], [1, 1, 1, 1], [T3, T3, T3, 1, 2]],
    "upbeat": [[.5, .5, 1, .5, .5, 1], [1, .5, .5, 2], [.5, 1, .5, 1, 1], [1, 1, 1, 1]],
    "acoustic": [[1, .5, .5, 1, 1], [1.5, .5, 1, 1], [1, 1, 2], [.5, .5, 1, 2], [1, 1, 1, 1]],
    "ballad": [[1, 1, 2], [2, 2], [T3, T3, T3, 1, 2], [1.5, .5, 2], [1, T3, T3, T3, 2]],
    "waltz": [[1, 1, 1], [2, 1], [1, 2], [3]],
    "hiphop": [[.5, .25, .25, .5, .5, 1, 1], [.25, .25, .5, .25, .25, .5, 1, 1], [.5, .5, .5, .5, 1, 1],
               [.75, .25, .5, .5, 1, 1], [.5, .25, .25, .5, .25, .25, 2]],
    "passion": [[.5, .25, .25, .5, .5, 2], [.75, .25, .5, .5, 1, 1], [.5, .5, .25, .25, .5, 2],
                [1, .5, .5, 1, 1], [.25, .25, .5, 1, 2]],
    "rock": [[.5, .5, .5, .5, 1, 1], [1, .5, .5, 1, 1], [1, 1, 2], [.5, .5, 1, .5, .5, 1]],
    "rnb": [[T3, T3, T3, 1, 2], [1.5, .5, 2], [1, .5, .25, .25, 2], [.5, .5, T3, T3, T3, 2], [2, 1, 1]],
    "latin": [[.75, .75, .5, 1, 1], [.5, .5, .25, .25, .5, 2], [1, .5, .5, 1, 1], [.75, .75, .5, 2]],
    "country": [[1, .5, .5, 1, 1], [.5, .5, 1, 2], [1, 1, 1, 1], [1.5, .5, 2]],
    "edm": [[1, .5, .5, 1, 1], [.5, .5, .5, .5, 2], [1, 1, 2], [1.5, .5, 1, 1]],
}


def make_melody(chords, meter, groove, register, rng):
    """chords: list of (start_beat, beats, root_pc, quality) relative to the section.
    Returns [(start, dur, midi)] relative to the section; ends each 4 bars with a long note."""
    lo, hi = register
    pats = MELODY_RHYTHMS.get(groove, MELODY_RHYTHMS["pop"])
    if meter == 3:
        pats = MELODY_RHYTHMS["waltz"]
    total = sum(c[1] for c in chords)
    bar = meter
    notes = []
    prev = (lo + hi) // 2
    t = 0.0
    narrow = groove in ("hiphop", "passion")
    while t < total - 1e-6:
        bar_idx = int(t // bar)
        last_of_phrase = (bar_idx % 4) == 3
        if last_of_phrase:
            r = rng.random()
            rhythm = [2, -(bar - 2)] if r < 0.6 else ([bar - 1, 1] if t + bar < total else [bar])
        else:
            rhythm = pats[rng.integers(len(pats))]
            if abs(sum(rhythm) - bar) > 1e-6:
                rhythm = [1] * bar
        for d in rhythm:
            if t >= total - 1e-6:
                break
            if d < 0:
                t += -d
                continue
            ch = next(c for c in chords if c[0] <= t + 1e-6 < c[0] + c[1])
            pcs = chord_pcs(ch[2], ch[3])
            t = round(t * 12) / 12
            strong = abs(t - round(t)) < 1e-6 and (d >= 1)
            cands = [p for p in range(lo, hi + 1) if (p % 12) in pcs] if strong else \
                [p for p in range(lo, hi + 1) if (p % 12) in pcs or abs(p - prev) <= 2]
            cands = [p for p in cands if abs(p - prev) <= (3 if narrow else 5)] or cands
            w = np.array([1.0 / (1 + abs(p - prev)) for p in cands])
            if narrow and prev in cands:
                w[cands.index(prev)] *= 3          # rap-singing repeats notes
            p = int(rng.choice(cands, p=w / w.sum()))
            notes.append((t, d, p))
            prev = p
            t += d
    return notes


# ---------------------------------------------------------------------------
def _voicing(root, q):
    pcs = QUAL[q]
    base = 55 + (root - 7) % 12
    if base > 62:
        base -= 12
    ch = [base + iv for iv in pcs]
    if len(ch) == 3:
        ch.append(base + 12)
    bm = 36 + (root % 12)
    if bm > 47:
        bm -= 12
    return ch, bm


def accompany(mix, groove, typ, chords, s0, ts_of, B, meter, rng, loud):
    """Harmony + bass for one section."""
    for (cs, cd, root, q) in chords:
        ch, bm = _voicing(root, q)
        ts = ts_of(s0 + cs)
        if groove == "ballad":
            for mm in ch:
                add(mix, piano(mm, cd * B, .13 * loud, 0.8), ts)
            for j, mm in enumerate((ch * 4)[: int(cd * 3)]):
                add(mix, piano(mm + 12, B / 3, .11 * loud), ts + j * B / 3)
            add(mix, bass(bm, cd * B * .98, .3 * loud), ts)
        elif groove == "waltz":
            for bb in range(int(cd)):
                if (cs + bb) % meter == 0:
                    add(mix, bass(bm, B * .95, .4 * loud), ts + bb * B)
                else:
                    for mm in ch[:3]:
                        add(mix, piano(mm, B * .9, .12 * loud), ts + bb * B)
        elif groove == "acoustic":
            for st in ([0, 1, 1.5, 2.5, 3, 3.5] if meter == 4 else [0, 1, 2]):
                if st < cd:
                    for jj, mm in enumerate(ch):
                        add(mix, piano(mm, .45 * B, .09 * loud, 4.0), ts + st * B + jj * 0.008)
            add(mix, bass(bm, cd * B * .9, .25 * loud), ts)
        elif groove == "upbeat":
            for e8 in np.arange(0.5, cd, 1.0):
                for mm in ch:
                    add(mix, piano(mm, .3 * B, .12 * loud, 3.0), ts + e8 * B)
            for e8 in np.arange(0, cd, .5):
                add(mix, bass(bm, .45 * B, .3 * loud), ts + e8 * B)
        elif groove in ("hiphop", "passion"):
            for mm in ch:                                   # sustained Rhodes
                add(mix, rhodes(mm, cd * B, .09 * loud), ts)
            if groove == "passion":                         # muted off-beat Rhodes chops
                for e8 in np.arange(0.5, cd, 1.0):
                    for mm in ch:
                        add(mix, rhodes(mm + 12, .2 * B, .04 * loud), ts + e8 * B)
            if typ not in ("intro", "talk"):
                hits = [0, 1.5, 2.75] if groove == "hiphop" else [0, 1.5, 2, 3.5]
                for bar0 in np.arange(0, cd, meter):
                    for h in hits:
                        if bar0 + h < cd:
                            add(mix, bass808(bm - 12 if bm >= 40 else bm, .9 * B, .5 * loud), ts + (bar0 + h) * B)
        elif groove == "rock":
            pw = [bm + 12, bm + 19, bm + 24]
            for e8 in np.arange(0, cd, .5):
                add(mix, guitar_dist(pw, .45 * B, .10 * loud), ts + e8 * B)
                add(mix, bass(bm, .45 * B, .3 * loud), ts + e8 * B)
        elif groove == "rnb":
            for mm in ch:
                add(mix, rhodes(mm, cd * B, .1 * loud), ts)
            for bar0 in np.arange(0, cd, meter):
                for h, d in ((0, 1.5), (1 + 2 * T3, 1), (2.5, 1.5)):
                    if bar0 + h < cd:
                        add(mix, bass(bm, d * B * .9, .32 * loud), ts + (bar0 + h) * B)
        elif groove == "latin":
            for h in (0, .75, 1.5, 2, 2.75, 3.5):           # tresillo-ish piano stabs
                if h < cd:
                    for mm in ch:
                        add(mix, piano(mm, .25 * B, .09 * loud, 3.0), ts + h * B)
            for h in (0, 1.5, 2, 3.5):
                if h < cd:
                    add(mix, bass(bm, .5 * B, .35 * loud), ts + h * B)
        elif groove == "country":
            fifth = bm + 7 if bm + 7 <= 47 else bm - 5
            for bb in range(int(cd)):
                pos = (cs + bb) % meter
                if pos in (0, 2):
                    add(mix, bass(bm if pos == 0 else fifth, B * .9, .38 * loud), ts + bb * B)
                else:
                    for jj, mm in enumerate(ch[:3]):
                        add(mix, piano(mm, .4 * B, .11 * loud, 4.0), ts + bb * B + jj * 0.01)
        elif groove == "edm":
            pump = B if typ in ("chorus", "drop") else None
            add(mix, saw_pad([m + 12 for m in ch[:3]], cd * B, .22 * loud, pump), ts)
            if typ in ("chorus", "drop"):
                for e8 in np.arange(0.5, cd, 1.0):
                    add(mix, bass(bm, .4 * B, .4 * loud), ts + e8 * B)
            else:
                for h in np.arange(0, cd, .5):                 # plucks
                    add(mix, piano(ch[int(2 * h) % len(ch)] + 12, .2 * B, .07 * loud, 6.0), ts + h * B)
                add(mix, bass(bm, cd * B * .9, .2 * loud), ts)
        else:  # pop
            for bb in range(int(np.ceil(cd))):
                for mm in ch:
                    add(mix, piano(mm, B * .95, .1 * loud), ts + bb * B)
            add(mix, bass(bm, cd * B * .95, .33 * loud), ts)


def drums(mix, groove, typ, span, s0, ts_of, B, meter, rng, loud):
    on = {
        "pop": typ in ("chorus", "pre", "bridge"),
        "upbeat": typ not in ("intro", "outro"),
        "hiphop": typ not in ("intro",),
        "passion": typ not in ("intro", "talk"),
        "rock": typ != "intro",
        "rnb": typ not in ("intro", "outro"),
        "latin": typ != "intro",
        "country": typ != "intro",
        "edm": typ in ("chorus", "drop", "pre"),
    }.get(groove, False)
    if not on:
        return
    for bb in range(span):
        tb = ts_of(s0 + bb)
        pos = bb % meter
        if groove == "pop" or groove == "upbeat":
            if groove == "upbeat" or pos in (0, 2):
                add(mix, kick() * loud, tb)
            if pos in (1, 3) and meter == 4:
                add(mix, snare(rng) * loud, tb)
            for h in (0, .5):
                add(mix, hat(rng) * loud, tb + h * B)
        elif groove == "hiphop":
            if pos == 0:
                for h in (0, 1.5, 2.75):
                    add(mix, kick() * loud, tb + h * B)
            if pos in (1, 3):
                add(mix, snare(rng, .4) * loud, tb)
            for h in (0, .25, .5, .75):
                add(mix, hat(rng, .06) * loud, tb + h * B)
        elif groove == "passion":
            if pos == 0:
                for h in (0, 1.5, 2.0):
                    add(mix, kick() * .8 * loud, tb + h * B)
                for h in (.75, 1.5, 2.75, 3.5):              # dancehall rim
                    add(mix, rim(rng) * loud, tb + h * B)
            if pos in (1, 3):
                add(mix, snare(rng, .2) * loud, tb)
            for h in (0, .25, .5, .75):                     # shaker
                add(mix, hat(rng, .04) * loud, tb + h * B)
        elif groove == "rock":
            if pos in (0, 2) or (pos == 2 and typ == "chorus"):
                add(mix, kick() * loud, tb)
            if pos == 2:
                add(mix, kick() * .7 * loud, tb + .5 * B)
            if pos in (1, 3):
                add(mix, snare(rng, .5) * loud, tb)
            for h in (0, .5):
                add(mix, (open_hat(rng) if typ == "chorus" else hat(rng)) * loud, tb + h * B)
        elif groove == "rnb":                                # shuffled: hats on triplets
            if pos in (0, 2):
                add(mix, kick() * .8 * loud, tb)
            if pos in (1, 3):
                add(mix, snare(rng, .3) * loud, tb)
            for h in (0, T3, 2 * T3):
                add(mix, hat(rng, .06 if h == 0 else .045) * loud, tb + h * B)
        elif groove == "latin":                              # dembow
            add(mix, kick() * loud, tb)
            if pos in (0, 2):
                add(mix, snare(rng, .3) * loud, tb + .75 * B)
                add(mix, snare(rng, .3) * loud, tb + 1.5 * B)
            for h in (0, .5):
                add(mix, hat(rng, .05) * loud, tb + h * B)
        elif groove == "country":
            if pos in (0, 2):
                add(mix, kick() * .7 * loud, tb)
            if pos in (1, 3):
                add(mix, snare(rng, .3) * loud, tb)
            for h in (0, .5):
                add(mix, hat(rng, .05) * loud, tb + h * B)
        elif groove == "edm":
            if typ == "pre":                                  # build: snare roll speeds up
                bars = span // meter
                k = bb // meter
                step = 1.0 if k < bars / 2 else 0.5 if k < bars - 1 else 0.25
                for h in np.arange(0, 1, step):
                    add(mix, snare(rng, .15 + .2 * k / max(1, bars)) * loud, tb + h * B)
            else:
                add(mix, kick() * loud, tb)
                add(mix, open_hat(rng) * loud, tb + .5 * B)
                if pos in (1, 3):
                    add(mix, snare(rng, .3) * loud, tb)


def render(spec: dict, out_base: str):
    rng = np.random.default_rng(spec.get("seed", 1))
    bpm, meter, groove = spec["bpm"], spec["meter"], spec["groove"]
    B = 60.0 / bpm
    talk = spec.get("talk_intro", 0.0)          # seconds of unpitched talking before the music
    T0 = 0.5 + talk
    tonic, mode = spec["tonic"], spec["mode"]

    sections, bar = [], 0
    for typ, nb, tr in spec["form"]:
        sections.append(dict(type=typ, start_bar=bar, bars=nb, transpose=tr))
        bar += nb
    n_bars = bar
    total_beats = n_bars * meter
    N = int((T0 + total_beats * B + 2.5) * SR)
    mix = np.zeros(N)
    lead = np.zeros(N)
    vocal_notes, beat_chords, bar_keys = [], [None] * total_beats, [None] * n_bars
    mel_cache = {}

    def ts_of(beat):
        return T0 + beat * B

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
        loud = LOUD[typ]
        accompany(mix, groove, typ, chords, s0, ts_of, B, meter, rng, loud)
        drums(mix, groove, typ, span, s0, ts_of, B, meter, rng, loud)

        reg = spec.get("register", {"verse": (62, 72), "pre": (64, 74), "chorus": (67, 77), "bridge": (64, 74)})
        if typ in SUNG:
            if typ not in mel_cache:
                base_chords = [(c[0], c[1], (c[2] - tr) % 12, c[3]) for c in chords]
                mel_cache[typ] = make_melody(base_chords, meter, groove, reg[typ],
                                             np.random.default_rng(sum(map(ord, typ)) + spec.get("seed", 1)))
            for (st, d, p) in mel_cache[typ]:
                if st < span:
                    vocal_notes.append((s0 + st, min(d, span - st), p + tr))
        if typ == "drop":                                   # instrumental synth hook, nobody sings
            if "drop" not in mel_cache:
                base_chords = [(c[0], c[1], (c[2] - tr) % 12, c[3]) for c in chords]
                mel_cache["drop"] = make_melody(base_chords, meter, "edm", (72, 84), np.random.default_rng(77))
            for (st, d, p) in mel_cache["drop"]:
                add(lead, lead_synth(p + tr, d * B * .9, .12), ts_of(s0 + st))

    gain = 0.11 * 10 ** (spec.get("vocal_db", 14) / 20)
    rap_types = set(spec.get("rap", ()))
    rap_beats = [(s["start_bar"] * meter, (s["start_bar"] + s["bars"]) * meter) for s in sections if s["type"] in rap_types]
    is_rap = lambda st: any(a <= st < b for a, b in rap_beats)
    v = voice([x for x in vocal_notes if not is_rap(x[0])], B, T0, N, rng, spec.get("formant", 1.0))
    if rap_beats:
        v += rap_voice([x for x in vocal_notes if is_rap(x[0])], B, T0, N, rng, spec.get("formant", 1.0))
    if spec.get("vocal_reverb"):
        v = reverb(v, 1.8, spec["vocal_reverb"], rng)
    mix += gain * v + lead
    if talk:
        add(mix, speech(talk + 0.3, rng), 0.2)
    if spec.get("fade_bars"):
        nf = int(spec["fade_bars"] * meter * B * SR)
        end = int(ts_of(total_beats) * SR)
        mix[end - nf:end] *= np.linspace(1, 0.05, nf)
        mix[end:] *= 0.05
    mix /= np.max(np.abs(mix)) * 1.05
    sf.write(out_base + ".wav", mix.astype(np.float32), SR)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out_base + ".wav", "-b:a", "192k",
                    out_base + ".mp3"], check=True)
    gt = dict(name=spec["name"], tempo=bpm, beats_per_bar=meter, first_downbeat_time=T0, groove=groove,
              genre=spec.get("genre", groove),
              key=NAMES[tonic] + (" major" if mode == "major" else " minor"),
              sections=[dict(type=s["type"], start_bar=s["start_bar"] + 1, bars=s["bars"], transpose=s["transpose"])
                        for s in sections],
              beat_chords=beat_chords, bar_keys=bar_keys,
              voice_notes=[list(v) for v in vocal_notes],
              rap_notes=[list(v) for v in vocal_notes if is_rap(v[0])])
    json.dump(gt, open(out_base + ".json", "w"), indent=1)
    return gt


# ---------------------------------------------------------------------------
# The test songs
# ---------------------------------------------------------------------------
I, IV, V, vi, ii, iii = (0, ""), (5, ""), (7, ""), (9, "m"), (2, "m"), (4, "m")


def P(*items):
    return [(d, q, beats) for (d, q), beats in items]


SPECS = [
    dict(name="pop_keychange", genre="pop", seed=4, tonic=7, mode="major", bpm=100, meter=4, groove="pop",
         form=[("intro", 4, 0), ("verse", 8, 0), ("pre", 4, 0), ("chorus", 8, 0), ("verse", 8, 0), ("pre", 4, 0),
               ("chorus", 8, 0), ("bridge", 4, 0), ("chorus", 8, 2), ("outro", 4, 2)],
         progressions={"intro": P((I, 4), (IV, 4)), "verse": P((I, 3), (V, 1), (vi, 4), (IV, 2), (I, 2), (V, 4)),
                       "pre": P((ii, 4), (IV, 2), (V, 2)), "chorus": P((I, 4), (V, 4), (vi, 4), (IV, 4)),
                       "bridge": P((vi, 4), (IV, 4), (I, 4), (V, 4)), "outro": P((IV, 4), (I, 4))}),
    dict(name="ballad", genre="pop", seed=7, tonic=3, mode="major", bpm=68, meter=4, groove="ballad",
         form=[("intro", 2, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0), ("outro", 2, 0)],
         progressions={"intro": P((I, 4), (IV, 4)), "verse": P((I, 2), (iii, 2), (IV, 2), (V, 2), (vi, 2), (IV, 2), (ii, 2), (V, 2)),
                       "chorus": P((IV, 4), (V, 4), (iii, 2), (vi, 2), (ii, 2), (V, 2)), "outro": P((IV, 4), (I, 4))}),
    dict(name="upbeat_minor", genre="pop", seed=9, tonic=4, mode="minor", bpm=124, meter=4, groove="upbeat",
         form=[("intro", 4, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={"intro": P(((0, "m"), 4), ((8, ""), 4)), "verse": P(((0, "m"), 4), ((8, ""), 4), ((3, ""), 4), ((10, ""), 4)),
                       "chorus": P(((8, ""), 4), ((3, ""), 4), ((10, ""), 4), ((0, "m"), 4)), "outro": P(((0, "m"), 8))}),
    dict(name="waltz", genre="country", seed=2, tonic=2, mode="minor", bpm=84, meter=3, groove="waltz",
         form=[("intro", 4, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={"intro": P(((0, "m"), 3), ((5, "m"), 3), ((7, ""), 3), ((0, "m"), 3)),
                       "verse": P(((0, "m"), 3), ((5, "m"), 3), ((10, ""), 3), ((7, ""), 3)),
                       "chorus": P(((3, ""), 3), ((10, ""), 3), ((5, "m"), 3), ((7, "7"), 3)),
                       "outro": P(((5, "m"), 3), ((7, ""), 3), ((0, "m"), 6))}),
    dict(name="acoustic", genre="country", seed=5, tonic=0, mode="major", bpm=104, meter=4, groove="acoustic",
         form=[("intro", 4, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={"intro": P((I, 4), (V, 4)), "verse": P((I, 4), (vi, 4), (IV, 4), (V, 4)),
                       "chorus": P((IV, 4), (I, 4), (V, 4), (vi, 2), (V, 2)), "outro": P((IV, 4), (I, 4))}),

    # ---- the seven genres ----
    dict(name="hiphop", genre="hiphop", seed=11, tonic=9, mode="minor", bpm=88, meter=4, groove="hiphop",
         register={"verse": (50, 60), "pre": (52, 62), "chorus": (55, 64), "bridge": (52, 62)}, formant=0.85,
         form=[("intro", 4, 0), ("verse", 16, 0), ("chorus", 8, 0), ("verse", 16, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={k: P(((0, "m7"), 4), ((8, "maj7"), 4), ((5, "m7"), 4), ((7, "m7"), 4))
                       for k in ("intro", "verse", "chorus", "outro")}),
    # rapped verses (speech-like gliding syllables on a 16th-note flow), sung hook
    dict(name="hiphop_rap", genre="hiphop", seed=37, tonic=1, mode="minor", bpm=92, meter=4, groove="hiphop",
         rap=("verse",), formant=0.85,
         register={"verse": (48, 56), "pre": (52, 62), "chorus": (56, 65), "bridge": (52, 62)},
         form=[("intro", 4, 0), ("verse", 16, 0), ("chorus", 8, 0), ("verse", 16, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={k: P(((0, "m"), 4), ((8, ""), 4), ((3, ""), 4), ((10, ""), 4))
                       for k in ("intro", "verse", "chorus", "outro")}),
    # Passionfruit-like: talking intro with no beat, one maj7/m7 loop the whole song (no chord change
    # between verse and chorus), a low, quiet, reverb-soaked male voice with 16th-note flow, a
    # tropical-house / dancehall groove, a long form and a fade-out
    dict(name="passion_like", genre="hiphop", seed=13, tonic=8, mode="major", bpm=112, meter=4, groove="passion",
         talk_intro=9.0, vocal_db=10, vocal_reverb=0.4, formant=0.85, fade_bars=8,
         register={"verse": (49, 59), "pre": (51, 61), "chorus": (53, 63), "bridge": (51, 61)},
         form=[("intro", 8, 0), ("verse", 16, 0), ("chorus", 8, 0), ("verse", 16, 0), ("chorus", 8, 0),
               ("bridge", 8, 0), ("chorus", 8, 0), ("outro", 8, 0)],
         progressions={k: P(((0, "maj7"), 8), ((9, "m7"), 8), ((2, "m7"), 8), ((5, "maj7"), 8))
                       for k in ("intro", "verse", "chorus", "bridge", "outro")}),
    dict(name="rock", genre="rock", seed=17, tonic=4, mode="major", bpm=140, meter=4, groove="rock",
         form=[("intro", 4, 0), ("verse", 8, 0), ("pre", 4, 0), ("chorus", 8, 0), ("verse", 8, 0), ("pre", 4, 0),
               ("chorus", 8, 0), ("bridge", 8, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={"intro": P((I, 4), ((10, ""), 4)), "verse": P((I, 4), ((10, ""), 4), (IV, 4), (I, 4)),
                       "pre": P((vi, 4), (IV, 4)), "chorus": P((I, 4), (V, 4), (vi, 4), (IV, 4)),
                       "bridge": P((vi, 4), (V, 4), (IV, 4), (V, 4)), "outro": P((IV, 4), (I, 4))}),
    dict(name="rnb", genre="rnb", seed=19, tonic=10, mode="major", bpm=72, meter=4, groove="rnb",
         form=[("intro", 2, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0), ("outro", 2, 0)],
         progressions={"intro": P(((0, "maj7"), 4), ((5, "maj7"), 4)),
                       "verse": P(((0, "maj7"), 4), ((4, "m7"), 4), ((9, "m7"), 4), ((5, "maj7"), 4)),
                       "chorus": P(((2, "m7"), 4), ((7, "7"), 4), ((4, "m7"), 2), ((9, "m7"), 2), ((5, "maj7"), 4)),
                       "outro": P(((5, "maj7"), 4), ((0, "maj7"), 4))}),
    dict(name="latin", genre="latin", seed=23, tonic=2, mode="minor", bpm=94, meter=4, groove="latin",
         form=[("intro", 4, 0), ("verse", 8, 0), ("pre", 4, 0), ("chorus", 8, 0), ("verse", 8, 0), ("pre", 4, 0),
               ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={"intro": P(((0, "m"), 4), ((10, ""), 4)), "verse": P(((0, "m"), 4), ((10, ""), 4), ((5, ""), 4), ((0, "m"), 4)),
                       "pre": P(((5, ""), 4), ((7, ""), 4)), "chorus": P(((0, "m"), 4), ((8, ""), 4), ((3, ""), 4), ((10, ""), 4)),
                       "outro": P(((0, "m"), 8))}),
    dict(name="country", genre="country", seed=29, tonic=2, mode="major", bpm=116, meter=4, groove="country",
         form=[("intro", 4, 0), ("verse", 8, 0), ("chorus", 8, 0), ("verse", 8, 0), ("chorus", 8, 0),
               ("bridge", 4, 0), ("chorus", 8, 0), ("outro", 4, 0)],
         progressions={"intro": P((I, 4), (V, 4)), "verse": P((I, 4), (IV, 4), (I, 4), (V, 4)),
                       "chorus": P((IV, 4), (I, 4), (V, 4), (I, 4)), "bridge": P((vi, 4), (IV, 4), (ii, 4), (V, 4)),
                       "outro": P((IV, 4), (I, 4))}),
    dict(name="edm", genre="edm", seed=31, tonic=5, mode="minor", bpm=126, meter=4, groove="edm",
         form=[("intro", 8, 0), ("verse", 8, 0), ("pre", 4, 0), ("chorus", 8, 0), ("drop", 8, 0), ("verse", 8, 0),
               ("pre", 4, 0), ("chorus", 8, 0), ("drop", 8, 0), ("outro", 8, 0)],
         progressions={k: P(((0, "m"), 4), ((8, ""), 4), ((3, ""), 4), ((10, ""), 4))
                       for k in ("intro", "verse", "chorus", "drop", "outro")} | {"pre": P(((8, ""), 4), ((10, ""), 4))}),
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
