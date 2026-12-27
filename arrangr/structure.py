"""
Song structure and style.

  segment_bars()  - where sections start/end (novelty in harmony, timbre, loudness, voice)
  label_parts()   - which sections repeat, and their roles: intro / verse / pre-chorus /
                    chorus / bridge / interlude / outro (transposition-aware, so a chorus
                    moved up a step still counts as the chorus)
  detect_style()  - ballad / pop / upbeat / waltz / acoustic, from tempo, meter, drums, groove
  groove_hits()   - the band's comping rhythm inside one bar, for the choir to copy
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analysis import Analysis
from .transcribe import Grid, Note

STYLES = ("ballad", "pop", "upbeat", "waltz", "acoustic")
DEBUG: dict = {}          # last segmentation's internals (for tests / debugging)


@dataclass
class Part:
    start_bar: int
    end_bar: int              # exclusive
    letter: str = "A"
    role: str = "verse"
    number: int = 1
    sung: bool = False
    energy: float = 0.0
    final: bool = False

    def beats(self, m: int) -> tuple[float, float]:
        return float(self.start_bar * m), float(self.end_bar * m)

    @property
    def bars(self) -> int:
        return self.end_bar - self.start_bar

    def title(self) -> str:
        name = {"intro": "Intro", "verse": "Verse", "prechorus": "Pre-Chorus", "chorus": "Chorus",
                "bridge": "Bridge", "interlude": "Interlude", "outro": "Outro"}[self.role]
        if self.role == "chorus" and self.final and self.number > 1:
            return "Final Chorus"
        if self.role in ("verse", "chorus") and self.number:
            return f"{name} {self.number}"
        return name


# --------------------------------------------------------------------------
def _bar_matrix(an: Analysis, grid: Grid, feat: np.ndarray, n_bars: int) -> np.ndarray:
    """Average a (d, n_beats) analysis feature over each score bar -> (n_bars, d)."""
    m = grid.beats_per_bar
    d = feat.shape[0]
    out = np.zeros((n_bars, d))
    for b in range(n_bars):
        idx = [grid.an_index(b * m + j) for j in range(m)]
        idx = [i for i in idx if 0 <= i < feat.shape[1]]
        if idx:
            out[b] = feat[:, idx].mean(axis=1)
    return out


def bar_pitch(notes: list[Note], m: int, n_bars: int) -> np.ndarray:
    tot = np.zeros(n_bars)
    w = np.zeros(n_bars)
    for n in notes:
        b = int(n.start // m)
        if 0 <= b < n_bars:
            tot[b] += n.midi * n.dur
            w[b] += n.dur
    return np.where(w > 0, tot / np.maximum(w, 1e-9), 0.0)


def bar_features(an: Analysis, grid: Grid, notes: list[Note], n_bars: int):
    m = grid.beats_per_bar
    chroma = _bar_matrix(an, grid, an.chroma_b, n_bars)
    chroma = chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9)
    mf = _bar_matrix(an, grid, an.mfcc_b, n_bars)
    mf = (mf - mf.mean(0)) / (mf.std(0) + 1e-9)
    energy = _bar_matrix(an, grid, an.beat_rms_db[None, :], n_bars)[:, 0]
    perc = _bar_matrix(an, grid, an.beat_perc[None, :], n_bars)[:, 0]
    vocal = np.zeros(n_bars)
    for n in notes:
        b = int(n.start // m)
        if 0 <= b < n_bars:
            vocal[b] += n.dur * (n.vocal > 0.35) / m
    vocal = np.clip(vocal, 0, 1)
    # a one-bar dip between sung bars is the singer breathing at a phrase end, not a section change
    # (the loudness dips with it when the voice dominates the mix, so smooth that too)
    filled = vocal.copy()
    energy = energy.copy()
    for b in range(1, n_bars - 1):
        if vocal[b - 1] > 0.6 and vocal[b + 1] > 0.6 and vocal[b] < 0.9:
            filled[b] = 0.9
            energy[b] = max(energy[b], 0.5 * (energy[b - 1] + energy[b + 1]))
    return chroma, mf, energy, perc, filled


# --------------------------------------------------------------------------
def segment_bars(chroma, mf, energy, perc, vocal, min_len: int = 4, max_len: int = 16) -> list[tuple[int, int]]:
    n = len(chroma)
    if n <= min_len + 1:
        return [(0, n)]
    ez = (energy - energy.mean()) / (energy.std() + 1e-9)
    pz = (perc - perc.mean()) / (perc.std() + 1e-9)
    F = np.hstack([chroma, 0.35 * mf / np.sqrt(mf.shape[1]), 0.6 * ez[:, None], 0.4 * pz[:, None],
                   1.0 * vocal[:, None]])
    F2 = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)   # (no lag embedding: it shifts boundaries a bar early)
    S = F2 @ F2.T
    # 1. novelty (Foote checkerboard kernel); boundary b = start of bar b
    L = 4
    g = np.exp(-0.5 * ((np.arange(-L, L) + 0.5) / (L / 2)) ** 2)
    sgn = np.sign(np.arange(-L, L) + 0.5)
    G = np.outer(g, g) * np.outer(sgn, sgn)
    Sp = np.pad(S, L, mode="edge")
    nov = np.array([np.sum(G * Sp[b:b + 2 * L, b:b + 2 * L]) for b in range(n)])
    nov[0] = 0
    vocal_cue = np.zeros(n)
    for b in range(2, n - 1):
        before, after = vocal[max(0, b - 2):b].mean(), vocal[b:b + 2].mean()
        # a real entrance / exit (near-silence <-> sustained singing), not a breath at a phrase end
        if (before < 0.15 and after > 0.55) or (after < 0.15 and before > 0.55):
            vocal_cue[b] = 1.0
        if abs(energy[b:b + 2].mean() - energy[max(0, b - 2):b].mean()) > 4.0:
            vocal_cue[b] = max(vocal_cue[b], 0.5)
    nov = np.maximum(nov, 0)
    nov = nov / (nov[1:].max() + 1e-9)
    # 2. repetition: ends of passages that come back later
    extra = np.hstack([0.35 * mf / np.sqrt(mf.shape[1]), 0.6 * ez[:, None], 0.4 * pz[:, None], vocal[:, None]])
    votes, runs = _repetition_votes(chroma, extra)
    score = nov + 0.5 * vocal_cue + 0.3 * np.minimum(votes, 3)
    # 3. phrase grid: count 4- and 8-bar phrases from the end of the intro
    early = [b for b in range(1, min(n - 1, 9))]
    a0 = max(early, key=lambda b: score[b]) if early and max(score[b] for b in early) > 0.6 else 0
    off = (np.arange(n) - a0) % 8
    score = score + 0.25 * (off % 4 == 0) + 0.1 * (off == 0) - 0.35 * (off % 2 == 1)
    score[0] = 0
    thr = max(0.55, float(np.mean(score[1:]) + 0.3 * np.std(score[1:])))
    cands = [b for b in range(1, n) if score[b] >= thr and score[b] >= score[b - 1]
             and (b + 1 >= n or score[b] >= score[b + 1])]
    if a0:
        cands.append(a0)
    chosen: list[int] = []
    for b in sorted(set(cands), key=lambda x: -score[x]):
        if b < 2 or n - b < 2:
            continue
        gap = min_len if (b >= min_len and n - b >= min_len) else 2      # short intros/outros allowed
        if all(abs(b - c) >= gap for c in chosen):
            chosen.append(b)
    # 4. a boundary inside a repeated passage also exists inside its repeat
    original = list(chosen)
    DEBUG.update(nov=nov.copy(), score=score.copy(), thr=thr, a0=a0, chosen=sorted(chosen), runs=list(runs))
    for i, j, lag in runs:
        if j - i < 8:
            continue
        for b in original:
            for nb in ((b + lag) if i < b < j else None, (b - lag) if i + lag < b < j + lag else None):
                if (nb is not None and 2 <= nb <= n - 2 and all(abs(nb - c) >= min_len for c in chosen)
                        and ((nb - a0) % 4 == 0 or score[nb] >= 0.6 * thr)):
                    chosen.append(nb)
    bounds = [0] + sorted(chosen) + [n]
    # 5. long sections whose halves sound unlike each other are really two sections;
    #    anything longer than max_len is split on its strongest inner change (else every 8 bars)
    def halves_differ(x, y) -> bool:
        h = (y - x) // 2
        A, B = F2[x:x + h], F2[x + h:x + 2 * h]
        return float(np.mean(np.sum(A * B, axis=1))) < 0.8

    out: list[tuple[int, int]] = []
    for a, e in zip(bounds[:-1], bounds[1:]):
        stack = [(a, e)]
        while stack:
            x, y = stack.pop(0)
            if y - x <= max_len:
                if y - x >= 12 and (y - x) % 4 == 0 and halves_differ(x, y):
                    mid = x + (y - x) // 2
                    stack = [(x, mid), (mid, y)] + stack
                    continue
                out.append((x, y))
                continue
            inner = list(range(x + min_len, y - min_len + 1))
            cut = max(inner, key=lambda b: score[b]) if inner else x + 8
            if score[cut] < 0.5 * thr:
                cut = x + 8
            stack = [(x, cut), (cut, y)] + stack
    return sorted(out)


def _repetition_votes(chroma: np.ndarray, extra: np.ndarray | None = None, min_run: int = 4):
    """Where do repeated passages start and end?  A passage that comes back later (verse 2,
    chorus 2, a chorus lifted up a step) draws a diagonal stripe in the bar self-similarity
    matrix; its two ends are likely section boundaries."""
    n = len(chroma)
    votes = np.zeros(n + 1)
    runs: list[tuple[int, int, int]] = []
    if extra is None:
        extra = np.zeros((n, 1))
    norm = np.sqrt(1.0 + np.sum(extra ** 2, axis=1))       # chroma rows are unit length
    xs = extra @ extra.T
    for t, tau in ((0, 0.8), (1, 0.86), (-1, 0.86), (2, 0.86), (-2, 0.86)):
        # sim[i, j]: bar i vs bar j with j's harmony moved by t semitones (timbre/loudness/voice unshifted)
        sim = (chroma @ np.roll(chroma, t, axis=1).T + xs) / np.outer(norm, norm)
        for lag in range(8, n - min_run + 1):        # shorter lags = a progression repeating inside one section
            d = np.array([sim[i + lag, i] for i in range(n - lag)]) > tau
            i = 0
            while i < len(d):
                if not d[i]:
                    i += 1
                    continue
                j = i
                while j < len(d) and (d[j] or (j + 1 < len(d) and d[j + 1])):   # bridge 1-bar gaps
                    j += 1
                if j - i >= min_run:
                    runs.append((i, j, lag))
                    for b in (i, j, i + lag, j + lag):
                        if b <= n:
                            votes[b] += 1
                i = j + 1
    return votes[:n], runs


# --------------------------------------------------------------------------
def _similarity(chroma: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> float:
    la, lb = a[1] - a[0], b[1] - b[0]
    L = min(la, lb)
    if L == 0:
        return 0.0
    A, B = chroma[a[0]:a[0] + L], chroma[b[0]:b[0] + L]
    best = 0.0
    for t in (-2, -1, 0, 1, 2):                       # allow a key change between the two
        sim = float(np.mean(np.sum(A * np.roll(B, -t, axis=1), axis=1)))
        best = max(best, sim)
    return best * (0.85 + 0.15 * min(la, lb) / max(la, lb))


def label_parts(spans: list[tuple[int, int]], chroma: np.ndarray, energy: np.ndarray,
                sung: np.ndarray, pitch: np.ndarray | None = None) -> list[Part]:
    parts = [Part(a, e, sung=bool(s), energy=float(np.mean(energy[a:e])))
             for (a, e), s in zip(spans, sung)]
    if pitch is None:
        pitch = np.zeros(len(energy))
    for p in parts:
        pv = pitch[p.start_bar:p.end_bar]
        pv = pv[pv > 0]
        p._pitch = float(np.mean(pv)) if len(pv) else 0.0
    # repetition clusters (letters)
    reps: list[int] = []
    letters = []
    for i, p in enumerate(parts):
        for ci, r in enumerate(reps):
            q = parts[r]
            if q.sung == p.sung and _similarity(chroma, (q.start_bar, q.end_bar), (p.start_bar, p.end_bar)) > 0.86:
                letters.append(ci)
                break
        else:
            reps.append(i)
            letters.append(len(reps) - 1)
    for p, ci in zip(parts, letters):
        p.letter = chr(ord("A") + ci)
    # neighbouring pieces with the same letter are one section (e.g. a chorus whose two
    # halves both matched); only merge while the result stays a sensible length
    merged: list[Part] = []
    for p in parts:
        q = merged[-1] if merged else None
        if q is not None and q.letter == p.letter and q.sung == p.sung and q.bars + p.bars <= 16:
            q.energy = (q.energy * q.bars + p.energy * p.bars) / (q.bars + p.bars)
            q._pitch = (q._pitch * q.bars + p._pitch * p.bars) / (q.bars + p.bars)
            q.end_bar = p.end_bar
        else:
            merged.append(p)
    parts = merged

    sung_idx = [i for i, p in enumerate(parts) if p.sung]
    if not sung_idx:
        for p in parts:
            p.role = "interlude"
        if parts:
            parts[0].role = "intro"
            parts[-1].role = "outro" if len(parts) > 1 else "intro"
        return parts
    first, last = sung_idx[0], sung_idx[-1]
    for i, p in enumerate(parts):
        if not p.sung:
            p.role = "intro" if i < first else "outro" if i > last else "interlude"

    # chorus = the loudest cluster that repeats (else: clearly louder single sections)
    clusters: dict[str, list[int]] = {}
    for i in sung_idx:
        clusters.setdefault(parts[i].letter, []).append(i)
    rep = {k: v for k, v in clusters.items() if len(v) >= 2}
    sung_e = np.array([parts[i].energy for i in sung_idx])
    chorus_letters: set[str] = set()
    if rep:
        # chorus: loud, high-lying, and usually not the group the singer starts with
        e_all = np.array([parts[i].energy for i in sung_idx])
        p_all = np.array([parts[i]._pitch for i in sung_idx])

        def chorus_score(k):
            e = np.mean([parts[i].energy for i in rep[k]])
            pz = np.mean([parts[i]._pitch for i in rep[k]])
            sc = (e - e_all.mean()) / (e_all.std() + 1.0) + 0.6 * (pz - p_all.mean()) / (p_all.std() + 1.0)
            if parts[first].letter == k:
                sc -= 0.5
            return sc + 0.05 * len(rep[k])
        best = max(rep, key=chorus_score)
        others = [parts[i].energy for i in sung_idx if parts[i].letter != best]
        if not others or chorus_score(best) > -0.3:
            chorus_letters.add(best)
    if not chorus_letters:
        thr = np.median(sung_e) + 1.5
        for i in sung_idx:
            if parts[i].energy >= thr:
                chorus_letters.add(parts[i].letter)
    for i in sung_idx:
        p = parts[i]
        if p.letter in chorus_letters:
            p.role = "chorus"
    chorus_idx = [i for i in sung_idx if parts[i].role == "chorus"]
    first_chorus = chorus_idx[0] if chorus_idx else None

    for i in sung_idx:
        p = parts[i]
        if p.role == "chorus":
            continue
        nxt = parts[i + 1] if i + 1 < len(parts) else None
        prv = parts[i - 1] if i > 0 else None
        same = clusters[p.letter]
        leads_in = all(j + 1 < len(parts) and parts[j + 1].role == "chorus" for j in same)
        after_verse = prv is not None and prv.sung and prv.role != "chorus" and prv.letter != p.letter
        if leads_in and after_verse and p.bars <= 8 and nxt is not None:
            p.role = "prechorus"
        elif len(same) == 1 and first_chorus is not None and i > first_chorus and \
                (nxt is None or nxt.role == "chorus" or not nxt.sung):
            p.role = "bridge"
        else:
            p.role = "verse"

    # consecutive verse spans of the same letter are one verse; number verses and choruses
    counts = {"verse": 0, "chorus": 0}
    prev = None
    for p in parts:
        if p.role in counts:
            if not (prev is not None and prev.role == p.role and (p.role == "chorus" or prev.letter == p.letter)):
                counts[p.role] += 1
            p.number = counts[p.role]
        prev = p
    if chorus_idx:
        last_n = parts[chorus_idx[-1]].number
        for i in chorus_idx:
            parts[i].final = parts[i].number == last_n and last_n > 1
    return parts


# --------------------------------------------------------------------------
def detect_style(an: Analysis, grid: Grid, n_bars: int) -> tuple[str, dict]:
    m = grid.beats_per_bar
    idx = [grid.an_index(b) for b in range(n_bars * m)]
    idx = [i for i in idx if 0 <= i < len(an.beat_rms_db) and an.beat_rms_db[i] > -30]
    perc = float(np.percentile(an.beat_perc[idx], 75)) if idx else 0.0   # drums may only play in some sections
    sub = an.beat_sub_onsets[idx] if idx else np.zeros((1, 4))
    off = float(np.mean(sub[:, 2]) / (np.mean(sub[:, 0]) + 1e-9))
    busy = float(np.mean(sub[:, [0, 2]] > 0.35))
    tempo = an.tempo
    feats = dict(tempo=round(tempo, 1), meter=m, drums=round(perc, 3), offbeat=round(off, 2), busy=round(busy, 2))
    if m == 3:
        style = "waltz"
    elif perc < 0.09 and tempo < 92:              # no drums, slow
        style = "ballad"
    elif perc < 0.09:                             # no drums, moving
        style = "acoustic"
    elif tempo >= 115:
        style = "upbeat"
    elif tempo < 80:
        style = "ballad"
    else:
        style = "pop"
    return style, feats


# --------------------------------------------------------------------------
def groove_feel(an: Analysis, grid: Grid, start_bar: int, end_bar: int) -> str:
    """'triplet' when the band's comping sits on 1/3 and 2/3 of the beat (12/8 or shuffle feel)."""
    prof = _bar_profile(an.beat_comp12, an, grid, start_bar, end_bar)
    if prof is None:
        return "straight"
    m = grid.beats_per_bar

    def at(k):            # strength at position k of every beat (k or k+1: detection latency)
        return np.mean([max(prof[j * 12 + k], prof[j * 12 + k + 1]) for j in range(m)])
    trip = 0.5 * (at(4) + at(8))
    eighth = at(6)
    return "triplet" if trip > 1.15 * eighth and trip > 0.25 else "straight"


def _bar_profile(feat12, an: Analysis, grid: Grid, start_bar: int, end_bar: int):
    """Average a (n_beats, 12) onset feature over the bars -> one bar's profile (12*m,) +1 pad."""
    m = grid.beats_per_bar
    acc = np.zeros(12 * m + 1)
    cnt = 0
    for b in range(start_bar, end_bar):
        for j in range(m):
            i = grid.an_index(b * m + j)
            if 0 <= i < len(feat12):
                acc[j * 12:(j + 1) * 12] += feat12[i]
        cnt += 1
    if cnt == 0 or acc.max() <= 0:
        return None
    acc[-1] = acc[0]
    return acc / acc.max()


def groove_hits(an: Analysis, grid: Grid, start_bar: int, end_bar: int, source: str = "comp",
                feel: str | None = None, max_hits: int | None = None) -> list[float]:
    """Where the band strikes inside a bar, in beats.
    source 'comp' = piano/guitar comping (for the upper voices), 'low' = kick + bass (for the bass).
    Straight feel -> eighth-note grid; triplet feel -> triplet-eighth grid."""
    m = grid.beats_per_bar
    feat = an.beat_comp12 if source == "comp" else an.beat_low12
    prof = _bar_profile(feat, an, grid, start_bar, end_bar)
    feel = feel or groove_feel(an, grid, start_bar, end_bar)
    step = 4 if feel == "triplet" else 6
    if max_hits is None:
        max_hits = (2 * m if feel == "triplet" else 4) if source == "comp" else 3
    if prof is None:
        return [0.0, m / 2] if m == 4 else [0.0]
    pos = list(range(0, 12 * m, step))
    val = {k: max(prof[k], prof[k + 1]) for k in pos}        # one position of detection latency
    top = max(val.values())
    keep = sorted(k for k in sorted(pos, key=lambda k: -val[k])[:max_hits] if val[k] >= 0.55 * top)
    if 0 not in keep:
        keep = [0] + keep[:max_hits - 1]
    if len(keep) == 1 and m == 4:
        keep = [0, 24]                                       # at least a half-bar pulse
    return [k / 12 for k in keep]
