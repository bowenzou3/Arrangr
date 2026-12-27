"""
Song structure and style.

  segment_bars()  - where sections start/end (novelty in harmony, timbre, loudness, voice)
  label_parts()   - which sections repeat, and their roles: intro / verse / pre-chorus /
                    chorus / bridge / interlude / outro (transposition-aware, so a chorus
                    moved up a step still counts as the chorus)
  detect_genre()  - hip-hop / pop / rock / R&B / Latin / country / EDM (+ band / ballad / unplugged / waltz feel)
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
    rap: bool = False         # the voice raps here (no real pitch)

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


def bar_melody(notes: list[Note], m: int, n_bars: int) -> np.ndarray:
    """Per bar: which pitch classes the tune uses (duration-weighted, unit length; zeros where
    nobody sings).  Songs built on one chord loop (most hip-hop, a lot of R&B and EDM) only
    tell verse from hook by what is sung over the loop."""
    mel = np.zeros((n_bars, 12))
    for n in notes:
        b = int(n.start // m)
        if 0 <= b < n_bars:
            mel[b, n.midi % 12] += n.dur
    nrm = np.linalg.norm(mel, axis=1, keepdims=True)
    return np.where(nrm > 0, mel / np.maximum(nrm, 1e-9), 0.0)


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
    energy = _bar_matrix(an, grid, an.beat_rms_db[None, :], n_bars)[:, 0]
    # standardize the timbre over the bars that actually sound (silence before / after the song
    # would otherwise shift the scale, and with it every section boundary)
    live = energy > energy.max() - 30
    ref = mf[live] if live.sum() >= 4 else mf
    mf = (mf - ref.mean(0)) / (ref.std(0) + 1e-9)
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
def segment_bars(chroma, mf, energy, perc, vocal, min_len: int = 4, max_len: int = 16,
                 mel=None, mel_pitch=None) -> list[tuple[int, int]]:
    n = len(chroma)
    if n <= min_len + 1:
        return [(0, n)]
    ez = (energy - energy.mean()) / (energy.std() + 1e-9)
    pz = (perc - perc.mean()) / (perc.std() + 1e-9)
    if mel is None:
        mel = np.zeros((n, 12))
    if mel_pitch is None:
        mel_pitch = np.zeros(n)
    F = np.hstack([chroma, 0.35 * mf / np.sqrt(mf.shape[1]), 0.6 * ez[:, None], 0.4 * pz[:, None],
                   1.0 * vocal[:, None]])          # (the tune's register picks the chorus, not the boundaries)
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
    extra = np.hstack([0.35 * mf / np.sqrt(mf.shape[1]), 0.6 * ez[:, None], 0.4 * pz[:, None], vocal[:, None],
                       0.3 * mel])                               # repeats repeat the tune too
    votes, runs = _repetition_votes(chroma, extra)
    score = nov + 0.5 * vocal_cue + 0.3 * np.minimum(votes, 3)
    # 3. phrase grid: count 4- and 8-bar phrases from the end of the intro
    # the phrases are counted from the strongest early boundary (the end of the intro, which can
    # run up to 16 bars: a spoken intro, a long build)
    early = [b for b in range(1, min(n - 1, 17))]
    a0 = 0
    if early and max(score[b] for b in early) > 0.6:
        top = max(score[b] for b in early)
        # among the strong early boundaries, the one whose 8-bar grid collects the most evidence
        # over the whole song (a vocal entry a bar late shouldn't shift every phrase)
        pos = np.maximum(score, 0)
        cand0 = [b for b in early if score[b] >= 0.5 * top]
        a0 = max(cand0, key=lambda b: pos[b::8].sum() + 0.5 * pos[b::4].sum() + score[b] - 0.02 * b)
    off = (np.arange(n) - a0) % 8
    raw = score.copy()
    score = score + 0.25 * (off % 4 == 0) + 0.1 * (off == 0) - 0.35 * (off % 2 == 1)
    score[0] = 0
    thr = max(0.55, float(np.mean(score[1:]) + 0.3 * np.std(score[1:])))
    # off the 4-bar phrase grid, only a genuinely strong change counts as a boundary
    cands = [b for b in range(1, n) if score[b] >= thr and score[b] >= score[b - 1]
             and (b + 1 >= n or score[b] >= score[b + 1])
             and (off[b] % 4 == 0 or b < a0 or nov[b] >= 0.45 or raw[b] >= 1.6)]
    if a0:
        cands.append(a0)
    chosen: list[int] = []
    for b in sorted(set(cands), key=lambda x: -score[x]):
        if b < 2 or n - b < 2:
            continue
        gap = min_len if (b >= min_len and n - b >= min_len) else 2      # short intros/outros allowed
        if all(abs(b - c) >= gap for c in chosen):
            chosen.append(b)
    # every 4-bar phrase of the song is a piece; the labeller merges pieces that repeat together
    # (so a section boundary that sits on the phrase grid can't be missed)
    if a0:
        for b in range(a0 + 4, n - 2, 4):
            if all(abs(b - c) >= 2 for c in chosen):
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
def _similarity(chroma: np.ndarray, a: tuple[int, int], b: tuple[int, int], mel=None) -> float:
    """Harmony similarity of two passages (and, where both are sung, tune similarity too)."""
    la, lb = a[1] - a[0], b[1] - b[0]
    L = min(la, lb)
    if L == 0:
        return 0.0
    A, B = chroma[a[0]:a[0] + L], chroma[b[0]:b[0] + L]
    MA = MB = None
    if mel is not None:
        MA, MB = mel[a[0]:a[0] + L], mel[b[0]:b[0] + L]
        both = (MA.sum(axis=1) > 0) & (MB.sum(axis=1) > 0)
        if both.mean() < 0.5:
            MA = None
    best = 0.0
    for t in (-2, -1, 0, 1, 2):                       # allow a key change between the two
        sim = float(np.mean(np.sum(A * np.roll(B, -t, axis=1), axis=1)))
        if MA is not None:
            ms = float(np.mean(np.sum(MA[both] * np.roll(MB[both], -t, axis=1), axis=1)))
            sim = 0.6 * sim + 0.4 * ms
        best = max(best, sim)
    return best * (0.85 + 0.15 * min(la, lb) / max(la, lb))


def band_chroma(an: Analysis, grid: Grid, n_bars: int) -> np.ndarray | None:
    """Per bar: the band's harmony without the tune (sections repeat their chords; the tune
    over them varies from verse to verse and from one half of a section to the other)."""
    if an.band_b is None:
        return None
    c = _bar_matrix(an, grid, an.band_b, n_bars)
    return c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)


def label_parts(spans: list[tuple[int, int]], chroma: np.ndarray, energy: np.ndarray,
                sung: np.ndarray, pitch: np.ndarray | None = None, mel=None) -> list[Part]:
    parts = [Part(a, e, sung=bool(s), energy=float(np.mean(energy[a:e])))
             for (a, e), s in zip(spans, sung)]
    if pitch is None:
        pitch = np.zeros(len(energy))
    for p in parts:
        pv = pitch[p.start_bar:p.end_bar]
        pv = pv[pv > 0]
        p._pitch = float(np.mean(pv)) if len(pv) else 0.0
    # repetition clusters (letters): by harmony; a song built on ONE chord loop throughout
    # (harmony can't tell its sung sections apart) is clustered by what is sung over the loop
    # what "the same section" means depends on the song: power chords (root + 5th) make every
    # passage look alike, so a match must stand out from the song's typical similarity
    sims = [_similarity(chroma, (a.start_bar, a.end_bar), (b.start_bar, b.end_bar))
            for i, a in enumerate(parts) for b in parts[i + 1:]]
    base_thr = 0.86

    def cluster(mel_):
        groups: list[list[int]] = []
        out = []
        for i, p in enumerate(parts):
            best, best_sim = None, 0.0
            for ci, members in enumerate(groups):   # the group it matches BEST (any member), not the first
                for r in members:
                    q = parts[r]
                    if mel_ is not None and abs(q.energy - p.energy) > 2.5:
                        continue                    # over one loop, a much louder passage is another section
                    if q.sung != p.sung:
                        continue
                    sim = _similarity(chroma, (q.start_bar, q.end_bar), (p.start_bar, p.end_bar), mel_)
                    if sim > (0.86 if mel_ is not None else base_thr) and sim > best_sim:
                        best, best_sim = ci, sim
            if best is not None:
                out.append(best)
                groups[best].append(i)
            else:
                groups.append([i])
                out.append(len(groups) - 1)
        return out
    letters = cluster(None)
    loop = False
    sung_letters = [l for l, p in zip(letters, parts) if p.sung]
    alternating = (len(set(sung_letters)) == 2 and len(sung_letters) >= 4 and
                   all(a != b for a, b in zip(sung_letters, sung_letters[1:])))   # the two halves of one loop
    if mel is not None and (len(set(sung_letters)) <= 1 or alternating):
        letters = cluster(mel)
        loop = True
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
    # a silent tail of 2 bars or less after a sung section is that section's ending (a held note,
    # a breath), not a section of its own
    tidy: list[Part] = []
    for p in parts:
        q = tidy[-1] if tidy else None
        if q is not None and q.sung and not p.sung and p.bars <= 2 and p is not parts[-1]:
            q.end_bar = p.end_bar
            continue
        tidy.append(p)
    parts = tidy
    # one harmony, two sections: verse and drop/chorus over the same loop differ in loudness
    # (the drums come in); split a letter whose members fall into a quiet and a loud group
    used = {p.letter for p in parts}
    for L_ in sorted(used):
        idx = [i for i, p in enumerate(parts) if p.letter == L_ and p.sung]
        if len(idx) < 3:
            continue
        es = sorted((parts[i].energy, i) for i in idx)
        gaps = [(es[k + 1][0] - es[k][0], k) for k in range(len(es) - 1)]
        g, k = max(gaps)
        ps = sorted((parts[i]._pitch, i) for i in idx if parts[i]._pitch > 0)
        pg = max(((ps[j + 1][0] - ps[j][0], j) for j in range(len(ps) - 1)), default=(0, 0))
        if g < 3.0 and pg[0] >= 4.0:          # same loudness, but the tune sits far higher: a chorus
            es, (g, k) = ps, (3.0, pg[1])
        if g >= 3.0:
            moved = [i for _, i in es[k + 1:]]
            # does the split-off group sound like a one-off section elsewhere (same register and
            # loudness)? then they're the same section (a chorus the harmony match missed)
            mp = float(np.mean([parts[i]._pitch for i in moved]))
            me = float(np.mean([parts[i].energy for i in moved]))
            twin = None
            for q in parts:
                if q.letter in used and q.letter != L_ and q.sung and \
                        sum(r.letter == q.letter for r in parts) == 1 and \
                        abs(q._pitch - mp) <= 2.0 and abs(q.energy - me) <= 2.5:
                    twin = q.letter
                    break
            new = twin or next(chr(c) for c in range(ord("A"), ord("Z") + 1) if chr(c) not in used)
            used.add(new)
            for i in moved:
                parts[i].letter = new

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
            # over one chord loop a "pre-chorus" is really the hook's first half
            if loop:
                # over one chord loop there's no pre-chorus: the lead-in is the hook's first half
                # if it sits in the hook's register, else the end of the verse
                def lp(letter):                  # the register of every repeat of this section
                    v = [q._pitch for q in parts if q.letter == letter and q._pitch > 0]
                    return float(np.mean(v)) if v else 0.0
                vp = [q._pitch for q in parts if q.sung and q.role == "verse" and q.letter not in (p.letter, nxt.letter)
                      and q._pitch > 0]
                def le(letter):
                    v = [q.energy for q in parts if q.letter == letter]
                    return float(np.mean(v)) if v else 0.0
                me, hk = lp(p.letter), lp(nxt.letter)
                v_mean = float(np.mean(vp)) if vp else me
                ve = [q.energy for q in parts if q.sung and q.role == "verse" and q.letter not in (p.letter, nxt.letter)]
                e_me, e_hk = le(p.letter), le(nxt.letter)
                e_v = float(np.mean(ve)) if ve else e_me
                # closer to the hook than to the verse, in register (semitones) and loudness (dB)
                lean = (abs(me - v_mean) - abs(me - hk)) + (abs(e_me - e_v) - abs(e_me - e_hk))
                hook = lean > 0.5
                p.role = "chorus" if hook else "verse"
            else:
                # a verse whose two halves sound different: its second half leads into the chorus
                # too, but it sits with the verse (register, loudness), not between verse and chorus
                v_prev = parts[i - 1]
                if v_prev.role == "verse" and v_prev.bars == 4 and p.bars == 4:
                    d_v = abs(p._pitch - v_prev._pitch) + abs(p.energy - v_prev.energy)
                    d_c = abs(p._pitch - nxt._pitch) + abs(p.energy - nxt.energy)
                    # or it repeats the verse's chords while the chorus's differ
                    s_v = _similarity(chroma, (v_prev.start_bar, v_prev.end_bar), (p.start_bar, p.end_bar), None)
                    s_c = _similarity(chroma, (nxt.start_bar, nxt.start_bar + p.bars), (p.start_bar, p.end_bar), None)
                    p.role = "verse" if d_v * 2.0 < d_c or s_v - s_c > 0.05 else "prechorus"
                else:
                    p.role = "prechorus"
        elif len(same) == 1 and first_chorus is not None and i > first_chorus and \
                (nxt is None or nxt.role == "chorus" or not nxt.sung):
            p.role = "bridge"
        else:
            p.role = "verse"

    # over one loop, a section that always follows the hook and sits with it in register and
    # loudness is the hook's second half
    if loop:
        def lean_to(letter, hook_letter):
            def avg(attr, L_):
                v = [getattr(q, attr) for q in parts if q.letter == L_ and (attr != "_pitch" or q._pitch > 0)]
                return float(np.mean(v)) if v else 0.0
            others = [q for q in parts if q.sung and q.role == "verse" and q.letter not in (letter, hook_letter)]
            if not others:
                return 0.0
            vp = float(np.mean([q._pitch for q in others if q._pitch > 0] or [avg("_pitch", letter)]))
            ve = float(np.mean([q.energy for q in others]))
            me, hk, e_me, e_hk = avg("_pitch", letter), avg("_pitch", hook_letter), avg("energy", letter), avg("energy", hook_letter)
            return (abs(me - vp) - abs(me - hk)) + (abs(e_me - ve) - abs(e_me - e_hk))
        for L_ in {p.letter for p in parts if p.role == "verse" and p.sung}:
            idx = [i for i, p in enumerate(parts) if p.letter == L_]
            if idx and all(i > 0 and parts[i - 1].role == "chorus" for i in idx):
                hook_letter = parts[idx[0] - 1].letter
                if lean_to(L_, hook_letter) > 0.5:
                    for i in idx:
                        parts[i].role = "chorus"

    # a run of one-off sections between two choruses (after the first) is the bridge
    letter_count: dict[str, int] = {}
    for p in parts:
        letter_count[p.letter] = letter_count.get(p.letter, 0) + 1
    first_ch = next((i for i, p in enumerate(parts) if p.role == "chorus"), None)
    i = 0
    while first_ch is not None and i < len(parts):
        if i > first_ch and parts[i].role == "verse" and letter_count[parts[i].letter] == 1:
            j = i
            while j < len(parts) and parts[j].role == "verse" and letter_count[parts[j].letter] == 1:
                j += 1
            bars = sum(p.bars for p in parts[i:j])
            if j < len(parts) and parts[j].role == "chorus" and parts[i - 1].role == "chorus" and bars <= 12:
                for p in parts[i:j]:
                    p.role = "bridge"
            i = j
        else:
            i += 1

    # a passage after the last chorus that repeats an earlier interlude (the EDM drop coming back)
    # is that interlude again, not yet the outro; the very last part stays the outro
    inter = {p.letter for p in parts if p.role == "interlude"}
    for p in parts[:-1]:
        if p.role == "outro" and p.letter in inter:
            p.role = "interlude"

    # consecutive verse spans are one verse (its halves can sound different); number verses and choruses
    counts = {"verse": 0, "chorus": 0}
    prev = None
    for p in parts:
        if p.role in counts:
            if not (prev is not None and prev.role == p.role):
                counts[p.role] += 1
            p.number = counts[p.role]
        prev = p
    chorus_idx = [i for i, p in enumerate(parts) if p.role == "chorus"]
    if chorus_idx:
        last_n = parts[chorus_idx[-1]].number
        for i in chorus_idx:
            parts[i].final = parts[i].number == last_n and last_n > 1
    return parts


# --------------------------------------------------------------------------
def genre_features(an: Analysis, grid: Grid, n_bars: int, chart=None, solo=None) -> dict:
    """Audio evidence for the genre: tempo, drums, the drum pattern inside a bar (four on the
    floor, backbeat, boom-chick, dembow), sub-bass, distortion, chord colour and the vocal line."""
    m = grid.beats_per_bar
    idx = [grid.an_index(b) for b in range(n_bars * m)]
    idx = [i for i in idx if 0 <= i < len(an.beat_rms_db) and an.beat_rms_db[i] > -30]
    perc = float(np.percentile(an.beat_perc[idx], 75)) if idx else 0.0
    f = dict(tempo=round(an.tempo, 1), meter=m, drums=round(perc, 3))
    if idx:
        f["sub"] = round(float(np.median(an.beat_subbass[idx])), 3) if an.beat_subbass is not None else 0.0
        f["flat"] = round(float(np.median(an.beat_flat[idx])), 3) if an.beat_flat is not None else 0.0
    # bar profiles over the bars where the drums play
    drum_bars = [b for b in range(n_bars) if np.mean([an.beat_perc[grid.an_index(b * m + j)]
                                                      for j in range(m) if 0 <= grid.an_index(b * m + j) < len(an.beat_perc)] or [0]) > 0.09]
    bars = drum_bars if len(drum_bars) >= 4 else list(range(n_bars))

    def prof(feat):
        acc, cnt = np.zeros(12 * m), 0
        for b in bars:
            ii = [grid.an_index(b * m + j) for j in range(m)]
            if all(0 <= i < len(feat) for i in ii):
                acc += np.concatenate([feat[i] for i in ii])
                cnt += 1
        return acc / max(1, cnt) / (acc.max() / max(1, cnt) + 1e-9) if cnt else np.zeros(12 * m)

    def pk(p, k):            # strength at a 1/12-beat position (one slot of detection latency)
        return float(max(p[k % len(p)], p[(k + 1) % len(p)]))
    if m == 4:
        lo, sn = prof(an.beat_low12), prof(an.beat_snare12) if an.beat_snare12 is not None else None
        beats = [pk(lo, 12 * j) for j in range(4)]
        offs = [pk(lo, 12 * j + 6) for j in range(4)]
        f["four"] = round(min(beats) / (max(beats) + 1e-9), 2)              # kick on every beat, evenly
        f["low_off"] = round(np.mean(offs) / (np.mean(beats) + 1e-9), 2)    # bass/kick between the beats
        f["boomchick"] = round((beats[0] + beats[2]) / (beats[1] + beats[3] + 1e-9), 2)
        cp = prof(an.beat_comp12) if an.beat_comp12 is not None else None
        if cp is not None:
            cb = [pk(cp, 12 * j) for j in range(4)]
            f["comp_backbeat"] = round((cb[1] + cb[3]) / (cb[0] + cb[2] + 1e-9), 2)
        if sn is not None:
            sb = [pk(sn, 12 * j) for j in range(4)]
            f["backbeat"] = round((sb[1] + sb[3]) / (sb[0] + sb[2] + 1e-9), 2)
            dem = np.mean([pk(sn, k) for k in (9, 18, 33, 42)])
            f["dembow"] = round(dem / (np.mean([pk(sn, k) for k in (6, 30, 3, 27)]) + 1e-9), 2)
    if chart:
        tot = sum(s.end - s.start for s in chart if not s.chord.is_none) or 1.0
        f["sevenths"] = round(sum(s.end - s.start for s in chart if not s.chord.is_none
                                  and s.chord.quality in ("7", "maj7", "m7")) / tot, 2)
        labels = [s.chord.label() for s in chart if not s.chord.is_none]
        f["chords_per_8bars"] = round(len(labels) / max(1, n_bars) * 8, 1)
        f["distinct"] = len(set(labels))
    f["swing"] = groove_feel(an, grid, 0, n_bars) == "triplet"
    if solo:
        ps = np.array([n.midi for n in solo])
        f["mel_iqr"] = float(np.percentile(ps, 75) - np.percentile(ps, 25))
        f["mel_med"] = float(np.median(ps))
        f["mel_16th"] = round(float(np.mean([abs(n.start * 4 - round(n.start * 4)) < 1e-6 and
                                             abs(n.start * 2 - round(n.start * 2)) > 1e-6 for n in solo])), 2)
        f["mel_rate"] = round(len(solo) / max(1.0, sum(n.dur for n in solo)), 2)
    f["minor"] = an.key.mode == "minor"
    return f


GENRES = ("hiphop", "pop", "rock", "rnb", "latin", "country", "edm")


def detect_genre(f: dict) -> tuple[str, str, dict]:
    """Score the seven genres from genre_features(); returns (genre, mode, scores).
    mode: band (drums) | ballad (no drums, slow) | unplugged (no drums) | waltz (3/4).
    Pop is the default: another genre has to show its own fingerprints to beat it."""
    t, d = f["tempo"], f["drums"]
    g = lambda k, dflt=0.0: f.get(k, dflt)
    sc = {k: 0.0 for k in GENRES}
    sc["pop"] = 2.0
    band = d >= 0.075
    if band:
        # four-on-the-floor kick, dance tempo, sub bass, off-beat bass
        sc["edm"] += 2.0 * (g("four") > 0.7) + 1.0 * (118 <= t <= 135) + 1.0 * (g("sub") > 0.15) \
            + 0.5 * (g("low_off") > 0.6) - 1.0 * (g("sevenths") > 0.4)
        # 808 sub, slower tempo, a low narrow 16th-note vocal, syncopated low end
        sc["hiphop"] += 1.0 * (g("sub") > 0.10) + 1.0 * (g("sub") > 0.16) + 1.0 * (t < 100) \
            + 1.0 * (g("mel_iqr", 9) <= 5 and g("mel_med", 70) < 66) + 0.5 * (g("mel_16th") > 0.06) \
            + 0.5 * (g("mel_rate") > 1.1) + 0.5 * (g("low_off") > 0.5) - 1.5 * (g("four") > 0.7) \
            - 1.0 * (g("dembow") > 3.0)
        # dembow / tresillo snare pattern
        sc["latin"] += 3.5 * (g("dembow") > 3.0) + 0.5 * (85 <= t <= 105) + 0.5 * (g("low_off") > 0.5) \
            - 1.0 * (g("sevenths") > 0.4)
        # distorted guitars, a hard backbeat, plain triads
        sc["rock"] += 2.5 * (g("flat") > 0.095 and g("four") < 0.7) + 0.5 * (t >= 100) \
            + 0.5 * (g("sevenths") < 0.15) + 0.5 * (g("backbeat") > 1.3)
        # 7th chords, swing / shuffle, slower
        sc["rnb"] += 2.0 * (g("sevenths") > 0.25) + 0.5 * (g("sevenths") > 0.45) + 1.0 * bool(g("swing")) \
            + 0.5 * (t < 100) - 0.5 * (g("four") > 0.7)
        # boom-chick: guitar on 2 and 4, bass on 1 and 3, plain major triads
        sc["country"] += 1.5 * (g("comp_backbeat") > 1.3) + 1.0 * (g("boomchick") > 1.6) \
            + 0.3 * (not g("minor")) + 0.3 * (g("sevenths") < 0.1) + 0.3 * (g("sub") < 0.08) \
            + 0.3 * (95 <= t <= 140) - 1.0 * (g("four") > 0.7)
    else:
        sc["rnb"] += 2.5 * (g("sevenths") > 0.3) + 0.5 * bool(g("swing"))
        sc["country"] += 2.5 * (not g("minor") and g("sevenths") < 0.1 and t >= 92)
    genre = max(sc, key=lambda k: (sc[k], k == "pop"))
    if f["meter"] == 3:
        mode = "waltz"
    elif not band:
        mode = "ballad" if t < 92 else "unplugged"
    elif t < 76 and genre in ("pop", "country"):
        mode = "ballad"
    else:
        mode = "band"
    return genre, mode, {k: round(float(v), 2) for k, v in sc.items()}


# --------------------------------------------------------------------------
def groove_feel(an: Analysis, grid: Grid, start_bar: int, end_bar: int) -> str:
    """'triplet' when the band's comping sits on 1/3 and 2/3 of the beat (12/8 or shuffle feel)."""
    m = grid.beats_per_bar
    # comping instruments (piano / guitar) or the drums' hi-hats and snare (a shuffle)
    for feat in (an.beat_comp12, an.beat_snare12):
        if feat is None:
            continue
        prof = _bar_profile(feat, an, grid, start_bar, end_bar)
        if prof is None:
            continue

        def at(k):        # strength at position k of every beat (k or k+1: detection latency)
            return np.mean([max(prof[j * 12 + k], prof[j * 12 + k + 1]) for j in range(m)])
        trip = 0.5 * (at(4) + at(8))
        eighth = at(6)
        sixteenth = 0.5 * (at(3) + at(9))
        if trip > 1.15 * eighth and trip > 0.25 and trip > 1.1 * sixteenth:
            return "triplet"
    return "straight"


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
