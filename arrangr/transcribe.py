"""
Turn the analysis into musical time:
  * a score grid (beats counted from the first downbeat, bars of N beats)
  * a chord chart that follows the recording: chords change on whatever beat they change on
  * key segments (the song's own modulations), snapped to bar lines
  * the melody as quantized, singer-friendly notes
  * which sections are actually sung (solo gating)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analysis import CHORDS, Analysis, Chord, Key


@dataclass
class Note:
    start: float          # score beats
    dur: float            # beats
    midi: int
    vocal: float = 0.0


@dataclass
class ChordSeg:
    start: float
    end: float
    chord: Chord


@dataclass
class Grid:
    beats_per_bar: int
    shift: int                    # score_beat = analysis_beat_index + shift
    beat_times: np.ndarray
    n_bars: int

    def time_to_beat(self, t):
        idx = np.arange(len(self.beat_times))
        return np.interp(t, self.beat_times, idx, left=np.nan, right=np.nan) + self.shift

    def an_index(self, score_beat: int) -> int:
        return int(score_beat) - self.shift

    @property
    def total_beats(self) -> int:
        return self.n_bars * self.beats_per_bar


def make_grid(an: Analysis) -> Grid:
    m = an.beats_per_bar
    shift = (m - an.downbeat_phase) % m
    last_beat = len(an.beat_times) - 1 + shift
    n_bars = int(np.ceil((last_beat + 1) / m))
    return Grid(m, shift, an.beat_times, n_bars)


# --------------------------------------------------------------------------
# Chords that follow the recording
# --------------------------------------------------------------------------
CHORD_INDEX = {c: i for i, c in enumerate(CHORDS)}


def chord_chart(an: Analysis, grid: Grid, rhythm: str = "auto") -> list[ChordSeg]:
    """rhythm:
        "song"   - every change the recording makes, down to one beat
        "auto"   - same, but one-beat chords must be clearly heard to survive (default)
        "simple" - at most two chords per bar (half-bar grid), for beginners
    """
    per_beat: list[Chord | None] = [None] * grid.total_beats
    for i, ch in enumerate(an.beat_chords):
        b = i + grid.shift
        silent = an.beat_rms_db[i] < -30 or an.beat_times[i] < 0
        if 0 <= b < len(per_beat) and not silent:
            per_beat[b] = ch

    if rhythm == "simple":
        return _chart_simple(per_beat, grid)

    segs: list[ChordSeg] = []
    for b, c in enumerate(per_beat):
        c = c if c is not None else Chord(-1, "")
        if segs and segs[-1].chord == c:
            segs[-1].end = b + 1
        else:
            segs.append(ChordSeg(b, b + 1, c))
    segs = _fill_gaps(segs)

    def evidence(seg: ChordSeg, chord: Chord) -> float:
        if chord.is_none or an.chord_scores is None:
            return 0.0
        ci = CHORD_INDEX[chord]
        idx = [grid.an_index(b) for b in range(int(seg.start), int(seg.end))]
        idx = [i for i in idx if 0 <= i < an.chord_scores.shape[1]]
        return float(np.mean(an.chord_scores[ci, idx])) if idx else 0.0

    # Remove chords too short to sing, merging each into the neighbour it sounds most like.
    while True:
        cand = [i for i, s in enumerate(segs) if not s.chord.is_none and s.end - s.start < 2]
        drop = None
        for i in sorted(cand, key=lambda i: segs[i].end - segs[i].start):
            s = segs[i]
            nbrs = [j for j in (i - 1, i + 1) if 0 <= j < len(segs) and not segs[j].chord.is_none]
            if not nbrs:
                continue
            best = max(nbrs, key=lambda j: (evidence(s, segs[j].chord), j < i))
            keep = rhythm == "song" or evidence(s, s.chord) - evidence(s, segs[best].chord) > 0.09
            if not keep:
                drop = (i, best)
                break
        if drop is None:
            break
        i, j = drop
        segs[j].start = min(segs[j].start, segs[i].start)
        segs[j].end = max(segs[j].end, segs[i].end)
        del segs[i]
    return _merge(segs)


def _chart_simple(per_beat, grid: Grid) -> list[ChordSeg]:
    m = grid.beats_per_bar
    span = 2 if m == 4 else m
    segs = []
    for s in range(0, grid.total_beats, span):
        window = [c for c in per_beat[s:s + span] if c is not None]
        if not window:
            ch = Chord(-1, "")
        else:
            counts: dict[Chord, int] = {}
            for c in window:
                counts[c] = counts.get(c, 0) + 1
            top = max(counts.values())
            ch = next(c for c in window if counts[c] == top)
        segs.append(ChordSeg(s, s + span, ch))
    return _merge(_fill_gaps(segs))


def _fill_gaps(segs: list[ChordSeg]) -> list[ChordSeg]:
    """'No chord' inside the song -> hold the previous chord (the choir keeps singing)."""
    real = [i for i, s in enumerate(segs) if not s.chord.is_none]
    if not real:
        return []
    for i in range(real[0] + 1, real[-1] + 1):
        if segs[i].chord.is_none:
            segs[i].chord = segs[i - 1].chord
    return _merge(segs)


def _merge(segs: list[ChordSeg]) -> list[ChordSeg]:
    out: list[ChordSeg] = []
    for s in segs:
        if out and out[-1].chord == s.chord and abs(out[-1].end - s.start) < 1e-9:
            out[-1].end = s.end
        else:
            out.append(ChordSeg(s.start, s.end, s.chord))
    return out


def chord_at(chart: list[ChordSeg], beat: float) -> Chord:
    for s in chart:
        if s.start <= beat < s.end:
            return s.chord
    return Chord(-1, "")


# --------------------------------------------------------------------------
# Key segments (the recording's own modulations)
# --------------------------------------------------------------------------
@dataclass
class KeySeg:
    start: float
    key: Key
    lifted: bool = False          # True when the arranger added this key change


def key_segments(an: Analysis, grid: Grid) -> list[KeySeg]:
    m = grid.beats_per_bar
    segs: list[KeySeg] = []
    for i, k in enumerate(an.key_path):
        b = i + grid.shift
        if not segs:
            segs.append(KeySeg(0.0, k))
        elif k != segs[-1].key:
            segs.append(KeySeg(float(round(b / m) * m), k))      # key changes go on a bar line
    return segs


def key_at(segs: list[KeySeg], beat: float) -> Key:
    k = segs[0].key
    for s in segs:
        if s.start <= beat + 1e-9:
            k = s.key
    return k


# --------------------------------------------------------------------------
# Melody quantization
# --------------------------------------------------------------------------
SLOTS_PER_BEAT = 12     # analyse on twelfths of a beat; notate on eighths or triplet eighths


def transcribe_melody(an: Analysis, grid: Grid, keys: list[KeySeg], chart: list[ChordSeg]) -> list[Note]:
    pos = grid.time_to_beat(an.frame_times)
    ok = np.isfinite(pos)
    slot_of = np.full(len(pos), -1)
    slot_of[ok] = np.floor(pos[ok] * SLOTS_PER_BEAT).astype(int)
    n_slots = grid.total_beats * SLOTS_PER_BEAT

    slot_pitch = [None] * n_slots
    slot_onset = np.zeros(n_slots)
    slot_vocal = np.zeros(n_slots)
    slot_sal = np.zeros(n_slots)
    order = np.argsort(slot_of, kind="stable")
    so = slot_of[order]
    bounds = np.searchsorted(so, np.arange(n_slots + 1))
    for s in range(n_slots):
        fr = order[bounds[s]:bounds[s + 1]]
        if len(fr) == 0:
            continue
        x = an.melody_midi[fr]
        v = np.isfinite(x)
        if v.mean() >= 0.5:
            slot_pitch[s] = int(np.round(np.median(x[v])))
            slot_vocal[s] = float(np.mean(an.melody_vocal[fr][v]))
            slot_sal[s] = float(np.nanmean(an.melody_salience[fr][v]))
        on = an.onset_env[fr]
        slot_onset[s] = float(np.nanmax(on)) if len(on) else 0.0

    pos_on = slot_onset[slot_onset > 0]
    onset_thr = max(0.12, float(np.percentile(pos_on, 85))) if len(pos_on) else 1e9

    raw: list[list] = []   # [start_slot, end_slot, midi, vocal_sum]
    for s in range(n_slots):
        p = slot_pitch[s]
        if p is None:
            continue
        reattack = slot_onset[s] >= 0.6 * onset_thr and slot_onset[s] >= slot_onset[max(0, s - 2):s].max(initial=0) * 1.5
        if raw and raw[-1][1] == s and raw[-1][2] == p and not reattack:
            raw[-1][1] = s + 1
            raw[-1][3] += slot_vocal[s]
        else:
            raw.append([s, s + 1, p, slot_vocal[s]])

    # absorb 1-slot blips (sixteenth fragments) into a neighbour
    cleaned: list[list] = []
    for i, n in enumerate(raw):
        if n[1] - n[0] >= 3:                     # shorter than a sixteenth = a blip
            cleaned.append(n)
            continue
        if cleaned and cleaned[-1][1] == n[0]:
            cleaned[-1][1] = n[1]
        elif i + 1 < len(raw) and raw[i + 1][0] == n[1]:
            raw[i + 1][0] = n[0]
    merged: list[list] = []
    for n in cleaned:
        if merged and merged[-1][1] == n[0] and merged[-1][2] == n[2] and slot_onset[n[0]] < 0.6 * onset_thr:
            merged[-1][1] = n[1]
            merged[-1][3] += n[3]
        else:
            merged.append(list(n))

    # An instrument showing through the singer's breath: a 'note' that follows a sung note
    # without any attack of its own, fades away, and doesn't sound sung -> it's a rest.
    kept = []
    for i, n in enumerate(merged):
        st, en, p, vs = n
        attack = slot_onset[max(0, st - 2):st + 3].max(initial=0.0)
        vocal = vs / max(1, en - st)
        s0 = slot_sal[st:st + 3]
        s1 = slot_sal[max(st, en - 3):en]
        fading = len(s0) and len(s1) and s1.mean() < 0.8 * s0.mean()
        follows = kept and abs(kept[-1][1] - st) <= 1
        if follows and attack < 0.35 * onset_thr and fading and vocal < 0.75 and en - st >= SLOTS_PER_BEAT // 2:
            continue
        kept.append(n)
    merged = kept

    # octave errors: a note an octave away from its phrase neighbours gets folded back
    def near(i, j):
        a, b = sorted((i, j))
        return 0 <= a and b < len(merged) and (merged[b][0] - merged[a][1]) < SLOTS_PER_BEAT

    for i in range(len(merged)):
        p = merged[i][2]
        nb = [merged[j][2] for j in (i - 1, i + 1) if j != i and near(i, j)]
        if not nb:
            continue
        for d in (12, -12):
            if all(abs(p - x) >= 9 for x in nb) and all(abs(p - d - x) <= 7 for x in nb):
                merged[i][2] = p - d
                break

    # Quantize.  Each beat is notated either in straight eighths or in triplet eighths,
    # whichever explains that beat's onsets better (triplets must clearly win).
    def beat_onsets(b: int) -> list[float]:
        ons = [o - b * 12 for o, *_ in merged if b * 12 - 2 <= o < b * 12 + 10]
        # the beat grid can drift by ~1/8 beat; if a note starts near the beat, trust it as the beat
        first = min(ons, key=abs) if ons else None
        if first is not None and abs(first) <= 2:
            ons = [x - first for x in ons]
        return ons

    def beat_grid(b: int) -> int:
        ons = beat_onsets(b)
        if len(ons) < 2:
            return 6
        e2 = sum(min(abs(x - g) for g in (0, 6, 12)) for x in ons)
        e3 = sum(min(abs(x - g) for g in (0, 4, 8, 12)) for x in ons)
        third = any(min(abs(x - 4), abs(x - 8)) <= 1 for x in ons)
        return 4 if (third and e3 + 1.0 < 0.7 * e2) else 6

    grids: dict[int, int] = {}

    def snap(o: int) -> int:
        b = int(np.floor((o + 2) / 12))                      # an onset a hair early belongs to beat b
        g = grids.setdefault(b, beat_grid(b))
        ons = [o2 - b * 12 for o2, *_ in merged if b * 12 - 2 <= o2 < b * 12 + 10]
        first = min(ons, key=abs) if ons else 0
        off = first if abs(first) <= 2 else 0                # same local phase correction
        return b * 12 + int(round((o - b * 12 - off) / g)) * g

    q: list[list] = []          # [start_slot, end_slot, midi, vocal]
    for st, en, p, vs in merged:
        a = snap(st)
        e = max(snap(en), a + grids[int(np.floor((st + 2) / 12))])
        rec = [a, e, p, vs / max(1, en - st)]
        if q and a <= q[-1][0]:
            if e - a > q[-1][1] - q[-1][0]:
                q[-1] = rec
            continue
        if q and q[-1][1] > a:
            q[-1][1] = a
        q.append(rec)
    # legato: close gaps shorter than a beat so the line is singable
    for i in range(len(q) - 1):
        if 0 < q[i + 1][0] - q[i][1] < SLOTS_PER_BEAT:
            q[i][1] = q[i + 1][0]
    final: list[Note] = []
    for a, e, p, v in q:
        n = Note(a / SLOTS_PER_BEAT, (e - a) / SLOTS_PER_BEAT, p, v)
        prev = final[-1] if final else None
        straight = lambda x: abs(x * 2 - round(x * 2)) < 1e-6
        if (prev and prev.midi == n.midi and abs(prev.start + prev.dur - n.start) < 1e-6
                and prev.dur < 1.0 and n.dur < 1.0 and straight(prev.dur) and straight(n.dur)):
            prev.dur += n.dur              # two eighths on one pitch were really one held note
        else:
            final.append(n)

    # tidy chromatic noise: short non-diatonic, non-chord notes -> nearest note of the local key
    for n in final:
        key = key_at(keys, n.start)
        scale = set(key.scale_pcs())
        if key.mode == "minor":
            scale.add(key.leading_tone())
        pc = n.midi % 12
        if pc in scale:
            continue
        ch = set(chord_at(chart, n.start).pcs())
        if pc in ch or n.dur >= 1.5:
            continue
        for d in (1, -1, 2, -2):
            if (n.midi + d) % 12 in scale:
                n.midi += d
                break
    return final


# --------------------------------------------------------------------------
# Which sections are sung?
# --------------------------------------------------------------------------
def gate_solo(notes: list[Note], units: list[tuple[float, float]], beats_per_bar: int,
              mode: str = "auto", solo_start_beat: float | None = None):
    """units: (start_beat, end_beat) spans, normally the detected sections.
    Returns (solo_notes, instrumental_notes, sung_flags, vocalness_per_unit)."""
    n_u = len(units)
    voc = np.zeros(n_u)
    wt = np.zeros(n_u)

    def unit_of(b):
        for k, (a, e) in enumerate(units):
            if a <= b < e:
                return k
        return None

    for n in notes:
        k = unit_of(n.start)
        if k is not None:
            voc[k] += n.vocal * n.dur
            wt[k] += n.dur
    lens = np.array([e - a for a, e in units], float)
    has = wt >= np.maximum(2.0, 0.25 * lens)          # sung only with real coverage
    v = np.where(has, voc / np.maximum(wt, 1e-9), np.nan)
    sung = has.copy()
    if mode == "off":
        pass
    elif solo_start_beat is not None:
        sung &= np.array([e > solo_start_beat for _, e in units])
    else:
        vals = v[has]
        if len(vals) >= 2 and vals.max() - vals.min() > 0.22 and vals.min() < 0.3:
            lo, hi = vals.min(), vals.max()
            sung = has & (v >= max(lo + 0.3 * (hi - lo), 0.3))

    is_solo = []
    for n in notes:
        k = unit_of(n.start)
        if solo_start_beat is not None and n.start < solo_start_beat:
            is_solo.append(False)
        else:
            is_solo.append(bool(k is not None and sung[k]))
    # pickups: vocal-sounding notes in the bar before a sung section belong to the singer
    if mode != "off" and solo_start_beat is None:
        for k in range(n_u):
            if not sung[k] or (k > 0 and sung[k - 1]):
                continue
            a = units[k][0]
            for i, n in enumerate(notes):
                if a - beats_per_bar <= n.start < a and n.vocal >= 0.3:
                    is_solo[i] = True
    solo = [n for n, s in zip(notes, is_solo) if s]
    inst = [n for n, s in zip(notes, is_solo) if not s]
    return solo, inst, sung, v
