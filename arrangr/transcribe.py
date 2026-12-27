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
    lyric: str | None = None       # syllable sung on this note (lyrics.py)
    syllabic: str | None = None    # single | begin | middle | end
    rap: bool = False              # rapped (no real pitch): written with x noteheads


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
    # a one-beat 'chord' alone in silence or talking is noise, not the song starting
    for i, sg in enumerate(segs):
        if sg.chord.is_none or sg.end - sg.start > 1:
            continue
        before = segs[i - 1] if i > 0 else None
        after = segs[i + 1] if i + 1 < len(segs) else None
        quiet_b = before is None or (before.chord.is_none and before.end - before.start >= 2)
        quiet_a = after is None or (after.chord.is_none and after.end - after.start >= 2)
        if quiet_b and quiet_a:
            sg.chord = Chord(-1, "")
    segs = _merge(segs)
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
    lead: float = 0.0             # beats before `start` already spelled in this key (the pivot chord)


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


def tuning_offset(an: Analysis) -> float:
    """How far (in semitones, -0.5..0.5) the recording sits from A440 equal temperament,
    from the melody's own pitch track (salience-weighted circular mean)."""
    x = an.melody_midi
    v = np.isfinite(x)
    if v.sum() < 50:
        return 0.0
    dev = x[v] - np.round(x[v])
    w = np.nan_to_num(an.melody_salience[v]) + 1e-6
    off = float(np.angle(np.sum(w * np.exp(2j * np.pi * dev))) / (2 * np.pi))
    return off if abs(off) >= 0.06 else 0.0


def transcribe_melody(an: Analysis, grid: Grid, keys: list[KeySeg], chart: list[ChordSeg],
                      swing=None, feel: str = "auto") -> list[Note]:
    """The sung line as notes on the beat grid.

    Rhythm: straight music is written in eighths and 16ths.  Triplets are used only where the
    band swings (swing(bar) is True, or feel='triplet'), or for an unmistakable triplet: notes
    exactly on the beat, 1/3 and 2/3 and nothing in between.
    Pitch: tuning-corrected; a note keeps going while the pitch stays within ~3/4 semitone of
    its centre (vibrato and scoops don't split it) and its pitch is the median of its middle."""
    m = grid.beats_per_bar
    tune = tuning_offset(an)
    mel = an.melody_midi - tune
    pos = grid.time_to_beat(an.frame_times)
    ok = np.isfinite(pos)
    slot_of = np.full(len(pos), -1)
    slot_of[ok] = np.floor(pos[ok] * SLOTS_PER_BEAT).astype(int)
    n_slots = grid.total_beats * SLOTS_PER_BEAT

    slot_f = np.full(n_slots, np.nan)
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
        x = mel[fr]
        v = np.isfinite(x)
        if v.mean() >= 0.5:
            slot_f[s] = float(np.median(x[v]))
            slot_vocal[s] = float(np.mean(an.melody_vocal[fr][v]))
            slot_sal[s] = float(np.nanmean(an.melody_salience[fr][v]))
        on = an.onset_env[fr]
        slot_onset[s] = float(np.nanmax(on)) if len(on) else 0.0

    pos_on = slot_onset[slot_onset > 0]
    onset_thr = max(0.12, float(np.percentile(pos_on, 85))) if len(pos_on) else 1e9

    def attack_at(s):
        return slot_onset[s] >= 0.6 * onset_thr and slot_onset[s] >= slot_onset[max(0, s - 2):s].max(initial=0) * 1.5

    # notes with pitch hysteresis
    seg: list[list] = []        # [start_slot, end_slot, [pitches], vocal_sum]
    for s in range(n_slots):
        pf = slot_f[s]
        if not np.isfinite(pf):
            continue
        if seg and seg[-1][1] == s and not attack_at(s) and abs(pf - np.median(seg[-1][2])) < 0.75:
            seg[-1][1] = s + 1
            seg[-1][2].append(pf)
            seg[-1][3] += slot_vocal[s]
        else:
            seg.append([s, s + 1, [pf], slot_vocal[s]])

    def centre(ps):
        k = len(ps)
        mid = ps[k // 4: k - k // 6] if k >= 4 else ps      # skip the scoop at the start, the fall at the end
        return int(np.round(np.median(mid)))
    raw = [[a_, e_, centre(ps), vs] for a_, e_, ps, vs in seg]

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

    # ---- rhythm: one grid per beat
    def beat_onsets(b: int) -> list[float]:
        ons = [o - b * 12 for o, *_ in merged if b * 12 - 2 <= o < b * 12 + 10]
        first = min(ons, key=abs) if ons else None
        if first is not None and abs(first) <= 2:     # the beat grid can drift a little: trust a note near the beat
            ons = [x - first for x in ons]
        return ons

    def swings(b: int) -> bool:
        if feel == "triplet":
            return True
        if feel == "straight":
            return False
        return bool(swing(b // m)) if swing is not None else False

    def beat_grid(b: int) -> int:
        ons = beat_onsets(b)
        if not ons:
            return 6
        e = lambda g: sum(min(abs(x - q) for q in g) for x in ons)
        e8, e16, e3 = e((0, 6, 12)), e((0, 3, 6, 9, 12)), e((0, 4, 8, 12))
        if swings(b):
            third = any(min(abs(x - 4), abs(x - 8)) <= 1 for x in ons)
            return 4 if (third and e3 + 1.0 < 0.7 * e8) else 6
        # straight: an unmistakable triplet only -- exactly three notes, evenly spaced across the
        # beat (on it, ~1/3, ~2/3), fitting the triplet grid clearly better than 16ths
        inb = sorted(x for x in ons if -1 <= x <= 10)
        if (feel != "straight" and len(inb) == 3 and abs(inb[0]) <= 1 and 3 <= inb[1] <= 5 and 7 <= inb[2] <= 9
                and 3 <= inb[2] - inb[1] <= 5 and e3 + 1.0 < e16):
            return 4
        # 16ths when a note clearly sits on the "e" or the "a" of the beat
        if any(min(abs(x - 3), abs(x - 9)) + 0.5 < min(abs(x), abs(x - 6), abs(x - 12)) for x in ons):
            return 3
        return 6

    grids: dict[int, int] = {}

    def snap(o: int) -> int:
        b = int(np.floor((o + 2) / 12))                      # an onset a hair early belongs to beat b
        g = grids.setdefault(b, beat_grid(b))
        ons = [o2 - b * 12 for o2, *_ in merged if b * 12 - 2 <= o2 < b * 12 + 10]
        first = min(ons, key=abs) if ons else 0
        off = first if abs(first) <= 2 else 0                # same local phase correction
        return b * 12 + int(round((o - b * 12 - off) / g)) * g

    q: list[list] = []          # [start_slot, end_slot, midi, vocal, original_start]
    for st, en, p, vs in merged:
        a = snap(st)
        e = max(snap(en), a + grids[int(np.floor((st + 2) / 12))])
        rec = [a, e, p, vs / max(1, en - st), st]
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
    for a, e, p, v, st in q:
        n = Note(a / SLOTS_PER_BEAT, (e - a) / SLOTS_PER_BEAT, p, v)
        prev = final[-1] if final else None
        reattack = slot_onset[max(0, st - 1):st + 2].max(initial=0.0) >= 0.6 * onset_thr
        if (prev and prev.midi == n.midi and abs(prev.start + prev.dur - n.start) < 1e-6 and not reattack
                and prev.dur < 1.0 and n.dur < 1.0):
            prev.dur += n.dur              # one held note that the tracker split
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


# --------------------------------------------------------------------------
# Rap: a voice whose syllables glide and never settle on a pitch
# --------------------------------------------------------------------------
def note_steadiness(an: Analysis, grid: Grid, notes: list[Note]) -> np.ndarray:
    """Per note: share of its voiced frames within half a semitone of the note's own centre
    (after the first fifth, where a sung note scoops).  Sung notes, vibrato included, score
    about 0.8-1.0; rapped or spoken syllables slide through 1-3 semitones and score low."""
    pos = grid.time_to_beat(an.frame_times)
    out = np.full(len(notes), np.nan)
    order = np.argsort(pos)
    ps = pos[order]
    for i, n in enumerate(notes):
        a, b = np.searchsorted(ps, n.start), np.searchsorted(ps, n.start + n.dur)
        fr = order[a:b]
        if len(fr) < 4:
            continue
        x = an.melody_midi[fr]
        voiced = np.isfinite(x)
        if voiced.mean() < 0.3:
            out[i] = 0.0                       # mostly unvoiced: consonants, whispered
            continue
        x = x[voiced][len(x[voiced]) // 5:]
        if len(x) < 3:
            continue
        out[i] = float(np.mean(np.abs(x - np.median(x)) <= 0.5))
    return out


def rap_sections(an: Analysis, grid: Grid, notes: list[Note], spans: list[tuple[float, float]],
                 thr: float = 0.8) -> list[bool]:
    """Which sections (beat spans) are rapped: most of their notes are unsteady."""
    st = note_steadiness(an, grid, notes)
    out = []
    for a, b in spans:
        v = np.array([st[i] for i, n in enumerate(notes) if a <= n.start < b and np.isfinite(st[i])])
        out.append(bool(len(v) >= 6 and np.median(v) < thr))
    return out
