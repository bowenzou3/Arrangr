"""The top choir voice when there is a soloist.

Doubling the lead note-for-note makes the texture heavy and choral, and it ties the soloist's
hands (every run or late entrance clashes). So with a soloist the top voice gets its own job:

* **halo:** a high, quiet chord tone (5th, 9th or 7th first) held above the solo on "Oo", moving
  as little as possible from chord to chord: a shimmering pad over the lead.
* **below:** when the soloist sits too high for a halo (belting), the top voice sings a 3rd or 6th
  *under* the solo, only on the solo's long notes, so the lead cuts through on top.
* **stabs:** in punchy choruses the top voice joins the altos and tenors on the backbeat hits
  (the arrangement's own "popchorus" texture without the tune on top).
* **double:** only the final chorus doubles the solo, for maximum punch on the biggest hook.

Echoes of the soloist's phrase endings (ear candy) then answer the lead in its pauses.
Every note is checked against the voice below (no crossing, no gap wider than allowed) and
never sits a half step from what the soloist sings at that moment.
"""
from __future__ import annotations

from .analysis import Chord
from .arrange import DYN, PartNote, Section, _pitch_at, _replace
from .ensemble import Ensemble
from .transcribe import ChordSeg, Note, chord_at
from .modulation import VOICE_WORD


def _segs(chart: list[ChordSeg], a: float, b: float):
    out = []
    for s in chart:
        lo, hi = max(a, s.start), min(b, s.end)
        if hi > lo + 1e-6 and not s.chord.is_none:
            out.append((lo, hi, s.chord))
    return out


def _solo_in(solo: list[Note], a: float, b: float) -> list[int]:
    return [n.midi for n in solo if n.start < b - 1e-6 and n.start + n.dur > a + 1e-6 and not n.rap]


def _ok_under(parts, ens: Ensemble, a: float, b: float, p: int) -> bool:
    """p in the top voice over [a, b) stays above the 2nd voice and within the allowed gap."""
    t = a
    while t < b - 1e-6:
        below = _pitch_at(parts[1], t)
        if below is not None and (p < below or p - below > ens.max_gap[0]):
            return False
        t += 0.25
    return True


def _no_rub(p: int, sung: list[int]) -> bool:
    """Never a half step (or major 7th / minor 9th) against the soloist."""
    return all((p - q) % 12 not in (1, 11) for q in sung)


def _pref(p: int, ch: Chord, color: bool) -> float:
    """Halo colour: 5th, 9th, 7th shimmer; the 3rd and root sound like doubling the chord."""
    iv = (p - ch.root) % 12
    if iv == 7:
        return 0.0
    if iv in (10, 11) and iv in [(x - ch.root) % 12 for x in ch.pcs()]:
        return 0.3
    if iv == 2:
        return 0.4 if color else 9.0
    if iv in (3, 4):
        return 1.0
    if iv == 0:
        return 1.4
    return 0.8


def _merge(notes: list[PartNote]) -> list[PartNote]:
    out: list[PartNote] = []
    for n in notes:
        if out and out[-1].midi == n.midi and abs(out[-1].start + out[-1].dur - n.start) < 1e-6:
            out[-1].dur += n.dur
        else:
            out.append(n)
    return out


def halo(parts, sec: Section, chart, solo, ens: Ensemble, color: bool):
    v0 = ens.voices[0]
    segs = _segs(chart, sec.start, sec.end)
    if not segs:
        return None
    prev = _pitch_at(parts[0], sec.start - 1e-3)
    notes, hit = [], 0
    for lo, hi, ch in segs:
        sung = _solo_in(solo, lo, hi)
        floor = (max(sung) + 3) if sung else None
        pcs = set(ch.pcs()) | ({(ch.root + 2) % 12} if color and ch.quality in ("", "m", "maj7", "m7", "7") else set())
        best, best_c, above = None, 1e9, True
        for strict in (True, False):
            for p in range(v0.lo, v0.hi - 1):              # the very top note is too exposed to hold
                if p % 12 not in pcs or (strict and floor is not None and p < floor) or not _no_rub(p, sung):
                    continue
                if not strict and prev is not None and abs(p - prev) > 4:
                    continue                               # off the halo for a moment: by step, not a leap
                if not _ok_under(parts, ens, lo, hi, p):
                    continue
                c = _pref(p, ch, color) + (0.35 * abs(p - prev) if prev is not None else 0.0)
                if c < best_c:
                    best, best_c = p, c
            if best is not None:
                above = strict
                break
        if best is None:
            _fail(notes, lo, hi, parts)
            continue
        notes.append(PartNote(lo, hi - lo, best))
        prev, hit = best, hit + (1 if above else 0)
    return notes, hit / len(segs)


def _fail(notes, lo, hi, parts):
    # keep what the voicing gave the top voice for this chord (tucked under the solo)
    for n in parts[0]:
        s, e = max(lo, n.start), min(hi, n.start + n.dur)
        if e > s + 1e-6:
            notes.append(PartNote(s, e - s, n.midi))
    return None


def below(parts, sec: Section, chart, solo, ens: Ensemble):
    v0 = ens.voices[0]
    longs = [n for n in solo if sec.start <= n.start < sec.end and not n.rap and n.dur >= 1.0 - 1e-6]
    if len(longs) < 2:
        return None
    cuts = sorted({n.start for n in longs} | {lo for lo, _, _ in _segs(chart, sec.start, sec.end)} | {sec.start})
    cuts = [c for c in cuts if sec.start - 1e-6 <= c < sec.end - 1e-6] + [sec.end]
    notes, hit, ref, prev = [], 0, None, None
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 0.5 - 1e-6:
            continue
        ln = next((n for n in longs if n.start <= a + 1e-6 < n.start + n.dur), None)
        ref = ln.midi if ln is not None else ref
        ch = chord_at(chart, a)
        sung = _solo_in(solo, a, b)
        if ref is None or ch.is_none:
            continue
        best, best_c = None, 1e9
        for d, pen in ((3, 0.0), (4, 0.0), (8, 0.3), (9, 0.3), (5, 1.0)):        # 3rd, 6th, 4th below
            p = ref - d
            if p % 12 not in ch.pcs() or not v0.lo <= p <= v0.hi or not _no_rub(p, sung):
                continue
            if any(q < p for q in sung) and ln is not None:   # the lead stays on top while it sings here
                continue
            if not _ok_under(parts, ens, a, b, p):
                continue
            c = pen + (0.2 * abs(p - prev) if prev is not None else 0.0)
            if c < best_c:
                best, best_c = p, c
        if best is None:
            _fail(notes, a, b, parts)
            continue
        notes.append(PartNote(a, b - a, best))
        prev, hit = best, hit + 1
    total = sum(1 for a, b in zip(cuts, cuts[1:]) if b - a >= 0.5 - 1e-6)
    return (notes, hit / max(1, total)) if notes else None


def top_voice(parts: list[list[PartNote]], sections: list[Section], chart: list[ChordSeg],
              solo: list[Note], ens: Ensemble, level: str) -> list[tuple]:
    """Rewrite the top voice in sections marked top='halo'.  Returns extra dynamics
    (voice, beat, dynamic) for the score."""
    dyns = []
    color = level != "easy"
    for sec in sections:
        if sec.top != "halo":
            continue
        got = halo(parts, sec, chart, solo, ens, color)
        mode = "halo"
        if got is None or got[1] < 0.6:
            got2 = below(parts, sec, chart, solo, ens)
            if got2 is not None and got2[1] >= 0.6:
                got, mode = got2, "below"
        if got is None or got[1] < 0.6:
            sec.top = "pad"
            continue
        notes = _merge(got[0])
        first = True
        for n in notes:
            n.lyric = ("Oo" if mode == "halo" else sec.vowel) if first else None
            first = False
        parts[0] = _replace(parts[0], sec.start, sec.end, notes)
        sec.top = mode
        who = VOICE_WORD.get(ens.voices[0].name, ens.voices[0].name)
        if mode == "halo":
            words = f"{who} float a soft halo above the solo"
            dyns.append((0, sec.start, DYN[max(1, sec.dyn_idx - 1)]))
        else:
            words = f"{who} sing a 3rd/6th under the solo"
        sec.note = (sec.note + "; " if sec.note else "") + words
    return dyns
