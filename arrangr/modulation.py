"""Key changes the group can actually tune.

A cappella has no piano to give the new key, so every modulation gets a pitch anchor:

* **Common tone:** one inner voice holds a note that belongs to the chord before the change and
  the chord after it (the old key's G becomes the new key's 3rd or 5th). If the two chords share
  no note, the voice moves by a half step instead, the smallest move there is to hear.
* **Bass walk (the arranger's own lift):** over the pivot chord the bass walks up the new key's
  scale, step by step, into the root of the final chorus's first chord (5-6-7-1 when that is the
  tonic), so the new key locks in before the chorus starts.
* **Distant changes** in the recording (a tritone, three or more steps around the circle of
  fifths) get a rehearsal note naming the anchor pitch.

Every change is checked against the voices next to it (no crossings, no parallels); if a change
would break the part-writing, that anchor is skipped.
"""
from __future__ import annotations

from .analysis import Chord
from .arrange import Marks, PartNote, Section, _at, _clean_around, _pitch_at, _replace, carries_tune
from .ensemble import Ensemble
from .score import Speller
from .transcribe import ChordSeg, Grid, KeySeg, chord_at

VOICE_WORD = {"Soprano": "sopranos", "Alto": "altos", "Tenor": "tenors", "Bass": "basses",
              "Soprano 1": "1st sopranos", "Soprano 2": "2nd sopranos", "Alto 1": "1st altos",
              "Alto 2": "2nd altos", "Tenor 1": "1st tenors", "Tenor 2": "2nd tenors",
              "Bass 1": "baritones", "Bass 2": "basses", "Baritone": "baritones"}


def fifths_distance(a: KeySeg, b: KeySeg) -> int:
    """Steps around the circle of fifths between two keys (relative minors count as their major)."""
    ta = a.key.tonic if a.key.mode == "major" else (a.key.tonic + 3) % 12
    tb = b.key.tonic if b.key.mode == "major" else (b.key.tonic + 3) % 12
    d = (tb - ta) * 7 % 12
    return min(d, 12 - d)


def _fits(parts, v, a, b, p, ens: Ensemble) -> bool:
    """Pitch p for voice v over [a, b): in range, no crossing, no too-wide gap."""
    vr = ens.voices[v]
    if not vr.lo <= p <= vr.hi:
        return False
    t = a
    while t < b - 1e-6:
        up = _pitch_at(parts[v - 1], t) if v > 0 else None
        dn = _pitch_at(parts[v + 1], t) if v < 3 else None
        if up is not None and (p > up or (v - 1 < 2 and up - p > ens.max_gap[v - 1])):
            return False
        if dn is not None and (p < dn or (v < 2 and p - dn > ens.max_gap[v])):
            return False
        t += 0.25
    return True


def _onsets(parts):
    return sorted({round(n.start * 12) / 12 for p in parts for n in p if n.midi is not None})


def _try(parts, v, new_part, check_notes) -> bool:
    """Swap in voice v's new part if no parallels appear around the changed notes."""
    old = parts[v]
    parts[v] = new_part
    ts = _onsets(parts)
    if all(_clean_around(parts, n, ts) for n in check_notes):
        return True
    parts[v] = old
    return False


def _hold(parts, v, a, b, midi, ens) -> PartNote | None:
    """Voice v sustains `midi` over [a, b), tied on from the note before when that is the same pitch."""
    if not _fits(parts, v, a, b, midi, ens):
        return None
    prev = _at(parts[v], a - 1e-3)
    if prev is not None and prev.midi == midi and abs(prev.start + prev.dur - a) < 1e-6:
        start, lyric = prev.start, prev.lyric               # one long note: no new syllable to sing
        a0 = prev.start
    else:
        first = next((n for n in parts[v] if a - 1e-6 <= n.start < b - 1e-6 and n.midi is not None), None)
        start, lyric, a0 = a, (first.lyric if first else None) or (prev.lyric if prev else None) or "Oo", a
    note = PartNote(start, b - start, midi, lyric)
    if _try(parts, v, _replace(parts[v], a0, b, [note]), [note]):
        return note
    return None


def _common_tone(parts, sections, ens, before: Chord, after: Chord, t_hold: float, t_change: float,
                 t_end: float, tune_voice0: bool):
    """Find an inner voice to carry a note from `before` through t_change.  Returns
    (voice, midi_before, midi_after, kind) or None.  kind: 'common' or 'halfstep'."""
    common = set(before.pcs()) & set(after.pcs())
    order = [2, 1] + ([] if tune_voice0 else [0])
    # 1) a voice already on a common tone just keeps it
    for v in order:
        n = _at(parts[v], t_hold - 1e-3) or _at(parts[v], t_hold)
        if n is None or n.midi is None or n.midi % 12 not in common:
            continue
        if _hold(parts, v, t_hold, t_end, n.midi, ens):
            return v, n.midi, n.midi, "common"
    # 2) a voice moves onto a common tone a step away, then holds it
    for v in order:
        n = _at(parts[v], t_hold - 1e-3) or _at(parts[v], t_hold)
        if n is None or n.midi is None:
            continue
        for p in sorted((p for p in range(n.midi - 2, n.midi + 3) if p % 12 in common and p != n.midi),
                        key=lambda p: abs(p - n.midi)):
            if _hold(parts, v, t_hold, t_end, p, ens):
                return v, p, p, "common"
    # 3) no shared note: the smallest move there is, a half step into the new chord
    for v in order:
        n = _at(parts[v], t_change - 1e-3)
        if n is None or n.midi is None:
            continue
        for p in (n.midi + 1, n.midi - 1):
            if p % 12 in after.pcs() and t_end > t_change and _hold(parts, v, t_change, t_end, p, ens):
                return v, n.midi, p, "halfstep"
    return None


def _scale(tonic: int, minor: bool) -> set[int]:
    steps = (0, 2, 3, 5, 7, 8, 11) if minor else (0, 2, 4, 5, 7, 9, 11)    # harmonic minor: raised 7th
    return {(tonic + x) % 12 for x in steps}


def _hold_into(parts, ens, a: float, L: float, pv: Chord, after: Chord, tune_voice0: bool):
    """A voice that sings a note of both the pivot chord and the new chord holds it across L."""
    common = set(pv.pcs()) & set(after.pcs())
    tries = []
    for v in [2, 1] + ([] if tune_voice0 else [0]):
        n = _at(parts[v], a)
        if n is None or n.midi is None:
            continue
        # the voice's own note if it is shared, else a shared note a step away
        for p in sorted((p for p in range(n.midi - 2, n.midi + 3) if p % 12 in common),
                        key=lambda p: abs(p - n.midi)):
            tries.append((abs(p - n.midi), v, p))
    for _, v, p in sorted(tries, key=lambda x: x[0]):
        nl = _at(parts[v], L)
        if nl is None or nl.midi is None or not _fits(parts, v, nl.start, nl.start + nl.dur, p, ens):
            continue
        backup = list(parts[v])
        held = _hold(parts, v, a, L, p, ens)
        if held is None:
            continue
        nl = _at(parts[v], L)
        if nl.midi != held.midi:
            land = PartNote(nl.start, nl.dur, held.midi, nl.lyric, nl.fermata, nl.artic, nl.syllabic)
            if not _try(parts, v, _replace(parts[v], nl.start, nl.start + nl.dur, [land]), [land]):
                parts[v] = backup
                continue
        return v, held.midi
    return None


def _bass_walk(parts, ens, a: float, L: float, tonic: int, root_pc: int, minor: bool, tune_voice0: bool):
    """Over the pivot chord [a, L), the bass walks up the new key's scale, step by step, into the
    root of the first new chord (5-6-7-1 when that chord is the tonic)."""
    v = 3
    at_L = _at(parts[v], L)
    ref = at_L.midi if at_L is not None and at_L.midi is not None else _pitch_at(parts[v], a - 1e-3)
    if ref is None:
        return None
    vr = ens.voices[v]
    sc = _scale(tonic, minor)
    for T in sorted((T for T in range(vr.lo + 4, vr.hi + 1) if T % 12 == root_pc), key=lambda T: abs(T - ref)):
        below = [p for p in range(T - 1, T - 8, -1) if p % 12 in sc][:3][::-1]      # three scale steps under T
        if len(below) < 3 or T - below[0] > 6:
            continue
        if L - a >= 3 - 1e-6:
            walk = [(L - 3, 1.0, below[0]), (L - 2, 1.0, below[1]), (L - 1, 1.0, below[2])]
        else:
            walk = [(L - 2, 0.5, below[0]), (L - 1.5, 0.5, below[1]), (L - 1, 1.0, below[2])]
        if any(not _fits(parts, v, s0, s0 + d, p, ens) for s0, d, p in walk):
            continue
        new = _replace(parts[v], walk[0][0], L, [PartNote(s0, d, p, "Dm") for s0, d, p in walk])
        if at_L is not None and at_L.midi is not None:
            if not _fits(parts, v, at_L.start, at_L.start + at_L.dur, T, ens):
                continue
            land = PartNote(at_L.start, at_L.dur, T, at_L.lyric, at_L.fermata, at_L.artic, at_L.syllabic)
            new = _replace(new, at_L.start, at_L.start + at_L.dur, [land])
        # a parallel with an inner voice is left to the proof-reader, which re-voices the inner
        # voice and never the bass line or the tune; parallels with the tune itself are not
        old_part = parts[v]
        parts[v] = new
        ts = _onsets(parts)
        son = [(t, tuple(_pitch_at(p, t) for p in parts)) for t in ts if a - 1.01 <= t <= L + 1.01]
        bad_tune = tune_voice0 and any(
            _pair_parallel(x, y, 0, 3) for (_, x), (_, y) in zip(son, son[1:]))
        if not bad_tune:
            return T
        parts[v] = old_part
    return None


def _pair_parallel(a, b, i, j) -> bool:
    if None in (a[i], a[j], b[i], b[j]):
        return False
    i1, i2 = (a[i] - a[j]) % 12, (b[i] - b[j]) % 12
    di, dj = b[i] - a[i], b[j] - a[j]
    return i1 == i2 and i1 in (0, 7) and di != 0 and dj != 0 and (di > 0) == (dj > 0)


def anchor_key_changes(parts: list[list[PartNote]], sections: list[Section], chart: list[ChordSeg],
                       keys: list[KeySeg], lift: dict | None, ens: Ensemble, grid: Grid,
                       solo_present: bool, marks: Marks) -> list[dict]:
    m = grid.beats_per_bar
    out = []
    names = [v.name for v in ens.voices]
    for i, k in enumerate(keys[1:], start=1):
        L = k.start
        sec = next((s for s in sections if abs(s.start - L) < 1e-6), None) or \
            next((s for s in sections if s.start - 1e-6 <= L < s.end - 1e-6), None)
        if sec is None or sec.texture == "rest":
            continue
        def tune_at(t):
            return not solo_present and any(s.start - 1e-6 <= t < s.end - 1e-6 and carries_tune(s) for s in sections)
        tune0 = tune_at(L - 1e-3) or tune_at(L)
        sp_new, prev = Speller(k.key), keys[i - 1]
        new_name = sp_new.key_name()
        added = lift is not None and abs(lift["beat"] - L) < 1e-6
        info = {"bar": int(L // m) + 1, "to": new_name, "added": added, "anchor": None, "bass_walk": False}
        if added:
            a = L - (2 if m == 4 else m)                        # the pivot chord's window
            tune_a = tune_at(a) or tune_at(L)
            before = chord_at(chart, a - 1e-3)
            pv = chord_at(chart, a)
            after = chord_at(chart, L)
            # hold over the pivot chord: common to the chord before it and the pivot itself
            got = _common_tone(parts, sections, ens, before, pv, a, a, L, tune_a) \
                if _at(parts[1], a - 1e-3) is not None and (_at(parts[1], a - 1e-3).midi is not None or
                                                            _pitch_at(parts[2], a - 1e-3) is not None) else None
            if got is None or got[3] != "common":
                # nothing sounding to carry in (a breakdown), or only a half step: hold the note
                # the pivot chord shares with the new key's first chord instead
                into = _hold_into(parts, ens, a, L, pv, after, tune_a)
                if into is not None:
                    got = (into[0], into[1], into[1], "into")
            walked = None
            if not after.is_none and after.root in _scale(k.key.tonic, k.key.mode == "minor"):
                walked = _bass_walk(parts, ens, a, L, k.key.tonic, after.root, k.key.mode == "minor", tune_a)
            words = []
            if got:
                v, p0, p1, kind = got
                nm = Speller(prev.key).name(p0 % 12).replace("-", "b")
                who = VOICE_WORD.get(names[v], names[v])
                if kind == "common":
                    marks.texts.append((v, a, f"hold {nm}"))
                    words.append(f"{who} hold {nm} through the pivot chord")
                elif kind == "into":
                    nm = Speller(k.key).name(p0 % 12).replace("-", "b")
                    marks.texts.append((v, a, f"hold {nm}"))
                    words.append(f"{who} hold {nm} from the pivot chord into the new key")
                else:
                    n1 = Speller(k.key).name(p1 % 12).replace("-", "b")
                    marks.texts.append((v, a, f"{nm} to {n1}"))
                    words.append(f"{who} move a half step, {nm} to {n1}, onto the pivot chord")
                info["anchor"] = {"voice": names[v], "note": nm, "kind": kind}
            if walked is not None:
                root = sp_new.name(after.root).replace("-", "b")
                marks.texts.append((3, a, f"walk up to {root}"))
                words.append(f"{VOICE_WORD.get(names[3], names[3])} walk up into {root}")
                info["bass_walk"] = True
            if words:
                sec.note = (sec.note + "; " if sec.note else "") + ", ".join(words)
                marks.candy.append((a, "key-change anchor: " + ", ".join(words)))
        else:
            # a modulation in the recording: carry one note across the seam
            before, after = chord_at(chart, L - 1e-3), chord_at(chart, L)
            if before.is_none or after.is_none:
                continue
            first = next((n for n in parts[2] if n.start >= L - 1e-6 and n.midi is not None), None)
            t_end = min(L + m, sec.end, (first.start + first.dur) if first else L + m)
            got = _common_tone(parts, sections, ens, before, after, L - 1, L, t_end, tune0)
            dist = fifths_distance(prev, k)
            far = dist >= 3
            if got:
                v, p0, p1, kind = got
                n0 = Speller(prev.key).name(p0 % 12).replace("-", "b")
                n1 = sp_new.name(p1 % 12).replace("-", "b")
                txt = f"hold {n0}" if kind == "common" else f"{n0} up to {n1}" if p1 > p0 else f"{n0} down to {n1}"
                marks.texts.append((v, L - 1 if kind == "common" else L, txt))
                who = VOICE_WORD.get(names[v], names[v])
                desc = (f"{who} hold {n0} into {new_name}" if kind == "common" else
                        f"{who} move a half step ({n0} to {n1}) into {new_name}")
                info["anchor"] = {"voice": names[v], "note": n0, "kind": kind}
                marks.candy.append((L, "key-change anchor: " + desc))
                if far:
                    sec.note = (sec.note + "; " if sec.note else "") + \
                        f"distant key change to {new_name}: find it from the {who}' {n0 if kind == 'common' else n1}"
            elif far:
                sec.note = (sec.note + "; " if sec.note else "") + \
                    f"distant key change to {new_name}: give the new pitch before this section"
            info["distance"] = dist
        out.append(info)
    return out
