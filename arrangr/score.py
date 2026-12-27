"""Write the arrangement as MusicXML with music21 (ensembles, key changes, triplets, hairpins)."""
from __future__ import annotations

from fractions import Fraction

from music21 import (articulations, clef, duration, dynamics, expressions, harmony, instrument,
                     key as m21key, metadata, meter, note, percussion, spanner, stream, tempo as m21tempo)

from .analysis import Chord, Key
from .arrange import Marks, PartNote, Section
from .ensemble import Ensemble
from .transcribe import ChordSeg, KeySeg, key_at

MAJOR_TONIC = ["C", "D-", "D", "E-", "E", "F", "F#", "G", "A-", "A", "B-", "B"]
MINOR_TONIC = ["C", "C#", "D", "E-", "E", "F", "F#", "G", "G#", "A", "B-", "B"]
LETTERS = "CDEFGAB"
LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
KINDS = {"": "major", "m": "minor", "7": "dominant-seventh", "m7": "minor-seventh",
         "maj7": "major-seventh", "dim": "diminished", "sus4": "suspended-fourth"}


class Speller:
    """Spell MIDI numbers the way the key signature expects (no D# in E-flat major)."""

    def __init__(self, k: Key):
        tonic = (MAJOR_TONIC if k.mode == "major" else MINOR_TONIC)[k.tonic]
        self.m21 = m21key.Key(tonic, k.mode)
        self.flat_side = self.m21.sharps < 0
        self.names: dict[int, str] = {}
        for p in self.m21.getScale(k.mode).getPitches(tonic + "4", tonic + "5")[:7]:
            self.names[p.pitchClass] = p.name
        if k.mode == "minor":                         # raised 6th and 7th
            for deg in (6, 7):
                p = self.m21.pitchFromDegree(deg).transpose("A1")    # D -> D#, never Eb
                self.names.setdefault(p.pitchClass, p.name)

    def name(self, pc: int) -> str:
        if pc in self.names:
            return self.names[pc]
        for letter in LETTERS:                        # chromatic: a plain natural if there is one
            if LETTER_PC[letter] == pc:
                return letter
        for letter in LETTERS:                        # else flats on the flat side, sharps otherwise
            base = LETTER_PC[letter]
            if not self.flat_side and (base + 1) % 12 == pc:
                return letter + "#"
            if self.flat_side and (base - 1) % 12 == pc:
                return letter + "-"
        return "C"

    def pitch(self, midi: int) -> str:
        nm = self.name(midi % 12)
        letter = nm[0]
        alter = nm.count("#") - nm.count("-")
        octave = (midi - (LETTER_PC[letter] + alter)) // 12 - 1
        return f"{nm}{octave}"

    def chord_symbol(self, ch: Chord) -> str:
        return self.name(ch.root) + ch.quality

    def key_name(self) -> str:
        return f"{self.m21.tonic.name.replace('-', 'b')} {self.m21.mode}"


class KeyMap:
    def __init__(self, keys: list[KeySeg]):
        self.keys = keys
        self._sp: dict = {}

    def at(self, beat: float) -> Speller:
        k = key_at(self.keys, beat)
        for seg in self.keys:                     # the pivot chord belongs to the key it leads into
            if seg.lead and seg.start - seg.lead - 1e-6 <= beat < seg.start - 1e-6:
                k = seg.key
        if k not in self._sp:
            self._sp[k] = Speller(k)
        return self._sp[k]


def make_chord_symbol(sp: Speller, ch: Chord) -> harmony.ChordSymbol:
    # built from root + kind: music21's text parser misreads flats ("Eb7" -> E7, "Eb" -> error)
    cs = harmony.ChordSymbol(root=sp.name(ch.root), kind=KINDS[ch.quality])
    cs.writeAsChord = False
    return cs


def _q(x: float) -> Fraction:
    """Exact offsets/durations: triplets are thirds of a beat."""
    return Fraction(x).limit_denominator(12)


def _tempo_words(bpm: float) -> str:
    if bpm < 66:
        return "Slowly"
    if bpm < 88:
        return "Gently"
    if bpm < 108:
        return "Moderately"
    if bpm < 132:
        return "Brightly"
    return "Fast"


def _clef(name: str):
    return {"treble": clef.TrebleClef(), "treble8vb": clef.Treble8vbClef(), "bass": clef.BassClef()}[name]


def write_musicxml(out_path: str, title: str, keys: list[KeySeg], beats_per_bar: int, bpm: float,
                   choir: list[list[PartNote]], solo: list[PartNote] | None, chart: list[ChordSeg],
                   sections: list[Section], solo_clef: str, style: str, ens: Ensemble,
                   marks: Marks, subtitle: str = "", solo_name: str = "Solo") -> str:
    """solo=None: no Solo staff (the top choir voice carries the tune); the tempo, chord symbols
    and rehearsal marks then go on the top choir staff."""
    km = KeyMap(keys)
    sc = stream.Score()
    sc.metadata = metadata.Metadata()
    sc.metadata.title = title
    who = f"{solo_name} + {ens.name}" if solo is not None else ens.name
    sc.metadata.composer = f"A cappella arrangement for {who} ({style}{', ' + subtitle if subtitle else ''})"

    specs = [(solo_name, solo_name, solo, solo_clef, None)] if solo is not None else []
    specs += [(v.name, v.abbr, choir[i], v.clef, i) for i, v in enumerate(ens.voices)]

    for name, abbr, notes, cl, vi in specs:
        header = vi is None or (solo is None and vi == 0)
        p = stream.Part()
        p.id = name.replace(" ", "")
        ins = instrument.Vocalist()
        ins.partName, ins.partAbbreviation = name, abbr
        p.insert(0, ins)
        p.partName, p.partAbbreviation = name, abbr
        p.insert(0, _clef(cl))
        for ks in keys:
            sp = km.at(ks.start)
            p.insert(_q(ks.start), m21key.Key(sp.m21.tonic.name, sp.m21.mode))
        p.insert(0, meter.TimeSignature(f"{beats_per_bar}/4"))
        if header:
            p.insert(0, m21tempo.MetronomeMark(text=_tempo_words(bpm), number=int(round(bpm)),
                                               referent=duration.Duration(1.0)))
            prev = None
            for seg in chart:
                if seg.chord.is_none or seg.chord == prev:
                    continue
                p.insert(_q(seg.start), make_chord_symbol(km.at(seg.start), seg.chord))
                prev = seg.chord
            last_title = None
            for s in sections:
                if s.texture != "rest" and s.title != last_title:
                    p.insert(_q(s.start), expressions.RehearsalMark(s.title))
                    last_title = s.title
                if s.note:
                    te = expressions.TextExpression(s.note)
                    te.style.fontStyle = "italic"
                    p.insert(_q(s.start), te)

        placed = []
        for pn in notes:
            if pn.dur <= 1e-6:
                continue
            ql = _q(pn.dur)
            if ql <= 0:
                continue
            if pn.midi is None:
                el = note.Rest(quarterLength=ql)
            else:
                el = note.Note(km.at(pn.start).pitch(pn.midi), quarterLength=ql)
                if pn.rap:
                    el.notehead = "x"                      # rapped: rhythm, not pitch
                if pn.lyric:
                    ly = note.Lyric(pn.lyric)
                    if pn.syllabic:
                        ly.syllabic = pn.syllabic
                    el.lyrics.append(ly)
                if pn.fermata:
                    el.expressions.append(expressions.Fermata())
                if pn.artic == "staccato":
                    el.articulations.append(articulations.Staccato())
                elif pn.artic == "accent":
                    el.articulations.append(articulations.Accent())
                placed.append((pn.start, el))
            p.insert(_q(pn.start), el)

        if vi is not None:
            # section dynamics, with this voice's own ones (a softer halo) taking their place
            own = {round(t, 4): d for v, t, d in marks.dyns if v == vi}
            plan = {round(s.start, 4): s.dynamic for s in sections if s.texture != "rest"}
            plan.update(own)
            last = None
            for t in sorted(plan):
                if plan[t] == last:
                    continue
                p.insert(_q(t), dynamics.Dynamic(plan[t]))
                last = plan[t]
            for v, t, text in marks.texts:
                if v is None or v == vi:
                    te = expressions.TextExpression(text)
                    te.style.fontStyle = "italic"
                    p.insert(_q(t), te)
            for v, a, b, kind in marks.hairpins:
                if v is not None and v != vi:
                    continue
                inside = [el for t, el in placed if a - 1e-6 <= t < b - 1e-6]
                if len(inside) == 1:                       # one held note: grow into the next attack
                    nxt = [el for t, el in placed if t >= b - 1e-6]
                    if nxt:
                        inside.append(nxt[0])
                if len(inside) >= 2:
                    sp_ = dynamics.Crescendo(inside[0], inside[-1]) if kind == "<" else \
                        dynamics.Diminuendo(inside[0], inside[-1])
                    p.insert(0, sp_)
            for v, a, b in marks.gliss:                    # risers: slide up into the next note
                if v != vi:
                    continue
                src = [el for t, el in placed if abs(t - a) < 1e-6]
                dst = [el for t, el in placed if abs(t - b) < 1e-6]
                if not dst:
                    dst = [el for t, el in placed if b - 1e-6 <= t < b + 1.01]
                if src and dst:
                    p.insert(0, spanner.Glissando(src[0], dst[0]))
        else:
            p.insert(0, dynamics.Dynamic("mf"))
        p.makeMeasures(inPlace=True)
        p.makeTies(inPlace=True)
        # show an accidental only where the key signature (and the bar so far) needs one
        for n in p.recurse().getElementsByClass(note.Note):
            if n.pitch.accidental is not None:
                n.pitch.accidental.displayStatus = None
        p.makeAccidentals(inPlace=True, cautionaryPitchClass=False, cautionaryNotImmediateRepeat=False,
                          overrideStatus=True)
        try:
            p.makeBeams(inPlace=True)
        except Exception:
            pass
        sc.insert(0, p)

    if marks.perc:
        total = max(n.start + n.dur for part in ([solo] if solo else []) + list(choir) for n in part)
        sc.insert(0, _perc_part(marks, beats_per_bar, total=total))
    sc.write("musicxml", fp=out_path)
    return out_path


# kick low, snare middle, hi-hat on top with x noteheads (standard drum-set placement)
PERC = {"kick": ("F4", "normal"), "snare": ("C5", "normal"), "hat": ("G5", "x"),
        "snap": ("C5", "x"), "clap": ("C5", "x")}


def _perc_part(marks: Marks, beats_per_bar: int, total: float):
    p = stream.Part()
    p.id = "Percussion"
    ins = instrument.Percussion()
    ins.partName = marks.perc_name
    ins.partAbbreviation = "Perc."
    p.insert(0, ins)
    p.partName, p.partAbbreviation = marks.perc_name, "Perc."
    p.insert(0, clef.PercussionClef())
    p.insert(0, meter.TimeSignature(f"{beats_per_bar}/4"))
    by_t: dict = {}
    for t, d, inst, label in marks.perc:
        by_t.setdefault(_q(t), []).append((d, inst, label))
    times = sorted(by_t)
    t = Fraction(0)
    legend = False
    for i, on in enumerate(times):
        if on > t:
            p.insert(t, note.Rest(quarterLength=on - t))
        nxt = times[i + 1] if i + 1 < len(times) else _q(total)
        d = min(nxt - on, _q(min(x[0] for x in by_t[on])))
        if d <= 0:
            continue
        hits = by_t[on]
        ups = []
        for _, inst, _ in sorted(set((0, h[1], h[2] or "") for h in hits)):
            u = note.Unpitched(displayName=PERC[inst][0])
            if PERC[inst][1] == "x":
                u.notehead = "x"
            ups.append(u)
        el = ups[0] if len(ups) == 1 else percussion.PercussionChord(ups)
        el.quarterLength = d
        label = next((h[2] for h in hits if h[2]), None)
        if label:
            el.lyric = label
        if not legend and marks.perc_name == "Vocal Percussion":
            te = expressions.TextExpression("VP: kick (low), snare (middle), hi-hat (x)")
            te.style.fontStyle = "italic"
            p.insert(on, te)
            legend = True
        p.insert(on, el)
        t = on + d
    if t < _q(total):
        p.insert(t, note.Rest(quarterLength=_q(total) - t))
    p.makeMeasures(inPlace=True)
    p.makeTies(inPlace=True)
    try:
        p.makeBeams(inPlace=True)
    except Exception:
        pass
    return p
