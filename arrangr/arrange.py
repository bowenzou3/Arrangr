"""
The a cappella arranger.

There is no band, so the four choir parts are the band: the lowest voice sings a real bass
line ("Dm") wherever the recording has a rhythmic low end, the upper voices copy the band's
comping rhythm ("Doo", "Bah"), sustain pads ("Oo"), hum, or join the tune in the chorus.

What happens where depends on the situation:
  * genre (hip-hop / pop / rock / R&B / Latin / country / EDM), the song's feel (band, ballad,
    unplugged, waltz) and section role (PROFILES)
  * how loud each section is in the recording (dynamics move up or down a step)
  * whether the band plays straight or in triplets (doo-wop triplets in a 12/8 ballad)
  * whether the recording has drums (bass line rhythmic or sustained)
  * the chosen level (easy / medium / advanced): how much colour and ear candy

Part-writing (dynamic programming over every SATB/SSAA/TTBB voicing):
  ranges and spacing per ensemble, doubling, inversions, smooth and contrary/oblique motion,
  no parallel 5ths/8ves, leading-tone and chord-7th resolution, add9 / m7 colour tones kept
  in the middle voices and never a half step from the melody, and "inherent dynamics":
  loud sections sit higher in each voice's range, soft ones lower.

Ear candy (each one checks the music before it fires, and is logged):
  pickup fills into choruses (16ths or eighths; triplets only where the band swings), echoes of the soloist's phrase endings, bell-chord
  entrances, a breakdown before the final chorus, 4-3 suspensions, an add9 final chord,
  moving inner voices, swells, bass walk-ups, staccato / accents in grooves.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .analysis import Chord, Key
from .ensemble import Ensemble
from .genres import Style
from .structure import Part
from .transcribe import ChordSeg, Grid, KeySeg, Note, chord_at, key_at

DYN = ["pp", "p", "mp", "mf", "f", "ff"]

# role -> (texture, dynamic, syllable).  Syllables imitate instruments:
#   pads "Oo / Ah / Mm", synth plucks "Dn", brass-ish hits "Bah", snare stabs "Ka" (bass: Bm/Dm/Dn/Du)
PROFILES = {
    "pop": {
        "intro": ("pad", "mp", "Oo"), "verse1": ("pad", "mp", "Oo"), "verse": ("groove", "mf", "Dn"),
        "prechorus": ("swell", "mf", "Ah"), "chorus1": ("popchorus", "f", "Ah"), "chorus": ("popchorus", "f", "Ah"),
        "final": ("popchorus", "ff", "Ah"), "bridge": ("pad", "mp", "Oo"), "interlude": ("groove", "mf", "Dn"),
        "outro": ("pad", "p", "Oo")},
    # rap verses: low hums over a heavy "808" bass; the hook is the chorus
    "hiphop": {
        "intro": ("hum", "mp", "Mm"), "verse1": ("hum", "mp", "Mm"), "verse": ("groove", "mf", "Dn"),
        "prechorus": ("swell", "mf", "Ah"), "chorus1": ("popchorus", "f", "Oh"), "chorus": ("popchorus", "f", "Oh"),
        "final": ("popchorus", "ff", "Oh"), "bridge": ("hum", "mp", "Mm"), "interlude": ("groove", "mf", "Dn"),
        "outro": ("hum", "p", "Mm")},
    # driving guitar chugs ("Dah"), big open choruses, plain triads (no colour tones)
    "rock": {
        "intro": ("groove", "mf", "Dah"), "verse1": ("groove", "mf", "Dah"), "verse": ("groove", "mf", "Dah"),
        "prechorus": ("swell", "f", "Ah"), "chorus1": ("melody", "f", "Ah"), "chorus": ("melody", "f", "Ah"),
        "final": ("melody", "ff", "Ah"), "bridge": ("pad", "mf", "Ah"), "interlude": ("groove", "f", "Dah"),
        "outro": ("groove", "f", "Dah")},
    # warm pads with colour tones, "Doo" grooves, hums
    "rnb": {
        "intro": ("hum", "p", "Mm"), "verse1": ("pad", "mp", "Oo"), "verse": ("groove", "mp", "Doo"),
        "prechorus": ("swell", "mp", "Oo"), "chorus1": ("melody", "mf", "Ah"), "chorus": ("melody", "f", "Ah"),
        "final": ("melody", "f", "Ah"), "bridge": ("hum", "mp", "Mm"), "interlude": ("pad", "mp", "Oo"),
        "outro": ("hum", "p", "Mm")},
    # syncopated "Pa" stabs on the band's pattern; dembow stabs in the chorus
    "latin": {
        "intro": ("groove", "mf", "Pa"), "verse1": ("groove", "mp", "Pa"), "verse": ("groove", "mf", "Pa"),
        "prechorus": ("swell", "mf", "Ah"), "chorus1": ("popchorus", "f", "Ah"), "chorus": ("popchorus", "f", "Ah"),
        "final": ("popchorus", "ff", "Ah"), "bridge": ("pad", "mp", "Oo"), "interlude": ("groove", "f", "Pa"),
        "outro": ("groove", "mf", "Pa")},
    # boom-chick: bass on 1 and 3 (root / fifth), chords on 2 and 4
    "country": {
        "intro": ("pad", "mp", "Oo"), "verse1": ("boomchick", "mp", "Dah"), "verse": ("boomchick", "mf", "Dah"),
        "prechorus": ("pad", "mf", "Ah"), "chorus1": ("melody", "f", "Ah"), "chorus": ("melody", "f", "Ah"),
        "final": ("melody", "ff", "Ah"), "bridge": ("pad", "mp", "Oo"), "interlude": ("boomchick", "mf", "Dah"),
        "outro": ("pad", "p", "Oo")},
    # synth plucks ("Dt"), build-ups that swell, four-on-the-floor drops
    "edm": {
        "intro": ("pad", "mp", "Oo"), "verse1": ("groove", "mp", "Dt"), "verse": ("groove", "mf", "Dt"),
        "prechorus": ("swell", "mf", "Ah"), "chorus1": ("popchorus", "f", "Ah"), "chorus": ("popchorus", "f", "Ah"),
        "final": ("popchorus", "ff", "Ah"), "bridge": ("pad", "mp", "Oo"), "interlude": ("groove", "f", "Dt"),
        "outro": ("pad", "p", "Oo")},
    # no drums, slow (any genre)
    "ballad": {
        "intro": ("pad", "p", "Oo"), "verse1": ("hum", "p", "Mm"), "verse": ("pad", "mp", "Oo"),
        "prechorus": ("swell", "mp", "Ah"), "chorus1": ("melody", "mf", "Ah"), "chorus": ("melody", "f", "Ah"),
        "final": ("melody", "f", "Ah"), "bridge": ("hum", "mp", "Mm"), "interlude": ("pad", "mp", "Oo"),
        "outro": ("hum", "p", "Mm")},
    # no drums, moving (strummed guitar / piano)
    "acoustic": {
        "intro": ("hum", "p", "Mm"), "verse1": ("hum", "p", "Mm"), "verse": ("pad", "mp", "Oo"),
        "prechorus": ("swell", "mf", "Oo"), "chorus1": ("melody", "mf", "Ah"), "chorus": ("melody", "mf", "Ah"),
        "final": ("melody", "f", "Ah"), "bridge": ("hum", "mp", "Mm"), "interlude": ("pad", "mp", "Oo"),
        "outro": ("hum", "p", "Mm")},
    # 3/4
    "waltz": {
        "intro": ("waltz", "p", "Loo"), "verse1": ("pad", "mp", "Oo"), "verse": ("waltz", "mp", "Loo"),
        "prechorus": ("pad", "mf", "Ah"), "chorus1": ("melody", "mf", "Ah"), "chorus": ("melody", "f", "Ah"),
        "final": ("melody", "f", "Ah"), "bridge": ("pad", "mp", "Oo"), "interlude": ("waltz", "mp", "Loo"),
        "outro": ("pad", "p", "Oo")},
}
# texture a long section moves to for its second 8 bars ("change the texture every eight bars")
NEXT_TEXTURE = {"hum": ("pad", "Oo"), "pad": ("groove", "Dn"), "groove": ("pulse", "Ah")}

LEVELS = {
    "easy": dict(color=False, triplets=False, hairpins=False, bass_walk=False, echo_max=0, candy=set()),
    "medium": dict(color=True, triplets=True, hairpins=True, bass_walk=True, echo_max=1,
                   candy={"fill", "echo", "bell", "breakdown", "suspension", "final9", "swell", "articulation",
                          "riser", "stoptime", "body_perc", "texture8"}),
    "advanced": dict(color=True, triplets=True, hairpins=True, bass_walk=True, echo_max=2,
                     candy={"fill", "fill_all", "echo", "bell", "bell_final", "breakdown", "suspension",
                            "cadence_sus", "final9", "swell", "articulation", "neighbor", "riser", "stoptime",
                            "body_perc", "texture8"}),
}
SHORT = {"Doo", "Bah", "Dah", "Loo", "Dm", "Bm", "Dn", "Du", "Ka", "Dt", "Pa", "Bum", "Dum", "Chk", "Bap", "Dat",
         "Di", "ga", "Du", "Zzz"}
# Syllables imitate the instrument's envelope (attack, sustain, cutoff):
#   bass   Bum (punchy electric downbeat) / Dm, Dum (steady, round) / Dn (syncopated staccato) /
#          Doo (sustained, legato roots)
#   inner  Chk (strummed chick) / Bap (brass stab) / Dn (pluck) / Doo (rounder comping) /
#          Di-ga (fast 16ths: alternating tongue positions) / Zzz (buzzing synth build)
#   pads   Oo / Oh (verses), Ah (choruses; darker "Oh" in low voices), Mm (intros, outros)
RHYTHMIC = ("groove", "waltz", "pulse", "popchorus", "boomchick")
TUNE_TEXTURES = ("melody", "popchorus")
TEXTURE_WORDS = {"pad": "sustained chords", "hum": "hum (lower voices)", "pulse": "rhythmic chords",
                 "groove": "band's rhythm", "waltz": "oom-pah-pah", "melody": "sings the tune",
                 "popchorus": "tune + backbeat stabs", "swell": "side-chain swells", "rest": "tacet",
                 "boomchick": "boom-chick (bass 1 & 3, chords 2 & 4)"}


@dataclass
class Section:
    index: int
    start: float
    end: float
    role: str
    title: str
    texture: str
    dynamic: str
    vowel: str
    sung: bool
    final: bool = False
    line: list = field(default_factory=list)        # tune the top voice carries
    hits: list = field(default_factory=list)        # upper-voice rhythm inside a bar (beats)
    spice: list = field(default_factory=list)       # occasional variation of `hits` (e.g. one triplet)
    spice_every: int = 0                            # use `spice` on every n-th bar (0 = never)
    bass_hits: list = field(default_factory=list)   # bass rhythm inside a bar
    bass_mode: str = "sustain"                       # sustain | groove
    feel: str = "straight"
    color: bool = False
    note: str = ""
    number: int = 1
    vp: bool = False                                 # vocal percussion plays here
    tune_top: bool = False                           # no soloist: the top voice sings the tune here
    genre: str = "pop"
    chord_sus: float = 0.5                           # the band's chords: 0 = stabs/plucks .. 1 = pads
    bass_sus: float = 0.5                            # the bass: 0 = punchy/short .. 1 = held
    cap: float | None = None                         # longest a rhythmic upper note may ring (beats)
    stabs: tuple = (1.0, 3.0)                        # popchorus: where the middle voices play "snare"
    top: str = ""                                    # with a soloist: halo | below | stabs | double | pad

    @property
    def dyn_idx(self) -> int:
        return DYN.index(self.dynamic)

    def hits_for_bar(self, k: int) -> list:
        return self.spice if (self.spice_every and self.spice and (k + 1) % self.spice_every == 0) else self.hits


def carries_tune(sec) -> bool:
    """Does the top choir voice sing the song's tune in this section?"""
    return bool(sec.line) and (sec.texture in TUNE_TEXTURES or sec.tune_top)


@dataclass
class Event:
    start: float
    end: float
    chord: Chord
    section: int
    texture: str
    key: Key
    mask: tuple = (True, True, True, True)
    s_fixed: int | None = None
    s_floor: int | None = None       # lowest tune note during the event: voice 2 must stay below it
    solo_low: int | None = None      # lowest solo note during the event: keep inner voices under it
    color: bool = False
    dyn_idx: int = 3
    pitches: tuple | None = None


@dataclass
class PartNote:
    start: float
    dur: float
    midi: int | None                 # None = rest
    lyric: str | None = None
    fermata: bool = False
    artic: str | None = None         # staccato | accent
    syllabic: str | None = None      # lyrics: single | begin | middle | end
    rap: bool = False                # rhythm only (x notehead)


@dataclass
class Marks:
    hairpins: list = field(default_factory=list)     # (voice or None, start, end, '<' | '>')
    texts: list = field(default_factory=list)        # (voice or None, beat, text)
    candy: list = field(default_factory=list)        # (beat, description) for the summary
    perc: list = field(default_factory=list)         # (beat, dur, instrument, label) percussion staff
    gliss: list = field(default_factory=list)        # (voice, from_beat, to_beat) glissando
    dyns: list = field(default_factory=list)         # (voice or None, beat, dynamic) extra dynamics
    perc_name: str = "Vocal Percussion"


# =============================================================================
# Section planning
# =============================================================================
def role_key(p: Part) -> str:
    if p.role == "verse":
        return "verse1" if p.number <= 1 else "verse"
    if p.role == "chorus":
        return "final" if p.final else ("chorus1" if p.number <= 1 else "chorus")
    return p.role


def _shift_dyn(d: str, k: int) -> str:
    return DYN[int(np.clip(DYN.index(d) + k, 1, len(DYN) - 1))]


def plan_sections(parts: list[Part], style: Style, level: str, grid: Grid, solo: list[Note],
                  inst: list[Note], hooks: dict, vp: bool = False, tune_top: bool = False,
                  solo_present: bool = False) -> list[Section]:
    """hooks: feel(a,b) -> 'straight'|'triplet', hits(a,b,source,feel) -> [beats],
              drums(a,b) -> bool
    tune_top: there is no soloist, so the top voice carries the tune in every sung section."""
    m = grid.beats_per_bar
    cfg = LEVELS[level]
    prof = PROFILES[style.profile]
    sung_e = [p.energy for p in parts if p.sung]
    e_mu, e_sd = (np.mean(sung_e), np.std(sung_e) + 1.0) if sung_e else (0.0, 1.0)
    out: list[Section] = []
    for p in parts:
        a, b = p.beats(m)
        tex, dyn, vowel = prof[role_key(p)]
        feel = hooks["feel"](p.start_bar, p.end_bar) if cfg["triplets"] else "straight"
        line: list[Note] = []
        note = ""
        if not p.sung:              # a cappella: the group sings the band's hook where nobody sings
            li = [n for n in inst if a <= n.start < b]
            if sum(n.dur for n in li) >= 0.4 * (b - a):
                tex, line, vowel = "melody", li, ("Doo" if style.punchy else "Oo")
                note = "choir sings the instrumental hook"
        if tex in TUNE_TEXTURES and not line:
            line = [n for n in solo if a <= n.start < b]
            if sum(n.dur for n in line) < 0.25 * (b - a):
                tex = "pad"
        if tex == "popchorus" and (vp or level == "easy" or m != 4):
            tex = "melody"          # with a beatboxer (or for beginners) the voices don't play snare
        if tex == "waltz" and m != 3:
            tex = "groove"
        if tex == "boomchick" and m != 4:
            tex = "waltz" if m == 3 else "groove"
        if m == 3 and tex in ("groove", "pulse"):
            tex = "waltz"
        if tex == "swell" and level == "easy":
            tex = "pad"
        if style.doowop and feel == "triplet" and role_key(p) == "verse" and level != "easy":
            tex, vowel = "groove", "Doo"
            note = "doo-wop backing (the band plays in triplets)"
        top = ""
        if solo_present and tex in TUNE_TEXTURES and line and not note:
            # the soloist owns the tune: the top voice doubles it only on the biggest hook (the
            # final chorus); elsewhere it floats a halo above, harmonizes below, or joins the stabs
            if p.final and level != "easy":
                top = "double"
                note = "top voice doubles the solo: the big final hook"
            else:
                line = []
                if tex == "popchorus":
                    top = "stabs"
                else:
                    tex, top = "pad", "halo"
        if p.sung and sung_e:       # loudness of this section in the recording nudges the dynamic
            z = (p.energy - e_mu) / e_sd
            dyn = _shift_dyn(dyn, 1 if z > 1.0 else -1 if z < -1.2 else 0)
        drums = hooks["drums"](p.start_bar, p.end_bar)
        if getattr(p, "rap", False):            # nobody can sing a rapped line: groove under the rapper
            line = []
            if tex in TUNE_TEXTURES or tex == "swell":
                tex, vowel = ("groove", "Dn") if drums else ("hum", "Mm")
            prev_p = parts[parts.index(p) - 1] if parts.index(p) > 0 else None
            note = "" if (prev_p is not None and getattr(prev_p, "rap", False)) else "rap verse: the group backs the rapper"
        if tune_top and p.sung and not line and not getattr(p, "rap", False):
            line = [n for n in solo if a <= n.start < b]
            if tex == "hum" and line:
                tex, vowel = "pad", "Oo"         # the top voice sings, so the others can't just hum

        # "change the texture every eight bars": a long section moves on halfway
        halves = [(a, b, tex, vowel, dyn, note)]
        if ("texture8" in cfg["candy"] and p.bars >= 16 and p.role == "verse" and tex in NEXT_TEXTURE):
            mid = a + 8 * m
            t2, v2 = NEXT_TEXTURE[tex]
            halves = [(a, mid, tex, vowel, dyn, note), (mid, b, t2, v2, _shift_dyn(dyn, 1), "texture builds")]
        for (ha, hb, htex, hv, hdyn, hnote) in halves:
            sec = Section(len(out), ha, hb, p.role, p.title(), htex, hdyn, hv, p.sung, p.final,
                          [n for n in line if ha <= n.start < hb], feel=feel, note=hnote, number=p.number)
            sb0, sb1 = int(ha // m), int(hb // m)
            if htex == "groove":
                if feel == "triplet":
                    # straight backbeat, with ONE triplet now and then for spice (not triplets everywhere)
                    sec.hits = [0, 1, 2, 3] if m == 4 else [0, 1, 2]
                    sec.spice = [0, 1, 2, 3, 3 + 1 / 3, 3 + 2 / 3] if m == 4 else [0, 1, 2, 2 + 1 / 3, 2 + 2 / 3]
                    sec.spice_every = 2 if level == "advanced" else 4
                else:
                    sec.hits = hooks["hits"](sb0, sb1, "comp", "straight")
                if level == "easy":
                    sec.hits = [h for h in sec.hits if abs(h - round(h)) < 1e-6][:2] or [0.0]
                    sec.spice_every = 0
            if htex in ("groove", "pulse", "popchorus", "boomchick") or (drums and htex in TUNE_TEXTURES + ("pad",)
                                                                          and style.band_bass):
                sec.bass_mode = "groove"
                sec.bass_hits = hooks["hits"](sb0, sb1, "low", "straight")
                if htex == "popchorus" and style.genre != "hiphop":
                    sec.bass_hits = [0.0, 1.0, 2.0, 3.0]          # four on the floor: bass = kick drum
                if level == "easy":
                    sec.bass_hits = [0.0, m / 2] if m == 4 else [0.0]
            sec.stabs = style.stab_beats
            if htex == "swell":
                sec.bass_mode = "sustain"                           # long resonant bass under the swells
            sec.genre = style.genre
            if "envelope" in hooks:
                sec.chord_sus, sec.bass_sus = hooks["envelope"](sb0, sb1)
            _envelope_syllables(sec, style)
            sec.color = cfg["color"] and htex in ("pad", "hum", "melody", "pulse", "swell") and style.color
            sec.vp = vp and drums and htex not in ("hum",)
            sec.tune_top = tune_top and bool(sec.line) and htex not in TUNE_TEXTURES
            sec.top = top if htex in TUNE_TEXTURES + ("pad",) else ""
            out.append(sec)
    return out


def _envelope_syllables(sec: Section, style: Style) -> None:
    """Pick the upper voices' syllable and note length from the band's envelope in this section."""
    cs = sec.chord_sus
    loud = sec.dyn_idx >= DYN.index("f")
    if sec.texture == "boomchick":
        sec.vowel, sec.cap = "Chk", 0.5                    # the guitar's chick on 2 and 4
    elif sec.texture == "swell" and style.genre in ("edm", "hiphop"):
        sec.vowel = "Zzz"                                  # buzzing synth build
    elif sec.texture in ("groove", "pulse") and sec.vowel not in ("Pa", "Dah", "Loo"):
        if cs < 0.3:                                       # stabs and plucks: instant cutoff
            sec.vowel, sec.cap = ("Bap", 0.5) if loud else ("Dn", 0.5)
        elif cs < 0.6:                                     # a rounder comping instrument
            sec.vowel, sec.cap = "Doo", 1.0
        else:                                              # sustained keys / pads: let it ring
            sec.vowel, sec.cap = "Doo", 2.0
    elif sec.texture in ("groove", "pulse"):
        sec.cap = 0.5 if cs < 0.3 else 1.0


# =============================================================================
# Key lift: the arranger's "final chorus up a step"
# =============================================================================
def apply_key_lift(sections: list[Section], chart: list[ChordSeg], solo: list[Note], inst: list[Note],
                   keys: list[KeySeg], grid: Grid, style: Style, mode: str, solo_ceiling: int,
                   tune_range: tuple[int, int] | None = None, why: dict | None = None):
    why = why if why is not None else {}
    if mode == "off":
        why["reason"] = "turned off"
        return None
    final = next((s for s in sections if s.role == "chorus" and s.final), None)
    n_ch = len({s.title for s in sections if s.role == "chorus"})
    if final is None or n_ch < 2 or final.start < 8 * grid.beats_per_bar:
        why["reason"] = "no repeated chorus to lift into"
        return None
    if mode == "auto":
        # one well-earned lift, or none: a modulation only pays off if the song hasn't already
        # spent it, and every extra one is another new key the group must find with no piano
        if not style.lift:
            why["reason"] = "not idiomatic for this genre"
            return None
        first_chorus = min(s.start for s in sections if s.role == "chorus")
        if any(k.start > first_chorus for k in keys[1:]):      # the song already modulates late on
            why["reason"] = "the recording already changes key; one lift is enough"
            return None
        if len(keys) >= 3:                                    # two changes already: cap reached
            why["reason"] = "the recording already changes key twice"
            return None
    L = final.start
    later = [n.midi for n in solo if n.start >= L]
    amount = None
    for a in ([int(mode)] if mode in ("1", "2") else [2, 1]):
        if mode in ("1", "2") or not later:
            amount = a
            break
        ps = sorted(p + a for p in later)
        med = ps[len(ps) // 2]
        if tune_range is None:
            # the soloist: the peak must fit, and the line must not *live* up there (tired by the end)
            if ps[-1] <= solo_ceiling and med <= solo_ceiling - 7:
                amount = a
                break
        else:
            # no soloist: the top voice sings the tune, in whatever octave suits it best
            lo, hi = tune_range
            if any(all(lo <= p + k <= hi for p in ps) and med + k <= hi - 5 for k in (-24, -12, 0, 12, 24)):
                amount = a
                break
    if amount is None:
        why["reason"] = ("the final chorus already sits high for the soloist; a lift would tire them"
                         if tune_range is None else "the tune would sit too high for the top voice")
        return None
    new_chart: list[ChordSeg] = []
    for s in chart:
        up = Chord((s.chord.root + amount) % 12, s.chord.quality) if not s.chord.is_none else s.chord
        if s.end <= L:
            new_chart.append(s)
        elif s.start >= L:
            new_chart.append(ChordSeg(s.start, s.end, up))
        else:
            new_chart.append(ChordSeg(s.start, L, s.chord))
            new_chart.append(ChordSeg(L, s.end, up))
    for n in solo + inst:                   # section lines share these Note objects
        if n.start >= L:
            n.midi += amount
    old_key = key_at(keys, L)
    new_key = Key((old_key.tonic + amount) % 12, old_key.mode)
    later_keys = [KeySeg(k.start, Key((k.key.tonic + amount) % 12, k.key.mode)) for k in keys if k.start > L]
    piv = 2 if grid.beats_per_bar == 4 else grid.beats_per_bar
    keys[:] = [k for k in keys if k.start < L] + [KeySeg(L, new_key, lifted=True, lead=piv)] + later_keys
    pv = Chord((new_key.tonic + 7) % 12, "7")
    cut = [s for s in new_chart if s.end <= L - piv or s.start >= L]
    cut += [ChordSeg(s.start, L - piv, s.chord) for s in new_chart if s.start < L - piv < s.end]
    cut.append(ChordSeg(L - piv, L, pv))
    chart[:] = sorted(cut, key=lambda s: s.start)
    final.note = "key change: up a " + ("whole step" if amount == 2 else "half step")
    return {"bar": int(L // grid.beats_per_bar) + 1, "semitones": amount, "from": old_key, "to": new_key,
            "pivot": pv, "beat": L}


# =============================================================================
# Events
# =============================================================================
def _clip_chart(chart, a, b):
    for s in chart:
        lo, hi = max(a, s.start), min(b, s.end)
        if hi > lo and not s.chord.is_none:
            yield lo, hi, s.chord


def top_octave(line: list[Note], ens: Ensemble) -> int:
    v = ens.voices[0]
    best, best_score = 0, -1e9
    for k in (-24, -12, 0, 12, 24):
        ps = np.array([n.midi + k for n in line])
        score = np.mean((ps >= v.lo) & (ps <= v.hi)) - 0.01 * abs(np.median(ps) - ens.center(0))
        if score > best_score:
            best, best_score = k, score
    return best


def _r(x: float) -> float:
    return round(x * 12) / 12


def build_events(sections: list[Section], chart: list[ChordSeg], keys: list[KeySeg], grid: Grid,
                 ens: Ensemble, solo: list[Note]) -> list[Event]:
    m = grid.beats_per_bar
    events: list[Event] = []
    for sec in sections:
        if sec.texture == "rest":
            continue
        segs = list(_clip_chart(chart, sec.start, sec.end))
        if not segs:
            continue
        starts = {_r(lo) for lo, _, _ in segs}
        bars = np.arange(sec.start, sec.end, m)
        upper: set = set()
        bass: set = set()
        if sec.texture in ("pad", "hum"):
            upper |= starts
        elif sec.texture == "swell":                  # a fresh swell every bar
            upper |= starts | {_r(b0) for b0 in bars}
        elif sec.texture == "pulse":
            half = 2 if m == 4 else m
            upper |= starts | {_r(t) for t in np.arange(sec.start, sec.end, half)}
        elif sec.texture == "groove":
            upper |= starts | {_r(b0 + h) for k, b0 in enumerate(bars) for h in sec.hits_for_bar(k)}
        elif sec.texture == "waltz":
            upper |= {_r(b0 + j) for b0 in bars for j in range(1, m)}
            bass |= {_r(b0) for b0 in bars} | starts
        elif sec.texture == "popchorus":              # middle voices = the snare: stabs on 2 and 4
            upper |= {_r(b0 + j) for b0 in bars for j in sec.stabs if j < m}
        elif sec.texture == "boomchick":              # bass on 1 and 3, chords on 2 and 4
            upper |= {_r(b0 + j) for b0 in bars for j in (1, 3)}
            bass |= {_r(b0 + j) for b0 in bars for j in (0, 2)} | starts
        else:  # melody
            shift = top_octave(sec.line, ens) if sec.line else 0
            upper |= starts
            for n in sec.line:
                ch = chord_at(chart, n.start)
                if n.dur >= 1.0 and ((n.midi + shift) % 12) in ch.pcs():
                    upper.add(_r(n.start))
        if sec.tune_top and sec.line:                  # no soloist: re-voice under the tune's long notes
            shift = top_octave(sec.line, ens)
            for n in sec.line:
                if n.dur >= 1.0 and ((n.midi + shift) % 12) in chord_at(chart, n.start).pcs():
                    upper.add(_r(n.start))
        if sec.texture not in ("waltz", "boomchick"):
            if sec.bass_mode == "groove":
                bass |= starts | {_r(b0 + h) for b0 in bars for h in sec.bass_hits}
            else:
                bass |= upper
        times = sorted(t for t in upper | bass if sec.start <= t < sec.end)
        up_sorted = sorted(t for t in upper if sec.start <= t < sec.end)
        line = []
        if carries_tune(sec):
            shift = top_octave(sec.line, ens) if sec.line else 0
            line = [(n.start, n.start + n.dur, n.midi + shift) for n in sec.line]
        for i, t in enumerate(times):
            seg = next(((lo, hi, c) for lo, hi, c in segs if lo - 1e-6 <= t < hi), None)
            if seg is None:
                continue
            nxt = times[i + 1] if i + 1 < len(times) else sec.end
            nxt = min(nxt, seg[1])
            if nxt - t <= 1e-6:
                continue
            u = t in upper or (t in starts and sec.texture not in ("waltz", "popchorus", "boomchick"))
            b = t in bass or t in starts
            top_on = u and sec.texture != "hum"
            ev = Event(t, nxt, seg[2], sec.index, sec.texture, key_at(keys, t),
                       mask=(top_on, u, u, b), color=sec.color, dyn_idx=sec.dyn_idx)
            if line:
                sounding = next((p for a, e, p in line if a - 1e-6 <= t < e), None)
                v0 = ens.voices[0]
                if sounding is not None and v0.lo <= sounding <= v0.hi:
                    ev.s_fixed = sounding
                # inner voices hold until the next upper attack: the tune must stay above them all that time
                hold_end = next((x for x in up_sorted if x > t + 1e-6), sec.end) if u else nxt
                during = [p for a, e, p in line if a < hold_end - 1e-6 and e > t + 1e-6 and v0.lo <= p <= v0.hi]
                if during:
                    ev.s_floor = min(during)
            # inner voices stay under the soloist (the lead is never buried inside the chord)
            sung_now = [n.midi for n in solo if n.start < nxt - 1e-6 and n.start + n.dur > t + 1e-6]
            if sung_now and not line:
                ev.solo_low = min(sung_now)
            # colour tones never a half step from what the soloist sings right now
            if ev.color:
                mel = {n.midi % 12 for n in solo if n.start < nxt and n.start + n.dur > t}
                tension = _tension(ev.chord)
                if tension is None or any((tension - p) % 12 in (1, 11) for p in mel):
                    ev.color = False
            events.append(ev)
    events.sort(key=lambda e: e.start)
    return events


# =============================================================================
# Voicing (dynamic programming)
# =============================================================================
_cache: dict = {}
_PAIRS = [(i, j) for i in range(4) for j in range(i + 1, 4)]


def _chord_roles(ch: Chord):
    pcs = ch.pcs()
    seventh = pcs[3] if ch.quality == "7" else None
    root, third, fifth = pcs[:3]
    required = {root, third, fifth} if ch.quality == "dim" else {root, third}
    if seventh is not None:
        required.add(seventh)
    allowed = {root, third, fifth} | ({seventh} if seventh is not None else set())
    return root, third, fifth, seventh, required, allowed


def _tension(ch: Chord) -> int | None:
    """Colour tone that tunes well a cappella: add9 on major, m7 on minor (whole-step rubs only)."""
    if ch.is_none:
        return None
    if ch.quality in ("", "maj7"):
        return (ch.root + 2) % 12
    if ch.quality in ("m", "m7"):
        return (ch.root + 10) % 12
    return None


def _candidates(ch: Chord, key: Key, s_fixed, ens: Ensemble, color: bool, dyn_idx: int, k_keep=160,
                s_floor: int | None = None, solo_low: int | None = None):
    ck = (ch.root, ch.quality, key.tonic, key.mode, s_fixed, ens.name, color, dyn_idx, s_floor, solo_low)
    if ck in _cache:
        return _cache[ck]
    root, third, fifth, seventh, required, allowed = _chord_roles(ch)
    tension = _tension(ch) if color else None
    upper_ok = allowed | ({tension} if tension is not None else set())
    opts = []
    for i, v in enumerate(ens.voices):
        if i == 0 and s_fixed is not None:
            opts.append([s_fixed])
        else:
            pcs_ok = allowed if i == 3 else upper_ok
            opts.append([p for p in range(v.lo, v.hi + 1) if p % 12 in pcs_ok])
    C = np.array(list(product(*opts)), dtype=np.int16)
    empty = (np.zeros((0, 4), np.int16), np.zeros(0))
    if len(C) == 0:
        _cache[ck] = empty
        return empty
    g = ens.max_gap
    ok = ((C[:, 0] >= C[:, 1]) & (C[:, 1] >= C[:, 2]) & (C[:, 2] >= C[:, 3]) &
          (C[:, 0] - C[:, 1] <= g[0]) & (C[:, 1] - C[:, 2] <= g[1]) & (C[:, 2] - C[:, 3] <= g[2]))
    if s_floor is not None:
        ok &= C[:, 1] <= s_floor            # the tune never dips below the voice under it
    pcs = C % 12
    for r in required:
        ok &= (pcs == r).any(axis=1)
    C, pcs = C[ok], pcs[ok]
    if len(C) == 0:
        _cache[ck] = empty
        return empty
    cost = np.zeros(len(C))
    bias = (dyn_idx - 2.5) * 1.0               # inherent dynamics: loud = higher in the range
    for i, v in enumerate(ens.voices):
        x = C[:, i].astype(float)
        cost += 1.5 * (np.maximum(0, v.clo - x) + np.maximum(0, x - v.chi))
        cost += 0.12 * np.abs(x - (ens.center(i) + bias))
    cost += 4.0 * (C[:, 0] == C[:, 1]) + 3.0 * (C[:, 1] == C[:, 2]) + 6.0 * (C[:, 2] == C[:, 3])
    cost += 3.0 * (C[:, 2] - C[:, 3] > 19)
    has_t = (pcs == tension).any(axis=1) if tension is not None else np.zeros(len(C), bool)
    cost += np.where(has_t, 0.5, 2.5) * ~(pcs == fifth).any(axis=1)
    n_third = (pcs == third).sum(axis=1)
    cost += np.where(n_third >= 2, 5.0 if ch.quality in ("", "7", "maj7", "sus4") else 2.0, 0.0)
    cost += 12.0 * ((pcs == key.leading_tone()).sum(axis=1) >= 2)
    if seventh is not None:
        cost += 30.0 * ((pcs == seventh).sum(axis=1) >= 2)
    if tension is not None:
        n_t = (pcs == tension).sum(axis=1)
        cost += 6.0 * (n_t >= 2)
        cost += np.where(n_t == 1, np.where(pcs[:, 0] == tension, 1.0, -1.5), 0.0)   # colour in the middle
    # room between the bass and the chord above it (a 5th or more) keeps the low end clear
    gap = C[:, 2].astype(int) - C[:, 3]
    cost += (1.0 if ens.name == "SSAA" else 2.5) * (gap < 7)
    # big loud sections: open, wide voicings (wall of sound); soft ones a little closer
    span = (C[:, 0].astype(int) - C[:, 3]).astype(float)
    cost += -0.10 * span if dyn_idx >= 4 else 0.03 * span
    # the inner voices stay under the soloist so the lead is never buried
    if solo_low is not None:
        cost += 1.5 * ((C[:, 1] > solo_low).astype(float) + (C[:, 2] > solo_low))
    inv = 0.6 if ens.name == "SSAA" else 1.0          # high 'bass' voice: inversions are normal
    bpc = C[:, 3] % 12
    if ch.quality == "dim":
        cost += inv * np.where(bpc == third, 0.0, np.where(bpc == root, 3.0, 10.0))
    else:
        cost += inv * np.where(bpc == root, 0.0, np.where(bpc == third, 4.0, np.where(bpc == fifth, 10.0, 6.0)))
    order = np.argsort(cost)[:k_keep]
    _cache[ck] = (C[order], cost[order])
    return _cache[ck]


def _transition(P, Q, prev: Chord, cur: Chord, key: Key, s_free: bool, hold=(False,) * 4) -> np.ndarray:
    P = P.astype(np.int32)
    Q = Q.astype(np.int32)
    D = Q[None, :, :] - P[:, None, :]
    aD = np.abs(D)
    held = np.zeros(aD.shape[:2])
    for v in range(4):
        if hold[v]:                  # a voice that isn't re-attacked keeps sounding its old pitch
            held += 1000.0 * (aD[:, :, v] != 0)
    cost = aD @ np.array([1.0 if s_free else 0.0, 0.8, 0.8, 0.35])
    cost += 1.5 * np.maximum(0, aD[:, :, 1:3] - 5).sum(axis=2)
    if s_free:
        cost += 1.5 * np.maximum(0, aD[:, :, 0] - 4)
    cost += 0.8 * np.maximum(0, aD[:, :, 3] - 7)
    cost += 20.0 * (aD > 12).sum(axis=2)
    sgn = np.sign(D)
    for i, j in _PAIRS:
        I1 = (P[:, i] - P[:, j]) % 12
        I2 = (Q[:, i] - Q[:, j]) % 12
        perf1 = (I1 == 0) | (I1 == 7)
        moving = (D[:, :, i] != 0) & (D[:, :, j] != 0) & (sgn[:, :, i] == sgn[:, :, j])
        cost += 40.0 * (perf1[:, None] & (I1[:, None] == I2[None, :]) & moving)
        # contrary / oblique motion between the outer pair is preferred to similar motion
        if (i, j) == (0, 3):
            cost += 0.6 * moving
    outer = (Q[:, 0] - Q[:, 3]) % 12
    hid = ((outer == 0) | (outer == 7))[None, :] & (sgn[:, :, 0] == sgn[:, :, 3]) & (sgn[:, :, 0] != 0) & (aD[:, :, 0] > 2)
    cost += 6.0 * hid
    for i in range(3):
        cost += 8.0 * (Q[None, :, i + 1] > P[:, None, i]) + 8.0 * (Q[None, :, i] < P[:, None, i + 1])
    cost += held
    if prev != cur and not prev.is_none:
        if prev.root == (key.tonic + 7) % 12 and prev.quality in ("", "7") and cur.root == key.tonic:
            lt = key.leading_tone()
            for v, pen in ((0, 6.0), (1, 2.0), (2, 2.0)):
                cost += pen * (((P[:, v] % 12) == lt)[:, None] & (D[:, :, v] != 1))
        if prev.quality == "7":
            sev = prev.pcs()[3]
            for v in range(4):
                good = (D[:, :, v] == -1) | (D[:, :, v] == -2)
                cost += 5.0 * (((P[:, v] % 12) == sev)[:, None] & ~good)
    return cost


def voice_events(events: list[Event], ens: Ensemble) -> None:
    if not events:
        return
    cands = []
    for ev in events:
        C, c = _candidates(ev.chord, ev.key, ev.s_fixed, ens, ev.color, ev.dyn_idx, s_floor=ev.s_floor,
                           solo_low=ev.solo_low)
        if len(C) == 0 and ev.color:
            ev.color = False
            C, c = _candidates(ev.chord, ev.key, ev.s_fixed, ens, False, ev.dyn_idx, s_floor=ev.s_floor,
                               solo_low=ev.solo_low)
        if len(C) == 0 and ev.s_floor is not None:      # tune dips very low: allow the crossing rather than fail
            ev.s_floor = None
            C, c = _candidates(ev.chord, ev.key, ev.s_fixed, ens, ev.color, ev.dyn_idx)
        if len(C) == 0 and ev.s_fixed is not None:      # cannot harmonise that note: free the top voice
            ev.s_fixed = None
            C, c = _candidates(ev.chord, ev.key, None, ens, ev.color, ev.dyn_idx)
        cands.append((C, c))
    acc = cands[0][1].copy()
    backs = []
    for t in range(1, len(events)):
        P, _ = cands[t - 1]
        Q, qc = cands[t]
        e = events[t]
        hold = tuple((not e.mask[v]) and not (v == 0 and (e.texture == "hum" or e.s_fixed is not None))
                     and e.chord == events[t - 1].chord for v in range(4))
        tr = _transition(P, Q, events[t - 1].chord, e.chord, e.key, e.s_fixed is None, hold)
        if events[t].start - events[t - 1].end > 4:
            tr *= 0.3
        tot = acc[:, None] + tr
        b = np.argmin(tot, axis=0)
        acc = tot[b, np.arange(len(Q))] + qc
        backs.append(b)
    k = int(np.argmin(acc))
    choice = [k]
    for t in range(len(events) - 1, 0, -1):
        k = int(backs[t - 1][k])
        choice.append(k)
    for ev, (C, _), k in zip(events, cands, choice[::-1]):
        ev.pitches = tuple(int(x) for x in C[k])


# =============================================================================
# Events -> part notes
# =============================================================================
def _has_parallels(a, b) -> bool:
    for i, j in _PAIRS:
        if None in (a[i], a[j], b[i], b[j]):
            continue
        i1, i2 = (a[i] - a[j]) % 12, (b[i] - b[j]) % 12
        di, dj = b[i] - a[i], b[j] - a[j]
        if i1 == i2 and i1 in (0, 7) and di and dj and (di > 0) == (dj > 0):
            return True
    return False


def events_to_parts(events: list[Event], sections: list[Section], total: float, ens: Ensemble,
                    level: str, grid_m: int = 4) -> list[list[PartNote]]:
    secs = {s.index: s for s in sections}
    cfg = LEVELS[level]
    # bass alternates root and fifth on re-struck chords in rhythmic sections
    last_b = None
    for ei, e in enumerate(events):
        if not e.mask[3] or e.pitches is None:
            continue
        sec = secs[e.section]
        if (last_b is not None and sec.bass_mode == "groove" and last_b.chord == e.chord
                and last_b.pitches[3] == e.pitches[3] and e.pitches[3] % 12 == e.chord.root
                and e.start - last_b.start >= 2 and cfg["bass_walk"]):
            fifth = _chord_roles(e.chord)[2]
            v = ens.voices[3]
            opts = [p for p in range(v.lo, v.hi + 1) if p % 12 == fifth and 2 <= abs(p - e.pitches[3]) <= 7
                    and p <= e.pitches[2]]
            if opts:
                trial = e.pitches[:3] + (min(opts, key=lambda p: abs(p - e.pitches[3])),)
                nxt = next((x for x in events[ei + 1:] if x.pitches is not None), None)
                if not _has_parallels(last_b.pitches, trial) and (nxt is None or not _has_parallels(trial, nxt.pitches)):
                    e.pitches = trial
        last_b = e

    parts: list[list[PartNote]] = [[] for _ in range(4)]
    for vi in range(4):
        notes = parts[vi]
        act = [e for e in events if e.mask[vi] and e.pitches is not None]
        for k, e in enumerate(act):
            sec = secs[e.section]
            if vi == 0 and carries_tune(sec):
                continue                                   # the top voice carries the tune (below)
            nxt = act[k + 1].start if k + 1 < len(act) and act[k + 1].section == e.section else sec.end
            length = nxt - e.start
            pos = round(((e.start - sec.start) % grid_m) * 12) / 12
            on_beat = abs(pos - round(pos)) < 1e-6
            if vi == 3 and sec.bass_mode == "groove":
                # the bass guitar's envelope: a punchy electric "Bum" on the downbeat (pop / rock /
                # R&B / country), round "Dum" / "Dm" on the beats, a staccato "Dn" off the beat
                punchy = sec.bass_sus < 0.6 and sec.genre in ("pop", "rock", "rnb", "country")
                if pos == 0:
                    syl = "Bum" if punchy else "Dum"
                else:
                    syl = "Dm" if on_beat else "Dn"
            elif vi == 3 and sec.texture not in ("hum",) and sec.vowel not in ("Mm",):
                syl = "Doo"                                 # sustained bass: legato roots
            elif sec.texture == "popchorus" and vi in (1, 2):
                syl = "Ka"                                  # the snare
            else:
                syl = sec.vowel
            if syl in ("Ah", "Eh") and e.pitches[vi] < 57:
                syl = "Oh"                                  # darker vowel low in the chord
            short = (syl in SHORT and sec.texture in RHYTHMIC and not (vi == 3 and syl == "Doo")) or \
                    (vi == 3 and sec.bass_mode == "groove")
            artic = None
            cap = 0.5 if syl in ("Ka", "Dn", "Dt", "Pa", "Bap", "Chk") else 1.0  # stabs, plucks: short, with air
            if vi < 3 and sec.cap is not None and syl not in ("Ka",):
                cap = sec.cap                               # how long the band's chords ring
            if vi == 3 and sec.bass_mode == "groove" and sec.bass_sus >= 0.6:
                cap = 2.0                                   # held bass notes ring
            if short and length > cap + 1e-6:
                length = cap                               # a hit, then air ("rests are rhythmic weapons")
            if short and "articulation" in cfg["candy"] and length <= 1.0 + 1e-6:
                offbeat_punch = sec.texture == "groove" and grid_m == 4 and pos in (1.5, 3.5)
                artic = ("accent" if syl in ("Bah", "Ka", "Pa", "Bap", "Bum") or offbeat_punch
                         else "staccato" if length <= 0.5 + 1e-6 else None)
            pitch = e.pitches[vi]
            if (notes and not short and notes[-1].midi == pitch and notes[-1].artic is None
                    and abs(notes[-1].start + notes[-1].dur - e.start) < 1e-6
                    and sec.texture not in ("pulse", "swell")
                    and getattr(notes[-1], "_sec", None) == e.section):
                notes[-1].dur += length                    # common tone: tie over
                continue
            pn = PartNote(e.start, length, pitch, artic=artic)
            pn._sec = e.section
            pn._syl = syl
            notes.append(pn)
    # the tune in the top voice
    for sec in sections:
        if not carries_tune(sec):
            continue
        shift = top_octave(sec.line, ens)
        v0 = ens.voices[0]
        syl = sec.vowel if sec.texture in TUNE_TEXTURES else "Loo"     # no soloist: the lead sings "loo"
        has_words = any(n.lyric for n in sec.line)
        for n in sec.line:
            p = n.midi + shift
            if v0.lo <= p <= v0.hi:
                pn = PartNote(n.start, min(n.dur, sec.end - n.start), p)
                pn._sec, pn._syl = sec.index, syl
                if has_words and sec.tune_top:            # no soloist: the top voice sings the words
                    pn.lyric, pn.syllabic = n.lyric, n.syllabic
                    pn._resume = n.lyric is None
                parts[0].append(pn)
    return [_fill(sorted(p, key=lambda x: x.start), total) for p in parts]


def _snap(notes: list[PartNote]) -> list[PartNote]:
    """Every position lives on a 1/12-beat grid; remove floating-point dust from triplet sums."""
    out = []
    for n in notes:
        a, e = round(n.start * 12) / 12, round((n.start + n.dur) * 12) / 12
        if e - a > 1e-9:
            n.start, n.dur = a, e - a
            out.append(n)
    return out


def _fill(notes: list[PartNote], total: float) -> list[PartNote]:
    out: list[PartNote] = []
    t = 0.0
    for n in _snap(notes):
        if n.start < t - 1e-6:
            n.dur -= t - n.start
            n.start = t
            if n.dur <= 1e-6:
                continue
        if n.start > t + 1e-6:
            out.append(PartNote(t, n.start - t, None))
        out.append(n)
        t = n.start + n.dur
    if t < total - 1e-6:
        out.append(PartNote(t, total - t, None))
    return _snap(out)


# =============================================================================
# Part-list helpers
# =============================================================================
def _at(part: list[PartNote], t: float) -> PartNote | None:
    for n in part:
        if n.start - 1e-6 <= t < n.start + n.dur - 1e-6:
            return n
    return None


def _pitch_at(part, t):
    n = _at(part, t)
    return None if n is None else n.midi


def _replace(part: list[PartNote], a: float, b: float, new: list[PartNote]) -> list[PartNote]:
    """Replace whatever sounds in [a, b) with `new` (which must lie inside [a, b))."""
    out = []
    for n in part:
        e = n.start + n.dur
        if e <= a + 1e-6 or n.start >= b - 1e-6:
            out.append(n)
            continue
        if n.start < a - 1e-6:
            head = PartNote(n.start, a - n.start, n.midi, n.lyric, False, n.artic)
            head.__dict__.update({k: v for k, v in n.__dict__.items() if k.startswith("_")})
            out.append(head)
        if e > b + 1e-6:
            tail = PartNote(b, e - b, n.midi, None, n.fermata, n.artic)
            tail.__dict__.update({k: v for k, v in n.__dict__.items() if k.startswith("_")})
            tail._resume = True
            out.append(tail)
    t = a
    for x in sorted(new, key=lambda x: x.start):
        if x.start > t + 1e-6:
            out.append(PartNote(t, x.start - t, None))
        out.append(x)
        t = x.start + x.dur
    if t < b - 1e-6:
        out.append(PartNote(t, b - t, None))
    return sorted(out, key=lambda x: x.start)


def _scale_step(p: int, key: Key, steps: int) -> int:
    sc = set(key.scale_pcs())
    if key.mode == "minor":
        sc.add(key.leading_tone())
    d = 1 if steps > 0 else -1
    for _ in range(abs(steps)):
        p += d
        while p % 12 not in sc:
            p += d
    return p


def _sonority(parts, t):
    return tuple(_pitch_at(p, t) for p in parts)


# =============================================================================
# Ear candy
# =============================================================================
def ear_candy(parts: list[list[PartNote]], sections: list[Section], chart: list[ChordSeg],
              keys: list[KeySeg], solo: list[Note], ens: Ensemble, grid: Grid, level: str,
              style: Style, lift: dict | None, vp: bool = False, solo_present: bool = True) -> Marks:
    """solo_present=False: the top voice carries the song's tune, so no effect may cut or
    rewrite it (breakdowns, stop-time, fills, risers, echoes and swells leave voice 1 alone)."""
    cfg = LEVELS[level]
    c = cfg["candy"]
    marks = Marks()
    m = grid.beats_per_bar
    total = max(p[-1].start + p[-1].dur for p in parts)

    def in_range(i, p):
        v = ens.voices[i]
        return v.lo <= p <= v.hi

    final = next((s for s in sections if s.role == "chorus" and s.final), None)
    windows = {"breakdown": [], "stop": []}            # where the percussion must change too

    def tune_at(t) -> bool:                            # the top voice is the only one singing the tune here
        if solo_present:
            return False
        sec = next((x for x in sections if x.start - 1e-6 <= t < x.end - 1e-6), None)
        return sec is not None and carries_tune(sec)

    def free(voices, t):                               # voices an effect may rewrite at time t
        return [i for i in voices if not (i == 0 and tune_at(t))]

    # ---- breakdown before the final chorus: bass (+ soloist + snaps) alone, then everyone slams back
    if "breakdown" in c and final is not None and style.breakdown:
        prev = next((s for s in sections if abs(s.end - final.start) < 1e-6), None)
        if prev is not None and prev.sung and final.start - m >= prev.start + m:
            piv = (2 if m == 4 else m) if lift else 1
            a, b = final.start - m, final.start - piv
            for i in free(range(3), a):
                parts[i] = _replace(parts[i], a, b, [])
            marks.texts.append((None, a, "subito p"))
            marks.hairpins.append((None, b, final.start, "<"))
            windows["breakdown"].append((a, final.start))
            marks.candy.append((a, "breakdown: everyone drops out but the bass" +
                                (" and hi-hats" if vp else " (and snaps)" if style.punchy else "") +
                                ", then the full group slams back in" +
                                (" on the pivot chord" if lift else "")))

    # ---- stop-time: the group cuts out on beat 1 of a chorus's last bar, the soloist hangs in the air
    if "stoptime" in c and style.punchy:
        for s, s2 in zip(sections, sections[1:]):
            if s.role == "chorus" and not s.final and s2.role != "chorus" and s.end - s.start >= 2 * m:
                a = s.end - m
                for i in free(range(4), a):
                    n = _at(parts[i], a)
                    if n is None or n.midi is None:
                        parts[i] = _replace(parts[i], a, s.end, [])
                        continue
                    hit = PartNote(a, 1.0, n.midi, None, False, "accent")
                    hit.__dict__.update({k: v for k, v in n.__dict__.items() if k.startswith("_")})
                    parts[i] = _replace(parts[i], a, s.end, [hit])
                marks.texts.append((None, a, "stop time!"))
                windows["stop"].append((a, s.end))
                marks.candy.append((a, f"stop-time at the end of {s.title}"))
                break                                   # once is a moment; every chorus is a habit

    # ---- transitions into choruses: each gets ONE device, varied through the song.  The "spice"
    # device is a 16th-note pickup in straight songs; a triplet pickup ONLY where the band swings.
    def plan_device(s):
        prev = next((x for x in sections if abs(x.end - s.start) < 1e-6), None)
        if prev is None or any(a <= s.start - 0.5 < b for a, b in windows["stop"]):
            return None
        swing = s.feel == "triplet" or prev.feel == "triplet"
        spice = "triplet" if swing else ("sixteenths" if style.punchy else "eighths")
        if s.final:
            if any(abs(b - s.start) < 1e-6 for _, b in windows["breakdown"]):
                return "eighths"
            if style.riser and "riser" in c:
                return "riser"
            used = plan_device.used_spice
            plan_device.used_spice = True
            return "eighths" if used else spice
        if style.riser and prev.texture == "swell" and "riser" in c and not plan_device.used_riser:
            plan_device.used_riser = True
            return "riser"
        first = not plan_device.used_spice
        plan_device.used_spice = True
        return spice if first else "eighths"
    plan_device.used_spice = False
    plan_device.used_riser = False

    def target(i, L):                                   # a voice's first note of the new section
        for n in parts[i]:
            if n.midi is not None and L - 1e-6 <= n.start < L + 1.01:
                return n.midi
        return None

    if "fill" in c:
        targets = [s for s in sections if s.role == "chorus" and s.start > 0 and
                   ("fill_all" in c or s.number <= 2 or s.final)]
        if "fill_all" in c:
            targets += [s for s in sections if s.role == "bridge"]
        for s in sorted(targets, key=lambda x: x.start):
            kind = plan_device(s)
            if kind is None:
                continue
            L = s.start
            k = key_at(keys, L)
            if kind == "riser":
                # vocal riser: a breathy "hoo" slide up into the chorus (a white-noise sweep, sung)
                a = L - 2
                done = []
                vs = [i for i in free(range(3), a) if target(i, L) is not None]
                # each voice slides from 3-5 scale steps below its target, chosen so that no two
                # voices slide in parallel 5ths / octaves and nobody dips under the voice below
                best = None
                from itertools import product as _prod
                for offs in _prod((-4, -3, -5), repeat=len(vs)):
                    start = {i: _scale_step(target(i, L), k, o) for i, o in zip(vs, offs)}
                    if not all(in_range(i, p) for i, p in start.items()):
                        continue
                    col_a = tuple(start.get(i, _pitch_at(parts[i], a)) for i in range(4))
                    if any(col_a[i] is not None and col_a[i + 1] is not None and col_a[i] < col_a[i + 1]
                           for i in range(3)):
                        continue
                    col_b = tuple(target(i, L) if i in start else _pitch_at(parts[i], L) for i in range(4))
                    sub_a = tuple(x if (i in start or i == 3) else None for i, x in enumerate(col_a))
                    sub_b = tuple(x if (i in start or i == 3) else None for i, x in enumerate(col_b))
                    if _has_parallels(sub_a, sub_b):
                        continue
                    best = start
                    break
                noise = style.genre in ("edm", "hiphop")      # a white-noise sweep, not a pitched slide
                for i, p0 in (best or {}).items():
                    if noise:
                        parts[i] = _replace(parts[i], a, L, [PartNote(a, 2.0, target(i, L), lyric="Shh", rap=True)])
                    else:
                        parts[i] = _replace(parts[i], a, L, [PartNote(a, 2.0, p0, lyric="hoo")])
                        marks.gliss.append((i, a, L))
                    done.append(i)
                if len(done) >= 2:
                    for i in done:
                        marks.hairpins.append((i, a, L, "<"))
                        marks.texts.append((i, a, "white-noise sweep" if noise else "riser (breathy)"))
                    marks.candy.append((a, ("'Shh' noise sweep" if noise else "vocal riser") + f" into {s.title}"))
                continue
            n_notes, step = {"triplet": (3, 1 / 3), "sixteenths": (4, 0.25)}.get(kind, (2, 0.5))
            a = L - 1.0
            seqs = {}
            for i in free(range(3), a):
                p_to = target(i, L)
                if p_to is None:
                    continue
                p_from = _pitch_at(parts[i], a)
                if p_from is None:                         # coming back in: scoop up from below
                    seq = [_scale_step(p_to, k, -j) for j in range(n_notes, 0, -1)]
                elif p_from == p_to:
                    seq = [p_from, _scale_step(p_from, k, 1), p_from, _scale_step(p_from, k, -1)][:n_notes]
                else:
                    d = 1 if p_to > p_from else -1
                    path, q = [], p_from
                    while True:
                        q = _scale_step(q, k, d)
                        if (q - p_to) * d >= 0:
                            break
                        path.append(q)
                    seq = ([p_from] + path)[-n_notes:]
                    while len(seq) < n_notes:
                        seq = [seq[0]] + seq
                if all(in_range(i, x) for x in seq):
                    seqs[i] = seq
            if len(seqs) < 2:
                continue
            for j in range(n_notes):                         # no crossings inside the fill
                for i in sorted(seqs):
                    for i2 in sorted(seqs):
                        if i2 > i and seqs[i][j] < seqs[i2][j]:
                            seqs[i2] = [seqs[i2][0]] * n_notes
            changed = True
            while changed:                                   # no parallel 5ths/8ves, into the chorus too
                changed = False
                cols = [tuple(seqs.get(i, [None] * n_notes)[j] for i in range(3)) + (None,) for j in range(n_notes)]
                cols.append(tuple(target(i, L) if i in seqs else None for i in range(3)) + (None,))
                for j in range(n_notes):
                    if _has_parallels(cols[j], cols[j + 1]):
                        victim = max(seqs)
                        if len(set(seqs[victim])) > 1:
                            seqs[victim] = [seqs[victim][0]] * n_notes
                        else:
                            seqs.pop(victim)
                        changed = True
                        break
            # final check against EVERY sounding voice (fill or not): no crossings anywhere
            bad = True
            while bad and len(seqs) >= 2:
                bad = False
                for j in range(n_notes):
                    t = a + j * step
                    col = [seqs[i][j] if i in seqs else _pitch_at(parts[i], t) for i in range(4)]
                    for i in range(3):
                        if col[i] is not None and col[i + 1] is not None and col[i] < col[i + 1]:
                            victim = i if i in seqs else i + 1
                            if victim not in seqs:
                                victim = next(iter(seqs))
                            seqs.pop(victim)
                            bad = True
                            break
                    if bad:
                        break
            if len(seqs) < 2:
                continue
            sylls = {"triplet": ["Ba", "da", "da"], "sixteenths": ["Ba", "da", "ba", "da"]}.get(kind, ["Ba", "da"])
            for i, seq in seqs.items():
                new = [PartNote(a + j * step, step, x, lyric=syl) for j, (x, syl) in enumerate(zip(seq, sylls))]
                parts[i] = _replace(parts[i], a, L, new)
            marks.hairpins.append((None, a, L, "<"))
            marks.candy.append((a, {"triplet": "triplet", "sixteenths": "16th-note"}.get(kind, "eighth-note")
                                + f" pickup fill into {s.title}"))

    # ---- echoes of the soloist's phrase endings (the last words, shortened to fit the breath)
    if "echo" in c:
        chord_tone = lambda p, t: (p % 12) in chord_at(chart, t).pcs()
        v0 = ens.voices[0]
        for s in sections:
            if s.texture not in ("pad", "hum") or not s.sung or carries_tune(s):
                continue
            ss = [n for n in solo if s.start <= n.start < s.end]
            done = 0
            for idx, n in enumerate(ss):
                if done >= cfg["echo_max"]:
                    break
                end = n.start + n.dur
                nxt = ss[idx + 1].start if idx + 1 < len(ss) else s.end
                t0 = np.ceil(end * 2) / 2
                room = nxt - 0.25 - t0
                if room < 1.0:
                    continue
                tail = [x for x in ss[max(0, idx - 2):idx + 1] if x.start >= end - 3.5]
                if not tail:
                    continue
                oc = next((k for k in (0, -12, 12, -24, 24)
                           if all(v0.lo <= x.midi + k <= v0.chi + 2 for x in tail)), None)
                if oc is None:
                    continue
                new, t, ok = [], t0, True
                for j, x in enumerate(tail):
                    d = x.dur if j < len(tail) - 1 else min(x.dur, t0 + room - t)
                    if d < 0.5 or t + d > t0 + room + 1e-6:
                        ok = False
                        break
                    p = x.midi + oc
                    below = _pitch_at(parts[1], t)
                    if (below is not None and p <= below) or (not chord_tone(p, t) and d > 0.5):
                        ok = False
                        break
                    new.append(PartNote(t, d, p))
                    t += d
                if not ok or not new or not chord_tone(new[-1].midi, new[-1].start):
                    continue
                new[0].lyric = "Oo"
                parts[0] = _replace(parts[0], t0, t, new)
                marks.candy.append((t0, f"echo of the solo in {s.title}"))
                done += 1

    # ---- bell-chord entrances (voices enter one after another, bottom up)
    def bell(sec, voices):
        step = 1 / 3 if sec.feel == "triplet" else 0.5
        firsts = [_at(parts[i], sec.start) for i in voices]
        if any(f is None or f.midi is None or abs(f.start - sec.start) > 1e-6 for f in firsts):
            return False
        delays = {i: step * r for r, i in enumerate(sorted(voices, reverse=True))}
        if any(f.dur <= delays[i] + 0.5 for f, i in zip(firsts, voices)):
            return False
        for f, i in zip(firsts, voices):
            d = delays[i]
            if d > 0:
                new = PartNote(sec.start + d, f.dur - d, f.midi, f.lyric, f.fermata, f.artic)
                parts[i] = _replace(parts[i], sec.start, f.start + f.dur, [new])
        return True

    if "bell" in c:
        intro = sections[0] if sections and sections[0].role == "intro" else None
        if intro and intro.texture in ("pad", "hum"):
            vs = [i for i in range(4) if _pitch_at(parts[i], intro.start) is not None]
            if len(vs) >= 3 and bell(intro, vs):
                marks.candy.append((intro.start, "bell-chord entrance (voices enter one by one)"))
        if "bell_final" in c and final is not None:
            if bell(final, [1, 2, 3]):
                marks.candy.append((final.start, "bell-chord entrance under the final chorus"))

    # ---- moving inner voice in long pads (advanced)
    if "neighbor" in c:
        for s in sections:
            if s.texture not in ("pad", "hum"):
                continue
            k = key_at(keys, s.start)
            for n in list(parts[1]):
                if n.midi is None or n.dur < 4 or not (s.start <= n.start < s.end):
                    continue
                t = n.start + 2
                q = _scale_step(n.midi, k, 1)
                others = [_pitch_at(parts[i], t) for i in (0, 2, 3)]
                if any(o is not None and ((q - o) % 12 in (0, 1, 11)) for o in others):
                    continue
                if others[0] is not None and q >= others[0]:
                    continue
                if others[1] is not None and q - others[1] > ens.max_gap[1]:
                    continue
                # upper neighbour for one beat; _replace keeps the held note after it (back home)
                parts[1] = _replace(parts[1], t, t + 1, [PartNote(t, 1, q)])
                marks.candy.append((t, f"moving inner voice in {s.title}"))
                break

    # ---- bass walk-ups into chord changes
    if cfg["bass_walk"]:
        b = parts[3]
        for i in range(len(b) - 1):
            n, nx = b[i], b[i + 1]
            if n.midi is None or nx.midi is None or n.dur < 2 or abs(n.start + n.dur - nx.start) > 1e-6:
                continue
            leap = nx.midi - n.midi
            if abs(leap) < 3 or abs(leap) > 7:
                continue
            k = key_at(keys, nx.start)
            q = _scale_step(nx.midi, k, -1 if leap > 0 else 1)
            if q == n.midi or not in_range(3, q):
                continue
            t = nx.start - (1.0 if n.dur >= 3 else 0.5)
            others = [_pitch_at(parts[j], t) for j in range(3)]
            if any(o is not None and (o - q) % 12 in (0, 1, 11) for o in others):
                continue
            before = tuple(_pitch_at(parts[j], t - 1e-3) for j in range(3)) + (n.midi,)
            during = tuple(others) + (q,)
            after = tuple(_pitch_at(parts[j], nx.start) for j in range(3)) + (nx.midi,)
            if _has_parallels(before, during) or _has_parallels(during, after):
                continue
            n.dur = t - n.start
            walk = PartNote(t, nx.start - t, q, lyric="dm" if getattr(n, "_syl", "") == "Dm" else None)
            b.insert(i + 1, walk)
            marks.candy.append((t, "bass walk-up"))
        parts[3] = sorted(b, key=lambda x: x.start)

    # ---- the final chord: add9 colour and a 4-3 suspension
    finals = []
    for i in range(4):
        sung = [n for n in parts[i] if n.midi is not None]
        finals.append(sung[-1] if sung else None)
    if all(f is not None for f in finals):
        ch = chord_at(chart, total - 0.01)
        k = key_at(keys, total - 0.01)
        if "final9" in c and ch.quality == "" and not ch.is_none:
            roots = [i for i in (1, 2) if finals[i].midi % 12 == ch.root]
            if roots and sum(f.midi % 12 == ch.root for f in finals) >= 2:
                i = roots[0]
                q = min((p for p in range(finals[i].midi - 3, finals[i].midi + 4) if p % 12 == (ch.root + 2) % 12),
                        key=lambda p: abs(p - finals[i].midi))
                if finals[i - 1].midi > q > finals[i + 1].midi and in_range(i, q):
                    finals[i].midi = q
                    marks.candy.append((finals[i].start, "add9 colour in the final chord"))
        if "suspension" in c and not ch.is_none:
            third = ch.pcs()[1]
            for i in free((2, 1, 0), total - 0.01):
                f = finals[i]
                if f.midi % 12 != third or f.dur < 2:
                    continue
                sus = _scale_step(f.midi, k, 1)
                above = finals[i - 1].midi if i > 0 else 999
                if sus >= above or any(g.midi % 12 == sus % 12 for g in finals if g is not f):
                    continue
                half = f.dur / 2 if f.dur < 4 else 2.0
                first = PartNote(f.start, half, sus, f.lyric)
                second = PartNote(f.start + half, f.dur - half, f.midi, None, True)
                parts[i] = _replace(parts[i], f.start, f.start + f.dur, [first, second])
                marks.candy.append((f.start, "4-3 suspension on the final chord"))
                break
        marks.hairpins.append((None, max(0.0, total - 2 * m), total, ">"))

    # ---- swells on long held chords (ballad / acoustic)
    if "swell" in c and style.swells:
        for s in sections:
            if s.texture not in ("pad", "hum"):
                continue
            longs = [n for n in parts[2] if n.midi is not None and n.dur >= 4 and s.start <= n.start < s.end]
            if longs:
                n = longs[0]
                mid = n.start + n.dur / 2
                marks.hairpins.append((None, n.start, mid, "<"))
                marks.hairpins.append((None, mid, n.start + n.dur, ">"))
                marks.candy.append((n.start, f"swell on a held chord in {s.title}"))

    # ---- side-chain swells (pre-chorus): every bar grows, then cuts off on the "&" of 4
    for s in sections:
        if s.texture != "swell":
            continue
        for b0 in np.arange(s.start, s.end, m):
            b1 = min(b0 + m, s.end)
            cut = b1 - 0.5
            marks.hairpins.append((None, b0, cut, "<"))
            for i in free(range(3), cut):
                n = _at(parts[i], cut)
                if n is not None and n.midi is not None and n.start < cut - 1e-6 and n.lyric != "hoo":
                    parts[i] = _replace(parts[i], cut, b1, [])
        marks.candy.append((s.start, f"side-chain swells in {s.title} (grow each bar, cut on the '&' of 4)"))

    # ---- percussion staff
    def in_win(t, kind):
        return any(a - 1e-6 <= t < b - 1e-6 for a, b in windows[kind])

    perc = marks.perc
    if vp:
        marks.perc_name = "Vocal Percussion"
        for s in sections:
            if not s.vp:
                continue
            for k_, b0 in enumerate(np.arange(s.start, s.end, m)):
                if in_win(b0, "stop"):
                    perc += [(b0, 1.0, "kick", None), (b0, 1.0, "snare", None)]
                    continue
                if in_win(b0, "breakdown"):
                    perc += [(b0 + h, 0.5, "hat", None) for h in np.arange(0, m, 0.5)]
                    continue
                last = b0 + m >= s.end - 1e-6
                if s.texture == "swell":
                    perc += [(b0 + h, 1.0, "hat", None) for h in range(m)]
                    if last and m == 4:                       # snare build into the chorus
                        perc += [(b0 + 2 + h, 0.5, "snare", None) for h in (0, 0.5, 1, 1.5)]
                    continue
                kicks = s.bass_hits or ([0, 2] if m == 4 else [0])
                perc += [(b0 + h, 0.5, "kick", None) for h in kicks]
                perc += [(b0 + h, 0.5, "snare", None) for h in ((1, 3) if m == 4 else (1, 2))]
                perc += [(b0 + h, 0.5, "hat", None) for h in np.arange(0, m, 0.5)]
        if perc:
            marks.candy.append((min(p[0] for p in perc), "written vocal-percussion part (kick / snare / hi-hat)"))
    elif "body_perc" in c and style.punchy and m == 4:
        marks.perc_name = "Body Percussion"
        for a, b in windows["breakdown"]:
            perc += [(a + 1, 1.0, "snap", "snap"), (a + 3, 1.0, "snap", None)]
        for s in sections:
            if s.role == "verse" and s.number >= 2 and s.texture == "groove":
                for b0 in np.arange(s.start, s.end, m):
                    if not in_win(b0, "stop"):
                        perc += [(b0 + 1, 1.0, "snap", "snap" if b0 == s.start else None), (b0 + 3, 1.0, "snap", None)]
                marks.candy.append((s.start, f"finger snaps on 2 and 4 in {s.title}"))
            if s.final and "fill_all" in c:
                for b0 in np.arange(s.start, s.end, m):
                    perc += [(b0 + 1, 1.0, "clap", "clap" if b0 == s.start else None), (b0 + 3, 1.0, "clap", None)]
                marks.candy.append((s.start, f"claps on 2 and 4 in {s.title}"))

    # ---- hairpins between sections
    if cfg["hairpins"]:
        for s, s2 in zip(sections, sections[1:]):
            if s2.dyn_idx > s.dyn_idx and not any(abs(h[2] - s2.start) < 1e-6 for h in marks.hairpins):
                marks.hairpins.append((None, max(s.start, s.end - m), s.end, "<"))
            elif s2.dyn_idx <= s.dyn_idx - 2:
                marks.hairpins.append((None, max(s.start, s.end - m), s.end, ">"))
    # one hairpin per moment per voice: the first (most specific) one written wins
    kept = []
    for h in marks.hairpins:
        v, a, b, _ = h
        if any((v is None or v2 is None or v == v2) and a < b2 - 1e-6 and a2 < b - 1e-6 for v2, a2, b2, _ in kept):
            continue
        kept.append(h)
    marks.hairpins = kept
    return marks


def add_lyrics(parts: list[list[PartNote]], sections: list[Section]) -> None:
    """A syllable at every entry and whenever the syllable changes; repeated short syllables
    ('Doo', 'Dm') are sung on every note."""
    for i, part in enumerate(parts):
        prev_syl, resting = None, True
        for n in part:
            if n.midi is None:
                if n.dur >= 1.0 - 1e-6:
                    resting = True
                continue
            syl = getattr(n, "_syl", None)
            if n.lyric:                                    # set by ear candy
                prev_syl, resting = n.lyric, False
                continue
            if getattr(n, "_resume", False) and not resting:
                continue
            if syl is None:
                resting = False
                continue
            if resting or syl != prev_syl or (syl in SHORT and n.dur <= 1.0 + 1e-6):
                n.lyric = syl
            prev_syl, resting = syl, False
        # fast lines: alternate tongue positions ("Di-ga-di-ga", "Du-ga") instead of one
        # repeated consonant (singers can't say "Dn-Dn-Dn-Dn" at 16th-note speed)
        run: list = []
        for n in part + [PartNote(1e9, 0, None)]:
            fast = n.midi is not None and n.dur <= 0.25 + 1e-6 and n.lyric in SHORT
            if fast and run and abs(run[-1].start + run[-1].dur - n.start) < 1e-6:
                run.append(n)
                continue
            if len(run) >= 3:
                first = "Du" if i == len(parts) - 1 else "Di"
                for k, x in enumerate(run):
                    x.lyric = first if k % 2 == 0 else "ga"
            run = [n] if fast else []
        sung = [n for n in part if n.midi is not None]
        if sung:
            sung[-1].fermata = True


def solo_part(solo: list[Note], total: float) -> list[PartNote]:
    out: list[PartNote] = []
    t = 0.0
    for n in sorted(solo, key=lambda x: x.start):
        if n.start < t - 1e-6:
            continue
        if n.start > t + 1e-6:
            out.append(PartNote(t, n.start - t, None))
        out.append(PartNote(n.start, min(n.dur, total - n.start), n.midi, n.lyric, syllabic=n.syllabic, rap=n.rap))
        t = n.start + n.dur
    if t < total - 1e-6:
        out.append(PartNote(t, total - t, None))
    return _snap(out)


# =============================================================================
# Final safety net
# =============================================================================
def _clean_around(parts, n, son_times) -> bool:
    """True if no parallels appear on any step into, through or out of note n (as it now stands)."""
    ts = [t for t in son_times if n.start - 1e-6 <= t < n.start + n.dur - 1e-6]
    if not ts:
        return True
    i0 = son_times.index(ts[0])
    i1 = son_times.index(ts[-1])
    win = son_times[max(0, i0 - 1): i1 + 2]
    chords = [tuple(_pitch_at(p, t) for p in parts) for t in win]
    return not any(_has_parallels(x, y) for x, y in zip(chords, chords[1:]))


def repair(parts: list[list[PartNote]], sections: list[Section], chart: list[ChordSeg],
           ens: Ensemble, max_rounds: int = 160) -> int:
    """Scan the finished choir parts at every attack, like a proof-reader, and fix any
    parallel 5th/8ve or over-wide gap that slipped through at section seams.  Only inner
    notes are changed (never a tune note in the top voice), always to another chord tone."""
    tune_secs = [(s.start, s.end) for s in sections if carries_tune(s)]
    is_tune = lambda vi, t: vi == 0 and any(a <= t < b for a, b in tune_secs)
    fixes = 0
    for _ in range(max_rounds):
        onsets = sorted({round(n.start * 12) / 12 for p in parts for n in p if n.midi is not None})
        son = [(t, tuple(_pitch_at(p, t) for p in parts)) for t in onsets]
        changed = False
        for k_s, ((t0, a), (t1, b)) in enumerate(zip(son, son[1:])):
            bad = None
            if _has_parallels(a, b):
                for i, j in _PAIRS:
                    if None in (a[i], a[j], b[i], b[j]):
                        continue
                    if _has_parallels(tuple(x if k in (i, j) else None for k, x in enumerate(a)),
                                      tuple(x if k in (i, j) else None for k, x in enumerate(b))):
                        bad = (i, j)
                        break
            if bad:
                # change the note of an inner voice (else the non-tune one) at t1
                order = [v for v in (2, 1, 3, 0) if v in bad and not is_tune(v, t1)]
                for v in order:
                    n = _at(parts[v], t1)
                    if n is None or n.midi is None:
                        continue
                    pcs = set(chord_at(chart, t1).pcs())
                    vr = ens.voices[v]
                    up = b[v - 1] if v > 0 and b[v - 1] is not None else 999
                    down = b[v + 1] if v < 3 and b[v + 1] is not None else -1
                    opts = sorted((p for p in range(vr.lo, vr.hi + 1) if p % 12 in pcs and down <= p <= up
                                   and p != b[v]), key=lambda p: abs(p - b[v]))
                    span = [t for t, _ in son if n.start - 1e-6 <= t < n.start + n.dur - 1e-6]

                    def fits(p):
                        for t in span:
                            hi_ = _pitch_at(parts[v - 1], t) if v > 0 else None
                            lo_ = _pitch_at(parts[v + 1], t) if v < 3 else None
                            if (hi_ is not None and p > hi_) or (lo_ is not None and p < lo_):
                                return False
                        return True
                    for p in opts:
                        trial = tuple(p if k == v else x for k, x in enumerate(b))
                        gap_ok = (v >= 2 or trial[v + 1] is None or p - trial[v + 1] <= ens.max_gap[v]) and \
                                 (v == 0 or v - 1 >= 2 or trial[v - 1] is None or trial[v - 1] - p <= ens.max_gap[v - 1])
                        if not _has_parallels(a, trial) and abs(p - b[v]) <= 7 and fits(p) and gap_ok:
                            n.midi = p
                            fixes += 1
                            changed = True
                            break
                    if changed:
                        break
                if not changed:
                    # fix it from the other side: re-pitch the note this voice sings just before
                    pre = son[k_s - 1][1] if k_s > 0 else None
                    for v in order:
                        n0 = _at(parts[v], t0)
                        if n0 is None or n0.midi is None or n0.start + n0.dur > t1 + 1e-6:
                            continue
                        split = n0.start < t0 - 1e-6           # a held note: re-pitch only its tail
                        if split and t1 - t0 < 0.5 - 1e-6:
                            continue
                        pcs0 = set(chord_at(chart, t0).pcs())
                        vr = ens.voices[v]
                        up = a[v - 1] if v > 0 and a[v - 1] is not None else 999
                        down = a[v + 1] if v < 3 and a[v + 1] is not None else -1
                        for q in sorted((q for q in range(vr.lo, vr.hi + 1) if q % 12 in pcs0 and down <= q <= up
                                         and q != a[v] and abs(q - a[v]) <= 7), key=lambda q: abs(q - a[v])):
                            ta = tuple(q if k == v else x for k, x in enumerate(a))
                            if _has_parallels(ta, b) or (pre is not None and _has_parallels(pre, ta)):
                                continue
                            if v < 2 and ta[v + 1] is not None and q - ta[v + 1] > ens.max_gap[v]:
                                continue
                            if v > 0 and v - 1 < 2 and ta[v - 1] is not None and ta[v - 1] - q > ens.max_gap[v - 1]:
                                continue
                            if split:
                                end0 = n0.start + n0.dur
                                head = PartNote(n0.start, t0 - n0.start, n0.midi, n0.lyric, False, n0.artic)
                                tail = PartNote(t0, end0 - t0, q)
                                for x_ in (head, tail):
                                    x_.__dict__.update({k_: v_ for k_, v_ in n0.__dict__.items() if k_.startswith("_")})
                                parts[v] = _replace(parts[v], n0.start, end0, [head, tail])
                            else:
                                n0.midi = q
                            fixes += 1
                            changed = True
                            break
                        if changed:
                            break
                if not changed:
                    # no other note works (e.g. the tune sits at the bottom of the voice below):
                    # an inner voice that starts a short note here breathes instead
                    for v in [v for v in (2, 1, 3) if v in bad and not is_tune(v, t1)]:
                        n = _at(parts[v], t1)
                        if n is not None and n.midi is not None and abs(n.start - t1) < 1e-6 and n.dur <= 2.0 + 1e-6:
                            n.midi = None
                            n.lyric = None
                            fixes += 1
                            changed = True
                            break
            if changed:
                break
            # crossings: a lower voice sounding above the one over it (e.g. the tune dips low)
            for i in range(3):
                x, y = b[i], b[i + 1]
                if x is None or y is None or y <= x:
                    continue
                v = i + 1
                n = _at(parts[v], t1)
                if n is None or n.midi is None:
                    continue
                vr = ens.voices[v]
                span = [t for t, _ in son if n.start - 1e-6 <= t < n.start + n.dur - 1e-6] or [t1]
                pcs = set(chord_at(chart, t1).pcs())

                def fits_cross(p_):
                    for t in span:
                        hi_ = _pitch_at(parts[v - 1], t)
                        lo_ = _pitch_at(parts[v + 1], t) if v < 3 else None
                        if (hi_ is not None and p_ > hi_) or (lo_ is not None and p_ < lo_):
                            return False
                    return True
                opts = [y - 12] + sorted((q for q in range(vr.lo, x + 1) if q % 12 in pcs), key=lambda q: abs(q - y)) + [x]
                for split in (False, True):
                    if split:
                        # the held note was fine before: change it only while the voice above dips
                        up_n = _at(parts[v - 1], t1)
                        w_end = min(n.start + n.dur, up_n.start + up_n.dur if up_n is not None else t1 + 1)
                        if w_end <= t1 + 1e-6:
                            break
                        span = [t for t in span if t1 - 1e-6 <= t < w_end - 1e-6] or [t1]
                    for q in opts:
                        if vr.lo <= q <= vr.hi and fits_cross(q):
                            trial = tuple(q if k == v else z for k, z in enumerate(b))
                            if not _has_parallels(a, trial):
                                if split:
                                    end0 = n.start + n.dur
                                    new = []
                                    if t1 > n.start + 1e-6:
                                        head = PartNote(n.start, t1 - n.start, n.midi, n.lyric, False, n.artic)
                                        new.append(head)
                                    new.append(PartNote(t1, w_end - t1, q))
                                    if end0 > w_end + 1e-6:
                                        new.append(PartNote(w_end, end0 - w_end, n.midi, None, n.fermata))
                                    for x_ in new:
                                        x_.__dict__.update({k_: v_ for k_, v_ in n.__dict__.items() if k_.startswith("_")})
                                    parts[v] = _replace(parts[v], n.start, end0, new)
                                else:
                                    n.midi = q
                                fixes += 1
                                changed = True
                                break
                    if changed:
                        break
                    if split and not changed and span and w_end - t1 <= 2.0 + 1e-6:
                        # nothing fits under the dip: this voice breathes for a moment instead
                        end0 = n.start + n.dur
                        new = []
                        if t1 > n.start + 1e-6:
                            new.append(PartNote(n.start, t1 - n.start, n.midi, n.lyric, False, n.artic))
                        new.append(PartNote(t1, w_end - t1, None))
                        if end0 > w_end + 1e-6:
                            new.append(PartNote(w_end, end0 - w_end, n.midi, None, n.fermata))
                        for x_ in new:
                            x_.__dict__.update({k_: v_ for k_, v_ in n.__dict__.items() if k_.startswith("_")})
                        parts[v] = _replace(parts[v], n.start, end0, new)
                        fixes += 1
                        changed = True
                if changed:
                    break
            if changed:
                break
            # spacing between the upper voices
            for i in range(2):
                if a is None:
                    break
                x, y = b[i], b[i + 1]
                if x is None or y is None or x - y <= ens.max_gap[i]:
                    continue
                pcs = set(chord_at(chart, t1).pcs())
                # move the lower voice up (any chord tone within reach), else the upper one down
                for v, lo_t, hi_t in ((i + 1, x - ens.max_gap[i], x), (i, y, y + ens.max_gap[i])):
                    if is_tune(v, t1):
                        continue
                    n = _at(parts[v], t1)
                    if n is None or n.midi is None:
                        continue
                    vr = ens.voices[v]
                    span = [t for t, _ in son if n.start - 1e-6 <= t < n.start + n.dur - 1e-6] or [t1]
                    opts = sorted((q for q in range(max(vr.lo, lo_t), min(vr.hi, hi_t) + 1)
                                   if q % 12 in pcs or q == n.midi + 12 or q == n.midi - 12),
                                  key=lambda q: abs(q - n.midi))

                    def ok_sp(q):
                        for t in span:
                            up_ = _pitch_at(parts[v - 1], t) if v > 0 else None
                            dn_ = _pitch_at(parts[v + 1], t) if v < 3 else None
                            if up_ is not None and (q > up_ or (v - 1 < 2 and up_ - q > ens.max_gap[v - 1])):
                                return False
                            if dn_ is not None and (q < dn_ or (v < 2 and q - dn_ > ens.max_gap[v])):
                                return False
                        return True
                    for q in opts:
                        if q == n.midi:
                            continue
                        trial = tuple(q if k == v else z for k, z in enumerate(b))
                        if ok_sp(q) and not _has_parallels(a, trial):
                            old_m = n.midi
                            n.midi = q
                            if not _clean_around(parts, n, [t for t, _ in son]):
                                n.midi = old_m
                                continue
                            fixes += 1
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
            if changed:
                break
        if not changed:
            break
    return fixes
