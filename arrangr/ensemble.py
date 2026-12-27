"""Voice tables for the three ensembles (all pitches are sounding MIDI numbers)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Voice:
    name: str
    abbr: str
    clef: str            # treble | treble8vb | bass
    lo: int              # absolute range
    hi: int
    clo: int             # comfortable range (where it sounds good and tunes well)
    chi: int


@dataclass(frozen=True)
class Ensemble:
    name: str
    voices: tuple        # 4 Voices, top to bottom
    max_gap: tuple       # largest allowed interval between neighbouring voices (top pair first)
    solo: str            # "high" | "low" | "any": register for the soloist

    def center(self, i: int) -> float:
        v = self.voices[i]
        return (v.clo + v.chi) / 2


ENSEMBLES = {
    "SATB": Ensemble("SATB", (
        Voice("Soprano", "S", "treble", 60, 79, 62, 74),
        Voice("Alto", "A", "treble", 55, 74, 57, 69),
        Voice("Tenor", "T", "treble8vb", 48, 67, 50, 64),
        Voice("Bass", "B", "bass", 40, 62, 43, 57)), (12, 12, 19), "any"),
    "SSAA": Ensemble("SSAA", (
        Voice("Soprano 1", "S1", "treble", 62, 81, 64, 76),
        Voice("Soprano 2", "S2", "treble", 59, 77, 62, 72),
        Voice("Alto 1", "A1", "treble", 55, 74, 57, 69),
        Voice("Alto 2", "A2", "treble", 52, 69, 55, 64)), (12, 12, 12), "high"),
    "TTBB": Ensemble("TTBB", (
        Voice("Tenor 1", "T1", "treble8vb", 52, 72, 55, 67),
        Voice("Tenor 2", "T2", "treble8vb", 48, 67, 50, 64),
        Voice("Baritone", "Bar", "bass", 43, 64, 45, 59),
        Voice("Bass", "B", "bass", 36, 60, 40, 53)), (12, 12, 16), "low"),
}
