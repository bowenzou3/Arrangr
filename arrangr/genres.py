"""The seven genres Arrangr arranges in, and what each one means for the a cappella writing.

A Style is a genre plus a feel for the whole song:
  band       the recording has drums -> the voices (or a beatboxer) carry a groove
  ballad     no drums, slow           -> pads, hums, the tune in the choir at the climax
  unplugged  no drums, moving         -> strummed-guitar-like patterns
  waltz      3/4                      -> oom-pah-pah
"""
from __future__ import annotations

from dataclasses import dataclass

GENRES = ("hiphop", "pop", "rock", "rnb", "latin", "country", "edm")
GENRE_NAMES = {"hiphop": "Hip-hop / rap", "pop": "Pop", "rock": "Rock", "rnb": "R&B / soul",
               "latin": "Latin", "country": "Country", "edm": "Electronic / EDM"}
ALIASES = {"hip-hop": "hiphop", "hip hop": "hiphop", "rap": "hiphop", "r&b": "rnb", "rb": "rnb", "soul": "rnb",
           "electronic": "edm", "dance": "edm", "house": "edm", "reggaeton": "latin", "salsa": "latin",
           # older Arrangr style names
           "ballad": "pop", "upbeat": "pop", "acoustic": "country", "waltz": "country"}
MODES = ("band", "ballad", "unplugged", "waltz")


def normalize_genre(name: str | None) -> str | None:
    if not name or name.lower() == "auto":
        return None
    k = name.strip().lower()
    k = ALIASES.get(k, k)
    if k not in GENRES:
        raise ValueError(f"Unknown genre '{name}'. Choose one of: " + ", ".join(GENRES))
    return k


@dataclass(frozen=True)
class Style:
    genre: str = "pop"
    mode: str = "band"
    swing: bool = False                      # the band plays in triplets / shuffle somewhere

    @property
    def name(self) -> str:
        extra = {"band": "", "ballad": " ballad", "unplugged": ", unplugged", "waltz": " waltz"}[self.mode]
        return GENRE_NAMES[self.genre] + extra

    @property
    def profile(self) -> str:
        """Which section-by-section plan (arrange.PROFILES) to use."""
        if self.mode == "waltz":
            return "waltz"
        if self.mode == "ballad":
            return "ballad"
        if self.mode == "unplugged":
            return "acoustic"
        return self.genre

    # --- what the genre allows -------------------------------------------------------
    @property
    def punchy(self) -> bool:          # stop-time, body percussion, "Doo" hooks, 16th pickups
        return self.mode == "band" and self.genre in ("pop", "rock", "edm", "hiphop", "latin")

    @property
    def riser(self) -> bool:           # vocal riser out of a build-up
        return self.mode == "band" and self.genre in ("pop", "edm", "rock")

    @property
    def lift(self) -> bool:            # "last chorus up a step" is idiomatic
        return self.genre in ("pop", "rnb", "country", "rock") or self.mode == "ballad"

    @property
    def color(self) -> bool:           # add9 / m7 colour in the pads (rock stays plain and open)
        return self.genre != "rock"

    @property
    def breakdown(self) -> bool:
        return self.mode in ("band", "ballad")

    @property
    def swells(self) -> bool:          # phrase-by-phrase swells in sustained sections
        return self.mode in ("ballad", "unplugged") or self.genre in ("rnb", "country")

    @property
    def doowop(self) -> bool:          # triplet-feel verse backing (only when the band swings)
        return self.mode == "ballad" or self.genre == "rnb"

    @property
    def band_bass(self) -> bool:       # rhythmic bass under tune / pad sections when drums play
        return self.mode == "band"

    @property
    def stab_beats(self) -> tuple:     # where the middle voices "play snare" in a chorus
        return (0.75, 1.5, 2.75, 3.5) if self.genre == "latin" else (1.0, 3.0)
