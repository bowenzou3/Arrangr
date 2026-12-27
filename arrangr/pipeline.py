"""One call: audio file in, a cappella Solo + SATB / SSAA / TTBB MusicXML out."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .analysis import Chord, Key, analyze
from .arrange import (LEVELS, TEXTURE_WORDS, add_lyrics, repair, apply_key_lift, build_events, ear_candy,
                      events_to_parts, plan_sections, solo_part, voice_events)
from .ensemble import ENSEMBLES
from .score import KeyMap, write_musicxml
from .structure import (STYLES, bar_features, bar_pitch, detect_style, groove_feel, groove_hits, label_parts,
                        segment_bars)
from .transcribe import KeySeg, chord_chart, gate_solo, key_segments, make_grid, transcribe_melody


@dataclass
class Options:
    beats_per_bar: int | None = None       # None = detect (3 or 4)
    ensemble: str = "SATB"                 # SATB | SSAA | TTBB
    level: str = "medium"                  # easy | medium | advanced (how much colour / ear candy)
    feel: str = "auto"                     # auto | straight | triplet (the band's groove)
    vp: bool = False                       # write a vocal-percussion (beatbox) part
    style: str = "auto"                    # auto | ballad | pop | upbeat | waltz | acoustic
    key_lift: str = "auto"                 # auto | off | 1 | 2  (final chorus up N semitones)
    chord_rhythm: str = "auto"             # auto | song | simple
    solo_gating: str = "auto"              # auto | off
    solo_start_seconds: float | None = None
    transpose: int = 0                     # semitones, applied to everything
    title: str | None = None


def run(audio_path: str, out_path: str, opts: Options | None = None, log=print) -> dict:
    opts = opts or Options()
    an = analyze(audio_path, beats_per_bar=opts.beats_per_bar, log=log)
    grid = make_grid(an)
    m = grid.beats_per_bar
    chart = chord_chart(an, grid, opts.chord_rhythm)
    if not chart:
        raise ValueError("No harmony could be detected in this recording.")
    keys = key_segments(an, grid)

    log("Transcribing the melody…")
    notes = transcribe_melody(an, grid, keys, chart)

    # drop empty bars before the music starts so sections line up with the song's bars
    first = min([s.start for s in chart if not s.chord.is_none] + [n.start for n in notes])
    lead = int(first // m) * m
    if lead > 0:
        for s in chart:
            s.start -= lead
            s.end -= lead
        for n in notes:
            n.start -= lead
        for k in keys:
            k.start = max(0.0, k.start - lead)
        grid.shift -= lead
        grid.n_bars -= lead // m
    chart = [s for s in chart if s.end > 0]
    last = max([s.end for s in chart if not s.chord.is_none] + [n.start + n.dur for n in notes])
    total_beats = float(np.ceil(last / m) * m)
    n_bars = int(total_beats // m)
    chart = [s for s in chart if s.start < total_beats]
    keys = _dedupe_keys([k for k in keys if k.start < total_beats])

    if opts.transpose:
        t = opts.transpose
        keys = [KeySeg(k.start, Key((k.key.tonic + t) % 12, k.key.mode)) for k in keys]
        for n in notes:
            n.midi += t
        for s in chart:
            if not s.chord.is_none:
                s.chord = Chord((s.chord.root + t) % 12, s.chord.quality)

    log("Finding the song's sections…")
    chroma, mf, energy, perc, vocal = bar_features(an, grid, notes, n_bars)
    spans = segment_bars(chroma, mf, energy, perc, vocal)
    solo_start_beat = float(grid.time_to_beat(opts.solo_start_seconds)) if opts.solo_start_seconds is not None else None
    solo, inst, sung, _ = gate_solo(notes, [(a * m, e * m) for a, e in spans], m,
                                    mode=opts.solo_gating, solo_start_beat=solo_start_beat)
    if not solo:                    # nothing looked sung: the soloist takes the whole tune
        solo, inst = notes, []
        sung = np.ones(len(spans), bool)
    parts = label_parts(spans, chroma, energy, sung, bar_pitch(solo, m, n_bars))
    # a modulation in the recording happens at a section start: snap detected changes to one
    for k in keys[1:]:
        near = [p.start_bar * m for p in parts if abs(p.start_bar * m - k.start) <= 2 * m]
        if near:
            k.start = float(min(near, key=lambda b: abs(b - k.start)))
    keys = _dedupe_keys(keys)
    style, style_feats = detect_style(an, grid, n_bars)
    if opts.style in STYLES:
        style = opts.style
    log(f"Style: {style}.  Form: " + " | ".join(p.title() for p in parts))

    ens = ENSEMBLES[opts.ensemble.upper()]
    log(f"Arranging for solo + {ens.name} ({opts.level})…")
    drums_thr = 0.09

    def feel_fn(a, b):
        return opts.feel if opts.feel in ("straight", "triplet") else groove_feel(an, grid, a, b)

    hooks = {
        "feel": feel_fn,
        "hits": lambda a, b, src, fl: groove_hits(an, grid, a, b, src, fl),
        "drums": lambda a, b: bool(len(perc[a:b]) and np.percentile(perc[a:b], 75) > drums_thr),
    }
    # the soloist sings in the ensemble's register (a TTBB group's soloist is a man, SSAA a woman)
    med = float(np.median([n.midi for n in solo])) if solo else 67.0
    shift = 12 if (ens.solo == "high" and med < 60) else -12 if (ens.solo == "low" and med >= 62) else 0
    if shift:
        for n in notes:
            n.midi += shift
        med += shift
    solo_clef = "treble" if med >= 60 else "treble8vb"
    sections = plan_sections(parts, style, opts.level, grid, solo, inst, hooks, vp=opts.vp)
    lift = apply_key_lift(sections, chart, solo, inst, keys, grid, style, opts.key_lift,
                          solo_ceiling=81 if solo_clef == "treble" else 69)
    events = build_events(sections, chart, keys, grid, ens, solo)
    if events:                                  # let the final chord ring to the end of its bar
        last_sec = events[-1].section
        for e in events:
            if e.section == last_sec and e.start >= events[-1].start - 1e-6:
                e.end = total_beats
                e.mask = (e.mask[0] or sections[last_sec].texture != "hum", True, True, True)
    voice_events(events, ens)
    choir = events_to_parts(events, sections, total_beats, ens, opts.level, m)
    marks = ear_candy(choir, sections, chart, keys, solo, ens, grid, opts.level, style, lift, vp=opts.vp)
    fixed = repair(choir, sections, chart, ens)
    if fixed:
        log(f"Proof-read the choir parts: fixed {fixed} spot(s).")
    add_lyrics(choir, sections)
    solo_pn = solo_part(solo, total_beats)

    title = opts.title or os.path.splitext(os.path.basename(audio_path))[0].replace("_", " ").title()
    log("Writing MusicXML…")
    write_musicxml(out_path, title, keys, m, an.tempo, choir, solo_pn, chart, sections, solo_clef, style,
                   ens, marks, subtitle=f"{opts.level} level")

    km = KeyMap(keys)
    bars = []
    for b in range(n_bars):
        chs = [km.at(s.start).chord_symbol(s.chord).replace("-", "b") for s in chart
               if s.start < (b + 1) * m and s.end > b * m and not s.chord.is_none]
        bars.append(" ".join(dict.fromkeys(chs)) or "–")
    key_changes = [{"bar": int(k.start // m) + 1, "key": km.at(k.start).key_name(),
                    "source": "added by the arranger" if k.lifted else ("in the recording" if i else "start")}
                   for i, k in enumerate(keys)]
    summary = {
        "title": title,
        "key": km.at(0).key_name(),
        "key_changes": key_changes,
        "tempo_bpm": round(an.tempo, 1),
        "time_signature": f"{m}/4",
        "style": style,
        "ensemble": ens.name,
        "level": opts.level,
        "ear_candy": [{"bar": int(t // m) + 1, "what": w} for t, w in sorted(marks.candy, key=lambda x: x[0])],
        "style_evidence": style_feats,
        "bars": n_bars,
        "solo_notes": len(solo),
        "solo_voice": ("high (treble clef)" if solo_clef == "treble" else "low (tenor clef)") +
                      (f", moved {'up' if shift > 0 else 'down'} an octave for {ens.name}" if shift else ""),
        "sections": [{"bars": f"{int(s.start // m) + 1}-{int(s.end // m)}", "label": s.title,
                      "choir": TEXTURE_WORDS[s.texture], "dynamic": s.dynamic, "vowel": s.vowel,
                      "bass": "rhythmic bass line" if s.bass_mode == "groove" else "sustained bass",
                      "feel": s.feel, "note": s.note} for s in sections],
        "key_lift": None if lift is None else {
            "bar": lift["bar"], "semitones": lift["semitones"],
            "from": KeyMap([KeySeg(0, lift["from"])]).at(0).key_name(),
            "to": KeyMap([KeySeg(0, lift["to"])]).at(0).key_name(),
            "pivot_chord": KeyMap([KeySeg(0, lift["to"])]).at(0).chord_symbol(lift["pivot"]).replace("-", "b")},
        "chords_by_bar": bars,
        "output": out_path,
    }
    log("Done.")
    return summary


def _dedupe_keys(keys: list[KeySeg]) -> list[KeySeg]:
    out: list[KeySeg] = []
    for k in sorted(keys, key=lambda k: k.start):
        if out and (k.key == out[-1].key):
            continue
        if out and abs(k.start - out[-1].start) < 1e-9:
            out[-1] = k
            continue
        out.append(k)
    if out:
        out[0].start = 0.0
    return out
