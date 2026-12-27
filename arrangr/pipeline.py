"""One call: audio file in, a cappella (Solo +) SATB / SSAA / TTBB MusicXML out."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass

import numpy as np

from .analysis import Chord, Key, analyze
from .arrange import (LEVELS, TEXTURE_WORDS, Marks, add_lyrics, apply_key_lift, build_events, ear_candy,
                      events_to_parts, plan_sections, repair, solo_part, voice_events)
from .ensemble import ENSEMBLES
from .genres import GENRE_NAMES, Style, normalize_genre
from .modulation import anchor_key_changes
from .topline import top_voice
from .score import KeyMap, write_musicxml
from .structure import (Part, band_chroma, bar_features, bar_melody, bar_pitch, detect_genre, genre_features, groove_feel, groove_hits,
                        label_parts, segment_bars)
from .lyrics import Word, align_lines, align_words, split_at_words, read_lyrics_file, syllables, to_beats, transcribe_words
from .transcribe import (KeySeg, Note, chord_chart, gate_solo, key_segments, make_grid, rap_sections,
                         transcribe_melody)


@dataclass
class Options:
    beats_per_bar: int | None = None       # None = detect (3 or 4)
    ensemble: str = "SATB"                 # SATB | SSAA | TTBB
    level: str = "medium"                  # easy | medium | advanced (how much colour / ear candy)
    feel: str = "auto"                     # auto | straight | triplet (the band's groove)
    vp: bool = False                       # write a vocal-percussion (beatbox) part
    genre: str = "auto"                    # auto | hiphop | pop | rock | rnb | latin | country | edm
    solo: bool = True                      # False: no soloist, the top choir voice sings the tune
    key_lift: str = "auto"                 # auto | off | 1 | 2  (final chorus up N semitones)
    chord_rhythm: str = "auto"             # auto | song | simple
    solo_gating: str = "auto"              # auto | off
    solo_start_seconds: float | None = None
    transpose: int = 0                     # semitones, applied to everything
    title: str | None = None
    style: str | None = None               # deprecated name for `genre` (Arrangr <= 6)
    lyrics: str = "auto"                   # auto (speech recognition if installed) | off | path to .txt / .lrc
    whisper_model: str = "base"            # tiny | base | small | medium (bigger = better words, slower)
    language: str | None = None            # e.g. "en"; None = detect


def _analyze_cached(path, beats_per_bar, log):
    """analyze(); developers can set ARRANGR_CACHE=<dir> to reuse analyses between runs."""
    cache = os.environ.get("ARRANGR_CACHE")
    if not cache:
        return analyze(path, beats_per_bar=beats_per_bar, log=log)
    import hashlib
    import pickle
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{beats_per_bar}".encode()).hexdigest()[:16]
    fn = os.path.join(cache, key + ".pkl")
    if os.path.exists(fn):
        with open(fn, "rb") as fh:
            return pickle.load(fh)
    an = analyze(path, beats_per_bar=beats_per_bar, log=log)
    os.makedirs(cache, exist_ok=True)
    with open(fn, "wb") as fh:
        pickle.dump(an, fh)
    return an


def _swing_map(an, grid) -> np.ndarray:
    """Per bar: does the band play in triplets / shuffle around here?  (8-bar windows)"""
    n = grid.n_bars
    out = np.zeros(n, bool)
    for a in range(0, n, 4):
        try:
            out[a:a + 4] = groove_feel(an, grid, max(0, a - 2), min(n, a + 6)) == "triplet"
        except Exception:
            pass
    return out


def _fallback_spans(n_bars: int) -> list[tuple[int, int]]:
    spans, a = [], 0
    while a < n_bars:
        b = min(n_bars, a + 8)
        if n_bars - b < 4:
            b = n_bars
        spans.append((a, b))
        a = b
    return spans


def _fallback_parts(spans, sung) -> list[Part]:
    """Plain verse / chorus alternation when the structure can't be worked out."""
    parts, v, c = [], 0, 0
    for i, (a, b) in enumerate(spans):
        if i == 0 and not sung[i]:
            parts.append(Part(a, b, "I", "intro", 1, False))
            continue
        if i == len(spans) - 1 and not sung[i]:
            parts.append(Part(a, b, "O", "outro", 1, False))
            continue
        if (v + c) % 2 == 0:
            v += 1
            parts.append(Part(a, b, "A", "verse", v, bool(sung[i])))
        else:
            c += 1
            parts.append(Part(a, b, "B", "chorus", c, bool(sung[i])))
    ch = [p for p in parts if p.role == "chorus"]
    if len(ch) > 1:
        ch[-1].final = True
    return parts


def _mode_for(feats: dict, genre: str) -> str:
    if feats["meter"] == 3:
        return "waltz"
    if feats["drums"] < 0.09:
        return "ballad" if feats["tempo"] < 92 else "unplugged"
    if feats["tempo"] < 76 and genre in ("pop", "country"):
        return "ballad"
    return "band"


TOP_WORDS = {"halo": " + halo above the solo", "below": " + harmony under the solo",
             "stabs": " (top voice on the stabs too; the solo alone on the tune)",
             "double": " (top voice doubles the solo)"}


def run(audio_path: str, out_path: str, opts: Options | None = None, log=print) -> dict:
    opts = opts or Options()
    want_genre = normalize_genre(opts.genre if opts.genre not in (None, "auto") else opts.style)
    an = _analyze_cached(audio_path, opts.beats_per_bar, log)
    grid = make_grid(an)
    m = grid.beats_per_bar
    chart = chord_chart(an, grid, opts.chord_rhythm)
    if not chart or all(s.chord.is_none for s in chart):
        raise ValueError("No harmony could be detected in this recording.")
    keys = key_segments(an, grid)

    log("Transcribing the melody…")
    swing = _swing_map(an, grid)
    notes = transcribe_melody(an, grid, keys, chart, swing=lambda b: bool(swing[b]) if 0 <= b < len(swing) else False,
                              feel=opts.feel)

    # pitched talking before the music (a spoken intro, a sample) isn't a tune: keep only notes
    # from one bar before the first chord on (a pickup into the song survives)
    first_chord = min(s.start for s in chart if not s.chord.is_none)
    spoken = [n for n in notes if n.start < first_chord - m]
    if spoken:
        notes = [n for n in notes if n.start >= first_chord - m]
        log(f"(ignored {len(spoken)} pitched sound(s) before the music starts: a spoken intro?)")
    # drop empty bars before the music starts so sections line up with the song's bars
    first = min([first_chord] + [n.start for n in notes])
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
        swing = swing[lead // m:]
    chart = [s for s in chart if s.end > 0]
    last = max([s.end for s in chart if not s.chord.is_none] + [n.start + n.dur for n in notes])
    total_beats = float(np.ceil(last / m) * m)
    n_bars = int(total_beats // m)
    chart = [s for s in chart if s.start < total_beats]
    keys = _dedupe_keys([k for k in keys if k.start < total_beats])
    i0 = grid.an_index(0)                      # when bar 1 starts in the recording
    ibi = float(np.mean(np.diff(an.beat_times)))
    bar1_time = float(an.beat_times[i0]) if 0 <= i0 < len(an.beat_times) else float(an.beat_times[0] + i0 * ibi)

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
    mel, mel_pitch = bar_melody(notes, m, n_bars), bar_pitch(notes, m, n_bars)
    try:
        spans = segment_bars(chroma, mf, energy, perc, vocal, mel=mel, mel_pitch=mel_pitch)
    except Exception as e:                      # never let one stage sink the whole arrangement
        log(f"(structure detection failed: {e}; using 8-bar sections)")
        spans = _fallback_spans(n_bars)
    solo_start_beat = float(grid.time_to_beat(opts.solo_start_seconds)) if opts.solo_start_seconds is not None else None
    solo, inst, sung, _ = gate_solo(notes, [(a * m, e * m) for a, e in spans], m,
                                    mode=opts.solo_gating, solo_start_beat=solo_start_beat)
    if not solo:                    # nothing looked sung: the soloist takes the whole tune
        solo, inst = notes, []
        sung = np.ones(len(spans), bool)
    try:
        parts = label_parts(spans, chroma, energy, sung, bar_pitch(solo, m, n_bars), mel=bar_melody(solo, m, n_bars))
        if not parts:
            raise ValueError("no sections")
    except Exception as e:
        log(f"(section labelling failed: {e}; using a plain verse / chorus plan)")
        parts = _fallback_parts(spans, sung)
    # ---- rap: sections where the voice slides and never settles on a pitch
    try:
        flags = rap_sections(an, grid, solo, [p.beats(m) for p in parts])
        for p, f in zip(parts, flags):
            p.rap = bool(f and p.sung)
    except Exception as e:
        log(f"(rap detection skipped: {e})")
    rap_spans = [p.beats(m) for p in parts if p.rap]
    if rap_spans:
        log("Rap verse(s) at bar(s) " + ", ".join(f"{p.start_bar + 1}-{p.end_bar}" for p in parts if p.rap)
            + ": written as rhythm (x noteheads).")

    # ---- lyrics
    lyr = {"source": None}
    first_beat = min(s.start for s in chart if not s.chord.is_none) - m
    if opts.lyrics and opts.lyrics != "off":
        try:
            if opts.lyrics != "auto":
                lines, times = read_lyrics_file(opts.lyrics)
                lyr = {"source": "file", **align_lines(lines, times, [n for n in solo if not _in(n.start, rap_spans)],
                                                       grid.time_to_beat)}
            else:
                words = transcribe_words(audio_path, opts.whisper_model, opts.language, log)
                if words is None:
                    log("(no lyrics: `pip install faster-whisper` to have Arrangr write the words under the solo)")
                    lyr = {"source": None, "hint": "pip install faster-whisper"}
                else:
                    wb = [w for w in to_beats(words, grid.time_to_beat) if w.start >= first_beat]
                    if rap_spans:                      # rap rhythm straight from the words
                        solo = _rap_from_words(solo, wb, rap_spans, m)
                    solo = split_at_words(solo, wb)    # a new word on a held note is a re-attack
                    lyr = {"source": "speech recognition", **align_words(wb, solo)}
        except Exception as e:
            log(f"(lyrics skipped: {type(e).__name__}: {e})")
    for n in solo:
        if _in(n.start, rap_spans):
            n.rap = True

    # a modulation in the recording happens at a section start: snap detected changes to one
    for k in keys[1:]:
        near = [p.start_bar * m for p in parts if abs(p.start_bar * m - k.start) <= 2 * m]
        if near:
            k.start = float(min(near, key=lambda b: abs(b - k.start)))
    keys = _dedupe_keys(keys)

    feats = genre_features(an, grid, n_bars, chart, solo)
    genre, mode, scores = detect_genre(feats)
    if want_genre:
        genre, mode = want_genre, _mode_for(feats, want_genre)
    style = Style(genre, mode, swing=bool(swing.any()))
    log(f"Genre: {style.name}.  Form: " + " | ".join(p.title() for p in parts))

    ens = ENSEMBLES[opts.ensemble.upper()]
    who = f"solo + {ens.name}" if opts.solo else ens.name
    log(f"Arranging for {who} ({opts.level})…")
    drums_thr = 0.09

    def feel_fn(a, b):
        return opts.feel if opts.feel in ("straight", "triplet") else groove_feel(an, grid, a, b)

    hooks = {
        "feel": feel_fn,
        "hits": lambda a, b, src, fl: groove_hits(an, grid, a, b, src, fl),
        "drums": lambda a, b: bool(len(perc[a:b]) and np.percentile(perc[a:b], 75) > drums_thr),
        "envelope": lambda a, b: _section_envelope(an, grid, a, b),
    }
    # the soloist sings in the ensemble's register (a TTBB group's soloist is a man, SSAA a woman)
    med = float(np.median([n.midi for n in solo])) if solo else 67.0
    shift = 12 if (ens.solo == "high" and med < 60) else -12 if (ens.solo == "low" and med >= 62) else 0
    if shift and opts.solo:
        for n in notes:
            n.midi += shift
        med += shift
    else:
        shift = 0
    # a "melody" note far below or above everything else the singer does is the tracker following
    # the bass (in a breakdown) or a whistle partial: no soloist sings it
    if solo:
        keep = {id(n) for n in solo if n.rap or med - 17 <= n.midi <= med + 19}
        stray = [n for n in solo if id(n) not in keep]
        if stray:
            solo[:] = [n for n in solo if id(n) in keep]
            gone = {id(n) for n in stray}
            notes[:] = [n for n in notes if id(n) not in gone]
    solo_clef = "treble" if med >= 60 else "treble8vb"
    sections = plan_sections(parts, style, opts.level, grid, solo, inst, hooks, vp=opts.vp, tune_top=not opts.solo,
                             solo_present=opts.solo)
    lift_why: dict = {}
    lift = apply_key_lift(sections, chart, solo, inst, keys, grid, style, opts.key_lift,
                          solo_ceiling=(81 if solo_clef == "treble" else 69) if opts.solo else ens.voices[0].hi + 12,
                          tune_range=None if opts.solo else (ens.voices[0].lo, ens.voices[0].hi), why=lift_why)
    for n in solo:                              # rap is rhythm: one line of the staff
        if n.rap:
            n.midi = 71 if solo_clef == "treble" else 59
    sung_solo = [n for n in solo if not n.rap]
    events = build_events(sections, chart, keys, grid, ens, sung_solo)
    if events:                                  # let the final chord ring to the end of its bar
        last_sec = events[-1].section
        for e in events:
            if e.section == last_sec and e.start >= events[-1].start - 1e-6:
                e.end = total_beats
                e.mask = (e.mask[0] or sections[last_sec].texture != "hum", True, True, True)
    voice_events(events, ens)
    choir = events_to_parts(events, sections, total_beats, ens, opts.level, m)
    top_dyns = []
    if opts.solo:
        backup = copy.deepcopy(choir)
        try:
            # the soloist owns the tune: the top voice floats a halo or harmonizes underneath
            top_dyns = top_voice(choir, sections, chart, sung_solo, ens, opts.level)
        except Exception as e:
            log(f"(kept the plain top voice: {type(e).__name__}: {e})")
            choir[:] = backup
    backup = copy.deepcopy(choir)
    try:
        marks = ear_candy(choir, sections, chart, keys, sung_solo, ens, grid, opts.level, style, lift, vp=opts.vp,
                          solo_present=opts.solo)
    except Exception as e:
        log(f"(skipped the ear candy: {type(e).__name__}: {e})")
        choir[:] = backup
        marks = Marks()
    marks.dyns.extend(top_dyns)
    backup = copy.deepcopy(choir)
    modulations = []
    try:
        # every new key gets a pitch anchor: a held common tone, and a bass walk into an added lift
        modulations = anchor_key_changes(choir, sections, chart, keys, lift, ens, grid, opts.solo, marks)
    except Exception as e:
        log(f"(skipped the key-change anchors: {type(e).__name__}: {e})")
        choir[:] = backup
    backup = copy.deepcopy(choir)
    try:
        fixed = repair(choir, sections, chart, ens)
        if fixed:
            log(f"Proof-read the choir parts: fixed {fixed} spot(s).")
    except Exception as e:
        log(f"(skipped the proof-reading pass: {type(e).__name__}: {e})")
        choir[:] = backup
    add_lyrics(choir, sections)
    solo_name = "Solo"
    if opts.solo:
        solo_pn = solo_part(solo, total_beats)
    elif any(n.rap for n in solo):              # no soloist, but somebody has to rap the verses
        solo_pn, solo_name = solo_part([n for n in solo if n.rap], total_beats), "Rap"
    else:
        solo_pn = None

    title = opts.title or os.path.splitext(os.path.basename(audio_path))[0].replace("_", " ").title()
    log("Writing MusicXML…")
    write_musicxml(out_path, title, keys, m, an.tempo, choir, solo_pn, chart, sections, solo_clef, style.name,
                   ens, marks, subtitle=f"{opts.level} level", solo_name=solo_name)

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
        "genre": style.genre,
        "genre_name": style.name,
        "genre_chosen_by": "you" if want_genre else "detected",
        "genre_scores": {GENRE_NAMES[k]: v for k, v in sorted(scores.items(), key=lambda kv: -kv[1])},
        "style": style.name,
        "ensemble": ens.name,
        "solo": opts.solo,
        "level": opts.level,
        "ear_candy": [{"bar": int(t // m) + 1, "what": w} for t, w in sorted(marks.candy, key=lambda x: x[0])],
        "style_evidence": feats,
        "bars": n_bars,
        "bar1_time": round(bar1_time, 3),
        "solo_notes": len(solo),
        "lyrics": lyr,
        "rap_sections": [f"{p.start_bar + 1}-{p.end_bar}" for p in parts if p.rap],
        "triplet_notes": int(sum(abs(n.start * 4 - round(n.start * 4)) > 1e-3 for n in solo)),
        "solo_voice": ("none: the top voice sings the tune" if not opts.solo else
                       ("high (treble clef)" if solo_clef == "treble" else "low (tenor clef)") +
                       (f", moved {'up' if shift > 0 else 'down'} an octave for {ens.name}" if shift else "")),
        "sections": [{"bars": f"{int(s.start // m) + 1}-{int(s.end // m)}", "label": s.title,
                      "choir": ("backbeat stabs" if s.top == "stabs" else TEXTURE_WORDS[s.texture]) +
                               (" + the tune on top" if s.tune_top else "") +
                               TOP_WORDS.get(s.top, ""),
                      "dynamic": s.dynamic, "vowel": s.vowel,
                      "bass": "rhythmic bass line" if s.bass_mode == "groove" else "sustained bass",
                      "feel": s.feel, "note": s.note} for s in sections],
        "key_lift": None if lift is None else {
            "bar": lift["bar"], "semitones": lift["semitones"],
            "from": KeyMap([KeySeg(0, lift["from"])]).at(0).key_name(),
            "to": KeyMap([KeySeg(0, lift["to"])]).at(0).key_name(),
            "pivot_chord": KeyMap([KeySeg(0, lift["to"])]).at(0).chord_symbol(lift["pivot"]).replace("-", "b")},
        "key_change_anchors": modulations,
        "key_lift_skipped": None if lift else lift_why.get("reason"),
        "chords_by_bar": bars,
        "output": out_path,
    }
    # one row per section: halves of a verse arranged the same way read as one span
    rows = []
    for r in summary["sections"]:
        q = rows[-1] if rows else None
        if q and all(q[k] == r[k] for k in ("label", "choir", "dynamic", "bass", "feel")) and not r["note"]:
            q["bars"] = q["bars"].split("-")[0] + "-" + r["bars"].split("-")[1]
            continue
        rows.append(dict(r))
    summary["sections"] = rows
    log("Done.")
    return summary


def _section_envelope(an, grid, a_bar: int, b_bar: int) -> tuple[float, float]:
    """Median sustain of the band's chords and of the bass over these bars (0 = short .. 1 = held)."""
    m = grid.beats_per_bar
    idx = [grid.an_index(b) for b in range(a_bar * m, b_bar * m)]
    idx = [i for i in idx if 0 <= i < len(an.beat_times)]

    def med(x, dflt):
        if x is None or not idx:
            return dflt
        v = x[idx]
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) >= 3 else dflt
    return med(an.beat_comp_sustain, 0.5), med(an.beat_bass_sustain, 0.5)


def _in(t, spans) -> bool:
    return any(a - 1e-6 <= t < b - 1e-6 for a, b in spans)


def _rap_from_words(solo: list[Note], words: list[Word], spans, m: int) -> list[Note]:
    """Inside rap sections the rhythm comes from the words: each word's syllables are spread
    over its duration on the 16th grid (the pitch tracker can't follow a rapped line)."""
    keep = [n for n in solo if not _in(n.start, spans)]
    new: list[Note] = []
    for w in words:
        if not _in(w.start, spans):
            continue
        syl = syllables(w.text)
        step = max(0.25, (w.end - w.start) / len(syl))
        for k, sy in enumerate(syl):
            t = round((w.start + k * step) * 4) / 4
            if new and t <= new[-1].start + 1e-6:
                t = new[-1].start + 0.25
            new.append(Note(t, 0.25, 59, 1.0, rap=True))
    for a, b in zip(new, new[1:]):
        a.dur = max(0.25, min(1.0, b.start - a.start))
    return sorted(keep + new, key=lambda n: n.start) if new else solo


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
