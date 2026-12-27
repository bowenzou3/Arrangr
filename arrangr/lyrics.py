"""Lyrics for the solo line.

Three sources, best first:
  1. Speech recognition with word timings (faster-whisper, or openai-whisper), if installed:
       pip install faster-whisper          (downloads a ~140 MB model the first time)
  2. A lyrics file you supply (--lyrics words.txt): plain text, one sung line per line, or an .lrc
     file with [mm:ss.xx] time tags.  Plain lines are laid onto the sung phrases in order.
  3. Nothing: the solo is written without words.

Words are split into syllables (pyphen if installed, else a vowel-group rule) and laid onto the
solo's notes:
  * one syllable per note; extra notes inside a word are a melisma on its last syllable;
  * if a word has more syllables than notes, the leftovers share the word's last note;
  * syllabic begin / middle / end is written so notation programs draw the hyphens.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

VOWELS = "aeiouyAEIOUY"


@dataclass
class Word:
    text: str
    start: float          # seconds (or beats after to_beats)
    end: float
    prob: float = 1.0


# --------------------------------------------------------------------------
# Speech recognition
# --------------------------------------------------------------------------
def transcribe_words(audio_path: str, model_size: str = "base", language: str | None = None,
                     log=print) -> list[Word] | None:
    """Words with start/end times in seconds, or None when no recognizer is installed."""
    try:
        from faster_whisper import WhisperModel          # type: ignore
    except ImportError:
        WhisperModel = None
    if WhisperModel is not None:
        log(f"Listening for the lyrics (faster-whisper, '{model_size}' model)…")
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(audio_path, word_timestamps=True, vad_filter=True, language=language)
        out = []
        for seg in segments:
            for w in (seg.words or []):
                txt = w.word.strip()
                if txt:
                    out.append(Word(txt, float(w.start), float(w.end), float(getattr(w, "probability", 1.0))))
        return out
    try:
        import whisper                                     # type: ignore
    except ImportError:
        return None
    log(f"Listening for the lyrics (whisper, '{model_size}' model)…")
    model = whisper.load_model(model_size)
    r = model.transcribe(audio_path, word_timestamps=True, language=language)
    out = []
    for seg in r.get("segments", []):
        for w in seg.get("words", []):
            txt = str(w.get("word", "")).strip()
            if txt:
                out.append(Word(txt, float(w["start"]), float(w["end"]), float(w.get("probability", 1.0))))
    return out


# --------------------------------------------------------------------------
# Syllables
# --------------------------------------------------------------------------
_pyphen = None


def syllables(word: str) -> list[str]:
    """'passionfruit' -> ['pas', 'sion', 'fruit'].  Punctuation stays on the ends."""
    global _pyphen
    m = re.match(r"^([^\w']*)([\w']+)([^\w']*)$", word)
    if not m:
        return [word]
    pre, core, post = m.groups()
    parts = None
    try:
        if _pyphen is None:
            import pyphen                                   # type: ignore
            _pyphen = pyphen.Pyphen(lang="en_US")
        parts = _pyphen.inserted(core).split("-")
    except Exception:
        parts = None
    if not parts or len(parts) == 1 and len(core) > 6:
        parts = _vowel_groups(core)
    parts = [p for p in parts if p]
    parts[0] = pre + parts[0]
    parts[-1] = parts[-1] + post
    return parts


def _vowel_groups(w: str) -> list[str]:
    """Fallback: one syllable per vowel group (a silent final 'e' doesn't count)."""
    groups = [m.start() for m in re.finditer(r"[aeiouy]+", w.lower())]
    if len(groups) > 1 and w.lower().endswith("e") and not w.lower().endswith(("le", "ee")):
        groups = groups[:-1]
    if len(groups) <= 1:
        return [w]
    cuts = []
    for g in groups[1:]:
        c = g
        # give one consonant to the next syllable ("ba-by", "lov-ing" -> "lo-ving")
        if c - 1 > 0 and w[c - 1].lower() not in VOWELS:
            c -= 1
        cuts.append(c)
    parts, a = [], 0
    for c in cuts:
        if c > a:
            parts.append(w[a:c])
            a = c
    parts.append(w[a:])
    return parts


# --------------------------------------------------------------------------
# Laying words onto notes
# --------------------------------------------------------------------------
def to_beats(words: list[Word], time_to_beat) -> list[Word]:
    out = []
    for w in words:
        a, b = float(time_to_beat(w.start)), float(time_to_beat(w.end))
        if np.isfinite(a) and np.isfinite(b):
            out.append(Word(w.text, a, max(b, a + 0.05), w.prob))
    return out


def _set(notes, idx: list[int], sylls: list[str]):
    """Put a word's syllables on these notes (with syllabic marks)."""
    k, s = len(idx), len(sylls)
    if k == 0:
        return
    if s > k:                                      # more syllables than notes: share the last note
        sylls = sylls[:k - 1] + ["".join(sylls[k - 1:])]
        s = k
    for j in range(s):
        n = notes[idx[j]]
        n.lyric = sylls[j]
        n.syllabic = "single" if s == 1 else ("begin" if j == 0 else "end" if j == s - 1 else "middle")
    for j in range(s, k):                          # melisma on the last syllable
        notes[idx[j]].lyric = None
        notes[idx[j]].syllabic = None


def split_at_words(notes, words: list[Word], grid_step: float = 0.25) -> list:
    """A word that starts in the middle of a held note is a re-attack the pitch tracker merged
    (reverb, repeated notes): split the note there.  Returns the new note list."""
    import copy
    notes = sorted(notes, key=lambda n: n.start)
    out = []
    starts = sorted(w.start for w in words)
    for n in notes:
        cuts = [round(t / grid_step) * grid_step for t in starts
                if n.start + 0.2 < t < n.start + n.dur - 0.2]
        cuts = sorted(set(c for c in cuts if n.start + 1e-6 < c < n.start + n.dur - 1e-6))
        if not cuts or getattr(n, "rap", False):
            out.append(n)
            continue
        edges = [n.start] + cuts + [n.start + n.dur]
        for a, b in zip(edges, edges[1:]):
            m = copy.copy(n)
            m.start, m.dur = a, b - a
            out.append(m)
    return out


def align_words(words: list[Word], notes, early: float = 0.3) -> dict:
    """words in beats; notes: the solo's Note objects (sorted).  Sets n.lyric / n.syllabic.
    A note belongs to the word sounding when it starts (a word may start a little before its
    first note: singers' consonants come early)."""
    notes = sorted(notes, key=lambda n: n.start)
    owner = [-1] * len(notes)
    wi = 0
    for i, n in enumerate(notes):
        while wi < len(words) and words[wi].end <= n.start - 1e-6:
            wi += 1
        for j in (wi, wi + 1):
            if j < len(words) and words[j].start - early <= n.start < max(words[j].end, words[j].start + 0.25):
                owner[i] = j
                break
    placed = set()
    for j, w in enumerate(words):
        idx = [i for i in range(len(notes)) if owner[i] == j]
        if not idx:
            # a word the note-finder missed: the nearest note without words, within half a beat
            free = [i for i in range(len(notes)) if owner[i] == -1 and abs(notes[i].start - w.start) <= 0.5]
            if free:
                i = min(free, key=lambda i: abs(notes[i].start - w.start))
                owner[i] = j
                idx = [i]
        if idx:
            _set(notes, idx, syllables(w.text))
            placed.add(j)
    return {"words": len(words), "placed": len(placed), "notes_with_words": sum(o >= 0 for o in owner)}


def phrases(notes, gap: float = 1.0, held: float = 2.0) -> list[list[int]]:
    """Indices of the solo's phrases: a rest of `gap` beats or more, or a held note of `held`
    beats or more (a phrase ends on a long note), ends a phrase."""
    out, cur = [], []
    for i, n in enumerate(notes):
        prev = notes[cur[-1]] if cur else None
        if prev is not None and (n.start - (prev.start + prev.dur) >= gap - 1e-6 or prev.dur >= held - 1e-6):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def read_lyrics_file(path: str) -> tuple[list[str], list[float | None]]:
    """Lines of text, and each line's time in seconds when the file is .lrc ([mm:ss.xx] tags)."""
    lines, times = [], []
    for raw in open(path, encoding="utf-8", errors="replace"):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m = re.match(r"^\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$", raw)
        if m:
            if not m.group(3):
                continue
            times.append(int(m.group(1)) * 60 + float(m.group(2)))
            lines.append(m.group(3))
        elif re.match(r"^\[[a-z]+:.*\]$", raw):           # .lrc header ([ar: ...])
            continue
        else:
            times.append(None)
            lines.append(raw)
    return lines, times


def align_lines(lines: list[str], times: list, notes, time_to_beat=None) -> dict:
    """A lyrics file without word timings.  Each line starts at a phrase start (the next one
    after the previous line, or with .lrc times the phrase starting nearest after the line's
    time) and takes one note per syllable from there; if the singer runs out of notes in the
    song, the leftover syllables share the last note."""
    notes = sorted(notes, key=lambda n: n.start)
    starts = [ph[0] for ph in phrases(notes)]
    used = 0
    nxt = 0                                       # index of the first free note
    for line, t in zip(lines, times):
        cands = [i for i in starts if i >= nxt]
        if t is not None and time_to_beat is not None:
            b = float(time_to_beat(t))
            cands = [i for i in cands if notes[i].start >= b - 1.0]
        if not cands:
            break
        i0 = cands[0]
        words = line.split()
        sylls = [(sy, wi) for wi, w in enumerate(words) for sy in syllables(w)]
        idx = list(range(i0, min(len(notes), i0 + len(sylls))))
        if not idx:
            break
        if len(sylls) > len(idx):                 # squeeze the rest onto the last note
            head = sylls[:len(idx) - 1]
            tail = sylls[len(idx) - 1:]
            sylls = head + [("".join(x for x, _ in tail), tail[0][1])]
        for k, (sy, wi) in enumerate(sylls):
            n = notes[idx[k]]
            n.lyric = sy
            same = [j for j, (_, w2) in enumerate(sylls) if w2 == wi]
            first, last = k == same[0], k == same[-1]
            n.syllabic = "single" if (first and last) else "begin" if first else "end" if last else "middle"
        nxt = idx[len(sylls) - 1] + 1
        used += 1
    return {"lines": len(lines), "placed_lines": used, "phrases": len(starts)}
