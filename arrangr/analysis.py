"""
Audio analysis for Arrangr.

Everything the arranger needs to know about the recording:
  * beat grid (with gaps filled and extended to cover the whole file)
  * meter (3 or 4 beats per bar) and where the downbeats are
  * key (Krumhansl-Schmuckler profile + chord-function evidence), plus a key per beat
    from an HMM over 24 keys so real modulations (e.g. a last chorus up a step) are found
  * chord per beat (template matching + bass + HMM/Viterbi smoothing)
  * predominant melody (harmonic-summation salience -> pitch contours -> vibrato-aware
    contour selection), with sub-semitone pitch so a voice can be told from a piano
  * groove (onset strength on every 16th), percussive share and timbre per beat,
    used for structure and style detection

Only numpy / scipy / librosa are used, so it installs anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import librosa

SR = 22050
HOP = 512

PC_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# --------------------------------------------------------------------------
# Chord vocabulary
# --------------------------------------------------------------------------
# intervals above the root; the voicing engine later decides what to double
CHORD_QUALITIES = {
    "":     (0, 4, 7),        # major
    "m":    (0, 3, 7),        # minor
    "7":    (0, 4, 7, 10),    # dominant 7
    "m7":   (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "dim":  (0, 3, 6),
    "sus4": (0, 5, 7),
}

# Krumhansl-Kessler key profiles
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class Chord:
    root: int            # pitch class 0-11, -1 for "no chord"
    quality: str         # key into CHORD_QUALITIES

    @property
    def is_none(self) -> bool:
        return self.root < 0

    def pcs(self) -> list[int]:
        if self.is_none:
            return []
        return [(self.root + i) % 12 for i in CHORD_QUALITIES[self.quality]]

    def __eq__(self, other) -> bool:
        return isinstance(other, Chord) and self.root == other.root and self.quality == other.quality

    def __hash__(self):
        return hash((self.root, self.quality))

    def label(self) -> str:
        return "N" if self.is_none else PC_NAMES_SHARP[self.root] + self.quality


def _build_chord_list() -> list[Chord]:
    chords = [Chord(r, q) for q in CHORD_QUALITIES for r in range(12)]
    chords.append(Chord(-1, ""))
    return chords


CHORDS = _build_chord_list()


@dataclass(frozen=True)
class Key:
    tonic: int     # pitch class
    mode: str      # "major" | "minor"

    def scale_pcs(self) -> list[int]:
        steps = (0, 2, 4, 5, 7, 9, 11) if self.mode == "major" else (0, 2, 3, 5, 7, 8, 10)
        return [(self.tonic + s) % 12 for s in steps]

    def leading_tone(self) -> int:
        return (self.tonic + 11) % 12

    def diatonic_chords(self) -> dict[Chord, float]:
        """Chords that belong to the key, with a weight for how 'central' they are."""
        t = self.tonic
        if self.mode == "major":
            table = [(0, "", 1.0), (5, "", 0.9), (7, "", 0.9), (7, "7", 0.9), (9, "m", 0.8),
                     (2, "m", 0.7), (4, "m", 0.6), (11, "dim", 0.4), (0, "maj7", 0.6),
                     (5, "maj7", 0.6), (2, "m7", 0.6), (9, "m7", 0.6), (4, "m7", 0.5),
                     (2, "sus4", 0.4), (7, "sus4", 0.5), (0, "sus4", 0.4), (9, "sus4", 0.3)]
        else:
            # natural-minor v / v7 are as common as the harmonic-minor V7 in pop, hip-hop and R&B
            table = [(0, "m", 1.0), (5, "m", 0.8), (7, "", 0.8), (7, "7", 0.75), (7, "m", 0.7),
                     (7, "m7", 0.6), (8, "", 0.8), (3, "", 0.8), (10, "", 0.7), (10, "7", 0.4),
                     (2, "dim", 0.4), (0, "m7", 0.6), (5, "m7", 0.55), (8, "maj7", 0.5), (3, "maj7", 0.5),
                     (7, "sus4", 0.5)]
        return {Chord((t + r) % 12, q): w for r, q, w in table}

    def label(self) -> str:
        names = (["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"] if self.mode == "major"
                 else ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"])
        return names[self.tonic] + (" major" if self.mode == "major" else " minor")


@dataclass
class Analysis:
    duration: float
    tempo: float
    beat_times: np.ndarray            # seconds, one per beat, covers the whole file
    beats_per_bar: int
    downbeat_phase: int               # index (into beat_times) of the first downbeat
    key: Key
    beat_chords: list[Chord]          # one per beat
    beat_rms_db: np.ndarray           # loudness per beat
    frame_times: np.ndarray           # melody frame times
    melody_midi: np.ndarray           # float MIDI per frame (NaN = unvoiced)
    melody_salience: np.ndarray       # salience of the tracked pitch per frame
    melody_vocal: np.ndarray          # 0..1 vibrato/fluctuation evidence per frame
    onset_env: np.ndarray             # melody-band onset strength per frame
    key_path: list = field(default_factory=list)          # local Key per beat (modulations)
    chord_scores: np.ndarray | None = None                # (n_chords, n_beats) evidence
    chroma_b: np.ndarray | None = None                    # (12, n_beats)
    band_b: np.ndarray | None = None                      # (12, n_beats) the band only (tune turned down)
    mfcc_b: np.ndarray | None = None                      # (13, n_beats) timbre
    beat_sub_onsets: np.ndarray | None = None             # (n_beats, 4) onset strength on 16ths
    beat_comp: np.ndarray | None = None                   # (n_beats, 4) comping-instrument onsets
    beat_comp12: np.ndarray | None = None                 # (n_beats, 12) comping onsets, triplet resolution
    beat_low12: np.ndarray | None = None                  # (n_beats, 12) kick/bass onsets
    beat_perc: np.ndarray | None = None                   # percussive share of energy per beat
    beat_snare12: np.ndarray | None = None                # (n_beats, 12) snare/clap-band onsets
    beat_subbass: np.ndarray | None = None                # share of energy below ~70 Hz (808s, EDM sub)
    beat_flat: np.ndarray | None = None                   # spectral flatness of the mids (distortion)
    beat_comp_sustain: np.ndarray | None = None           # the band's chords: sustain after the attack (0..1)
    beat_comp_noise: np.ndarray | None = None             # the band's chords: noisiness (strum, scratch)
    beat_bass_sustain: np.ndarray | None = None           # the bass: sustain after the attack (0..1)
    debug: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Beats
# --------------------------------------------------------------------------
_TEMPO_DEBUG: list = []


def _choose_tempo(oenv, y, y_perc, t0, bt0):
    """Pick the notated tempo among t0 x {1/2, 2/3, 3/4, 1, 4/3, 3/2, 2}.
    Each candidate is scored on
      * pulse strength: autocorrelation of the onset envelope at one beat,
      * grid fit: the strong onsets must land on a straight 16th grid; landing on a triplet
        grid counts less (a tempo off by 4/3 turns straight 16ths into fake triplets),
      * a broad prior around 118 BPM,
      * a half-time penalty: if the kick or snare keeps hitting half-way between the
        candidate's beats, the real beat is twice as fast (rock, EDM),
      * a bonus for the tracker's own estimate."""
    _TEMPO_DEBUG.clear()
    ac = librosa.autocorrelate(oenv - oenv.mean(), max_size=int(4.5 * SR / HOP))
    ac = ac / (ac[0] + 1e-12)
    fps = SR / HOP

    def ac_at(lag):
        lo, hi = max(2, int(np.floor(lag * 0.97))), min(len(ac) - 2, int(np.ceil(lag * 1.03)))
        return float(max(0.0, ac[lo:hi + 1].max())) if hi > lo else 0.0

    def refine(T):
        lag = fps * 60.0 / T
        lo, hi = int(np.floor(lag * 0.95)), int(np.ceil(lag * 1.05))
        lo, hi = max(2, lo), min(len(ac) - 2, hi)
        if hi <= lo:
            return T, 0.0
        l = lo + int(np.argmax(ac[lo:hi + 1]))
        a_, b_, c_ = ac[l - 1], ac[l], ac[l + 1]
        d = 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_ + 1e-12)
        d = float(np.clip(d, -0.5, 0.5))
        lag = l + d
        # pulse strength: periodic at one beat and at two (a groove repeats every half bar)
        return 60.0 * fps / lag, 0.5 * float(max(b_, 0.0)) + 0.5 * ac_at(2 * lag)

    pk = librosa.util.peak_pick(oenv, pre_max=3, post_max=3, pre_avg=5, post_avg=5, delta=0.3, wait=3)
    if len(pk):
        pk = pk[oenv[pk] >= np.percentile(oenv[pk], 50)]
    pk_t = librosa.frames_to_time(pk, sr=SR, hop_length=HOP)
    lowS = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP, n_mels=12, fmin=30, fmax=160)
    lo_env = librosa.onset.onset_strength(S=librosa.power_to_db(lowS), sr=SR, hop_length=HOP)
    snS = librosa.feature.melspectrogram(y=y_perc, sr=SR, hop_length=HOP, n_mels=32, fmin=150, fmax=4000)
    sn_env = librosa.onset.onset_strength(S=librosa.power_to_db(snS), sr=SR, hop_length=HOP)
    drums = float(np.mean(librosa.feature.rms(y=y_perc)) / (np.mean(librosa.feature.rms(y=y)) + 1e-9))

    def at(env, times):
        fr = np.clip(librosa.time_to_frames(times, sr=SR, hop_length=HOP), 2, len(env) - 3)
        return np.array([env[f - 2:f + 3].max() for f in fr])

    best = None
    for ratio, bonus in ((1, 1.5), (2, 1.0), (0.5, 1.0), (4 / 3, 0.7), (0.75, 0.7), (1.5, 0.7), (2 / 3, 0.7)):
        T, strength = refine(t0 * ratio)
        if not 55 <= T <= 185:
            continue
        if ratio == 1:
            bt, T = bt0, t0
        else:
            _, bf = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, bpm=T, tightness=300)
            bt = librosa.frames_to_time(bf, sr=SR, hop_length=HOP)
        if len(bt) < 8:
            continue
        # grid fit
        i = np.searchsorted(bt, pk_t) - 1
        ok = (i >= 0) & (i < len(bt) - 1)
        fit = 0.5
        if ok.sum() >= 8:
            fr = (pk_t[ok] - bt[i[ok]]) / (bt[i[ok] + 1] - bt[i[ok]])
            d16 = np.min(np.abs(fr[:, None] - np.array([0, .25, .5, .75, 1])[None]), 1)
            d3 = np.min(np.abs(fr[:, None] - np.array([0, 1 / 3, 2 / 3, 1])[None]), 1)
            g16 = float(np.mean(d16 < 0.06))
            g3 = float(np.mean((d3 < 0.06) & (d16 >= 0.06)))
            fit = g16 + 0.6 * g3
        prior = np.exp(-0.5 * (np.log2(T / 118.0) / 0.8) ** 2)
        score = (strength + 0.05) * prior * fit ** 6 * bonus
        mids = 0.5 * (bt[1:] + bt[:-1])
        lor = np.median(at(lo_env, mids)) / (np.median(at(lo_env, bt[:-1])) + 1e-9)
        snr = np.median(at(sn_env, mids)) / (np.median(at(sn_env, bt[:-1])) + 1e-9)
        if drums > 0.08 and max(lor, snr) > 0.8 and 2 * T <= 170:
            score *= 0.3                                  # drums between the beats: we're at half time
        if T < 60:
            score *= 0.5
        _TEMPO_DEBUG.append((round(T, 1), round(strength, 3), round(fit, 2), round(float(prior), 2),
                             round(float(lor), 2), round(float(snr), 2), round(drums, 2), round(score, 4)))
        if best is None or score > best[0]:
            best = (score, T, bt)
    if best is None:
        return t0, bt0
    return best[1], best[2]


def _robust_ibi(bt: np.ndarray) -> float:
    """Beat period: beat times are quantized to analysis frames, so the median interval jumps
    between two frame counts (126 BPM reads as 123 or 129); a trimmed mean is exact."""
    d = np.diff(bt)
    med = float(np.median(d))
    d = d[(d > 0.8 * med) & (d < 1.25 * med)]
    return float(np.mean(d)) if len(d) else med


def _beats(y_perc: np.ndarray, y: np.ndarray, duration: float):
    oenv = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, aggregate=np.median)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP,
                                                 start_bpm=110, tightness=100)
    tempo = float(np.atleast_1d(tempo)[0])
    bt = librosa.frames_to_time(beat_frames, sr=SR, hop_length=HOP)
    if len(bt) >= 8:
        tempo, bt = _choose_tempo(oenv, y, y_perc, tempo, bt)

    # Off-beat lock check: dance music with off-beat stabs can pull the tracker onto the "&"s.
    # Kick drum and bass normally land on the beat, so compare low-end onsets on vs between beats.
    if len(bt) >= 8:
        low = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP, n_mels=12, fmin=30, fmax=160)
        lo_env = librosa.onset.onset_strength(S=librosa.power_to_db(low), sr=SR, hop_length=HOP)

        def low_at(times):
            fr = np.clip(librosa.time_to_frames(times, sr=SR, hop_length=HOP), 2, len(lo_env) - 3)
            return np.array([lo_env[f - 2:f + 3].max() for f in fr])
        mids = 0.5 * (bt[1:] + bt[:-1])
        if np.median(low_at(mids)) > 1.3 * np.median(low_at(bt[:-1])) + 1e-9:
            bt = mids

    if len(bt) < 8:   # essentially no pulse (rubato / a cappella); fall back to a fixed grid
        tempo = tempo if 50 < tempo < 200 else 90.0
        bt = np.arange(0.0, duration, 60.0 / tempo)

    # keep notated tempo in a sensible singing range: halve very fast pulses
    while tempo > 152 and len(bt) > 16:
        bt = bt[::2]
        tempo /= 2

    # fill dropped beats so the grid is regular
    ibi = _robust_ibi(bt)
    filled = [bt[0]]
    for t in bt[1:]:
        gap = t - filled[-1]
        n = int(round(gap / ibi))
        if n >= 2:
            base = filled[-1]
            for k in range(1, n):
                filled.append(base + gap * k / n)
        filled.append(t)
    bt = np.array(filled)

    # extend backwards to time 0 and forwards to the end
    ibi = _robust_ibi(bt)
    head = []
    t = bt[0] - ibi
    while t > -ibi * 0.5:
        head.append(t)
        t -= ibi
    tail = []
    t = bt[-1] + ibi
    while t < duration + ibi * 0.5:
        tail.append(t)
        t += ibi
    bt = np.concatenate([np.array(head[::-1]), bt, np.array(tail)])
    tempo = 60.0 / ibi
    return tempo, bt, oenv


# --------------------------------------------------------------------------
# Chroma features
# --------------------------------------------------------------------------
def _beat_sync(feat: np.ndarray, frame_times: np.ndarray, beat_times: np.ndarray, agg=np.mean):
    """Aggregate frame features into beat spans [beat_i, beat_{i+1})."""
    edges = np.append(beat_times, beat_times[-1] + np.median(np.diff(beat_times)))
    idx = np.searchsorted(frame_times, edges)
    out = np.zeros((feat.shape[0], len(beat_times)))
    for i in range(len(beat_times)):
        a, b = idx[i], max(idx[i + 1], idx[i] + 1)
        a = min(a, feat.shape[1] - 1)
        b = min(b, feat.shape[1])
        if b > a:
            out[:, i] = agg(feat[:, a:b], axis=1)
    return out


def _chroma(y_harm: np.ndarray, mel_midi: np.ndarray | None = None):
    # a recording that isn't tuned to A440 would smear every pitch class across two bins
    tuning = float(librosa.estimate_tuning(y=y_harm, sr=SR, bins_per_octave=36))
    if abs(tuning) < 0.06:
        tuning = 0.0
    C = np.abs(librosa.cqt(y_harm, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1"),
                           n_bins=7 * 36, bins_per_octave=36, tuning=tuning))
    # the sung line is usually the loudest thing in the treble: turn its harmonics down so the
    # chords are heard from the band (the tune still counts a little)
    C_full = C.copy()
    if mel_midi is not None:
        T = min(C.shape[1], len(mel_midi))
        for t in range(T):
            p = mel_midi[t]
            if not np.isfinite(p):
                continue
            for h in range(1, 9):
                k = int(round(3 * (p + 12 * np.log2(h) - 24) - tuning))   # bin of the h-th harmonic
                if 1 <= k < C.shape[0] - 1:
                    C[k - 1:k + 2, t] *= 0.25
    # the bass line's own overtones (its 3rd harmonic is a 5th above, its 5th a major 3rd) would
    # vote for the wrong chord when the bass plays the 5th: find the bass note in each frame and
    # turn its overtones down in the band chroma (the bass chroma keeps them)
    C_bass = C.copy()
    lo = int(2.45 * 36)
    floor = np.percentile(C[:lo], 90)
    for t in range(C.shape[1]):
        k0 = int(np.argmax(C[:lo, t]))
        if C[k0, t] < floor:
            continue
        for h in (3, 5, 6):                      # the octaves (2, 4) are the root itself: keep them
            k = k0 + int(round(36 * np.log2(h)))
            if lo <= k < C.shape[0] - 1:
                C[k - 1:k + 2, t] *= 0.5
    scale = C_full.max() + 1e-9
    full = librosa.feature.chroma_cqt(C=np.log1p(30.0 * C_full / scale), sr=SR, hop_length=HOP,
                                      bins_per_octave=36, n_octaves=7, norm=None)
    C = np.log1p(30.0 * C / scale)
    chroma = librosa.feature.chroma_cqt(C=C, sr=SR, hop_length=HOP, bins_per_octave=36,
                                        n_octaves=7, norm=None)
    # bass: only the lowest ~2.5 octaves (C1..F3)
    Cb = np.log1p(30.0 * C_bass / scale)
    Cb[int(2.45 * 36):, :] = 0
    bass = librosa.feature.chroma_cqt(C=Cb, sr=SR, hop_length=HOP, bins_per_octave=36,
                                      n_octaves=7, norm=None)
    # treble: above ~F3, free of the bass line's own harmonics (a bass on the 5th, as in
    # boom-chick or alternating bass, would otherwise turn D into A or Asus)
    Ct = C.copy()
    Ct[:int(2.45 * 36), :] = 0
    treble = librosa.feature.chroma_cqt(C=Ct, sr=SR, hop_length=HOP, bins_per_octave=36,
                                        n_octaves=7, norm=None)
    return full, bass, treble, chroma


# --------------------------------------------------------------------------
# Chords
# --------------------------------------------------------------------------
def _chord_scores(chroma_b: np.ndarray, bass_b: np.ndarray, treble_b: np.ndarray | None = None) -> np.ndarray:
    """Return (n_chords, n_beats) similarity scores.  The chord's quality is judged mostly
    on the upper register; the bass supports the root (or, a little, the fifth)."""
    n = chroma_b.shape[1]
    cn = chroma_b / (np.linalg.norm(chroma_b, axis=0, keepdims=True) + 1e-9)
    if treble_b is not None:
        tn = treble_b / (np.linalg.norm(treble_b, axis=0, keepdims=True) + 1e-9)
        cn = 0.65 * tn + 0.35 * cn
    bn = bass_b / (bass_b.max(axis=0, keepdims=True) + 1e-9)
    energy = chroma_b.sum(axis=0)
    quiet = energy < 0.08 * np.percentile(energy, 90)

    scores = np.zeros((len(CHORDS), n))
    for ci, ch in enumerate(CHORDS):
        if ch.is_none:
            scores[ci] = 0.42 + 0.6 * quiet
            continue
        t = np.zeros(12)
        for k, pc in enumerate(ch.pcs()):
            t[pc] = 1.15 if k == 0 else 1.0
        t /= np.linalg.norm(t)
        s = t @ cn
        s += 0.22 * bn[ch.root]                  # bass on the root supports this chord
        s += 0.06 * bn[(ch.root + 7) % 12] * (ch.quality not in ("dim",))   # alternating bass on the 5th
        # 4-note chords must earn their 7th
        if ch.quality == "7":
            s -= 0.035
        elif len(ch.pcs()) == 4:            # maj7 / m7: a melody note on the 7th is not enough
            s -= 0.08
        if ch.quality == "dim":
            s -= 0.03
        elif ch.quality == "sus4":           # a melody note on the 4th is not a sus chord
            s -= 0.06
        scores[ci] = s
    return scores


def _alternating_bass(bass_b: np.ndarray, phase: int, m: int) -> np.ndarray | None:
    """If the bass plays root on 1 and the fifth (or fourth below) on the middle beat in most bars,
    return a bass chroma where each bar's later beats carry the downbeat's bass; else None."""
    if m not in (2, 4) or bass_b.shape[1] < 4 * m:
        return None
    n = bass_b.shape[1]
    mid = m // 2
    hits = tot = 0
    starts = list(range(phase, n - m + 1, m))
    for s in starts:
        a, b = bass_b[:, s], bass_b[:, s + mid]
        if a.max() < 1e-6 or b.max() < 1e-6:
            continue
        ra, rb = int(np.argmax(a)), int(np.argmax(b))
        if ra == rb:
            tot += 1
            continue
        tot += 1
        hits += (rb - ra) % 12 == 7
    if tot < 8 or hits < 0.4 * tot:
        return None
    out = bass_b.copy()
    for s in starts:
        a = bass_b[:, s]
        if a.max() < 1e-6:
            continue
        b = bass_b[:, s + mid]
        if (int(np.argmax(b)) - int(np.argmax(a))) % 12 == 7:
            out[:, s:s + m] = a[:, None]          # only bars that really alternate
    return out


def _pooled_scores(scores: np.ndarray, phase: int, m: int) -> np.ndarray:
    n = scores.shape[1]
    half = 2 if m == 4 else m
    out = scores.copy()
    start = phase % half - half
    while start < n:
        a, b = max(0, start), min(n, start + half)
        if b > a:
            out[:, a:b] = 0.5 * scores[:, a:b] + 0.5 * scores[:, a:b].mean(axis=1, keepdims=True)
        start += half
    return out


def _viterbi_chords(scores: np.ndarray, prior: np.ndarray | None, temperature=0.05,
                    self_p=0.72) -> np.ndarray:
    n_states, T = scores.shape
    logE = scores / temperature
    if prior is not None:
        logE = logE + (prior[:, None] if prior.ndim == 1 else prior)
    logE = logE - logE.max(axis=0, keepdims=True)
    log_stay = np.log(self_p)
    log_move = np.log((1 - self_p) / (n_states - 1))
    delta = logE[:, 0].copy()
    back = np.zeros((n_states, T), dtype=np.int32)
    for t in range(1, T):
        best_prev = int(np.argmax(delta))
        stay = delta + log_stay
        move = delta[best_prev] + log_move
        choose_move = move > stay
        back[:, t] = np.where(choose_move, best_prev, np.arange(n_states))
        delta = np.where(choose_move, move, stay) + logE[:, t]
    path = np.zeros(T, dtype=np.int32)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


def _key_prior(key: Key) -> np.ndarray:
    dia = key.diatonic_chords()
    prior = np.zeros(len(CHORDS))
    for ci, ch in enumerate(CHORDS):
        if ch.is_none:
            prior[ci] = 0.3
        elif ch in dia:
            prior[ci] = 1.3 * dia[ch]
        else:
            prior[ci] = -0.3
    return prior


# --------------------------------------------------------------------------
# Key
# --------------------------------------------------------------------------
def _estimate_key(chroma_b: np.ndarray, bass_b: np.ndarray, chord_path: list[Chord],
                  weights: np.ndarray) -> tuple[Key, dict]:
    prof = (chroma_b * weights[None, :]).sum(axis=1)
    bprof = (bass_b * weights[None, :]).sum(axis=1)
    candidates = []
    total_w = weights.sum() + 1e-9
    voiced = [c for c in chord_path if not c.is_none]
    for tonic in range(12):
        for mode, kk in (("major", KK_MAJOR), ("minor", KK_MINOR)):
            key = Key(tonic, mode)
            corr = np.corrcoef(np.roll(kk, tonic), prof)[0, 1]
            bcorr = np.corrcoef(np.roll(kk, tonic), bprof)[0, 1]
            dia = key.diatonic_chords()
            cover = sum(w * dia.get(c, 0.0) for c, w in zip(chord_path, weights)) / total_w
            tonic_ch = Chord(tonic, "" if mode == "major" else "m")
            tonic_share = sum(w for c, w in zip(chord_path, weights) if c == tonic_ch) / total_w
            ends = 0.0
            if voiced:
                ends += 0.08 * (voiced[0] == tonic_ch) + 0.12 * (voiced[-1] == tonic_ch)
            score = 0.8 * corr + 0.3 * bcorr + 1.0 * cover + 0.8 * tonic_share + ends
            candidates.append((score, key, dict(corr=corr, cover=cover, tonic_share=tonic_share)))
    candidates.sort(key=lambda x: -x[0])
    best = candidates[0]
    dbg = {"top_keys": [(c[1].label(), round(float(c[0]), 3)) for c in candidates[:5]]}
    return best[1], dbg


ALL_KEYS = [Key(t, m) for m in ("major", "minor") for t in range(12)]


def _local_keys(chroma_b: np.ndarray, bass_b: np.ndarray, chord_path: list[Chord],
                weights: np.ndarray, global_key: Key, half_win: int = 14,
                switch_cost: float = 30.0, min_beats: int = 24) -> list[Key]:
    """Key per beat. Windowed key evidence + an HMM with a high switching cost, so only a
    sustained change of tonal centre (a real modulation) produces a new key."""
    n = chroma_b.shape[1]
    w = weights

    def wsum(x):            # windowed sum along the last axis
        c = np.cumsum(np.pad(x, [(0, 0)] * (x.ndim - 1) + [(1, 0)]), axis=-1)
        lo = np.clip(np.arange(n) - half_win, 0, n)
        hi = np.clip(np.arange(n) + half_win + 1, 0, n)
        return c[..., hi] - c[..., lo]

    prof = wsum(chroma_b * w)
    bprof = wsum(bass_b * w)
    wt = wsum(w[None, :])[0] + 1e-9
    K = len(ALL_KEYS)
    E = np.zeros((K, n))
    for ki, key in enumerate(ALL_KEYS):
        kk = np.roll(KK_MAJOR if key.mode == "major" else KK_MINOR, key.tonic)
        kz = (kk - kk.mean()) / kk.std()
        pz = (prof - prof.mean(0)) / (prof.std(0) + 1e-9)
        bz = (bprof - bprof.mean(0)) / (bprof.std(0) + 1e-9)
        corr = kz @ pz / 12
        bcorr = kz @ bz / 12
        dia = key.diatonic_chords()
        tonic_ch = Chord(key.tonic, "" if key.mode == "major" else "m")
        cov = np.array([dia.get(c, 0.0) for c in chord_path]) * w
        ton = np.array([c == tonic_ch for c in chord_path], float) * w
        E[ki] = 0.8 * corr + 0.3 * bcorr + wsum(cov[None, :])[0] / wt + 0.8 * wsum(ton[None, :])[0] / wt
    # HMM: emission per beat, start biased to the global key
    logE = 4.0 * E
    gi = ALL_KEYS.index(global_key)
    delta = logE[:, 0].copy()
    delta[gi] += 5.0
    back = np.zeros((K, n), dtype=np.int16)
    for t in range(1, n):
        best = int(np.argmax(delta))
        move = delta[best] - switch_cost
        stay = delta
        choose = move > stay
        back[:, t] = np.where(choose, best, np.arange(K))
        delta = np.where(choose, move, stay) + logE[:, t]
    path = np.zeros(n, dtype=int)
    path[-1] = int(np.argmax(delta))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    keys = [ALL_KEYS[i] for i in path]

    # clean-up: relative major/minor share a key signature -> treat as the same key;
    # drop segments that are too short to be a real modulation
    segs = []
    for i, k in enumerate(keys):
        if segs and (segs[-1][2] == k or set(segs[-1][2].scale_pcs()) == set(k.scale_pcs())):
            segs[-1][1] = i + 1
        else:
            segs.append([i, i + 1, k])
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for j, sg in enumerate(segs):
            if sg[1] - sg[0] < min_beats:
                tgt = j - 1 if j > 0 else j + 1
                a, b = sorted((j, tgt))
                segs[a] = [segs[a][0], segs[b][1], segs[tgt][2]]
                del segs[b]
                changed = True
                break
        merged = []
        for sg in segs:
            if merged and set(merged[-1][2].scale_pcs()) == set(sg[2].scale_pcs()):
                merged[-1][1] = sg[1]
            else:
                merged.append(sg)
        segs = merged
    # use the global key's name (major vs relative minor) where the scale matches it
    out = []
    for a, b, k in segs:
        if set(k.scale_pcs()) == set(global_key.scale_pcs()):
            k = global_key
        out += [k] * (b - a)
    return out


# --------------------------------------------------------------------------
# Meter + downbeat
# --------------------------------------------------------------------------
def _meter_and_phase(chord_path: list[Chord], beat_accent: np.ndarray,
                     bass_novelty: np.ndarray, forced: int | None, drums=None) -> tuple[int, int, dict]:
    """drums: (kick_on_beat, snare_on_beat, percussive_share) per beat, or None.
    In 4/4 with drums, the backbeat decides which beats are 1 and 3 (kick) and 2 and 4 (snare);
    chord changes decide between 1 and 3."""
    n = len(chord_path)
    change = np.array([0.0] + [float(chord_path[i] != chord_path[i - 1]) for i in range(1, n)])
    acc = (beat_accent - beat_accent.mean()) / (beat_accent.std() + 1e-9)
    bn = (bass_novelty - bass_novelty.mean()) / (bass_novelty.std() + 1e-9)
    evidence = 2.0 * change + 0.5 * acc + 0.5 * bn
    results = {}
    for m in ((forced,) if forced else (4, 3)):
        best = None
        for p in range(m):
            sel = evidence[p::m]
            # also reward chord changes landing on the half-bar in 4/4
            score = sel.mean() - evidence.mean()
            if m == 4 and drums is not None:
                kick, snare, share, clean = drums
                if np.percentile(share, 75) > 0.09 and clean:
                    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
                    k_, s_ = z(kick), z(snare)
                    on = lambda x, q: x[(p + q) % m::m].mean()
                    back = 0.5 * (on(s_, 1) + on(s_, 3)) - 0.5 * (on(s_, 0) + on(s_, 2))
                    kk = on(k_, 0) - 0.5 * (on(k_, 1) + on(k_, 3))
                    score += 0.6 * back + 0.3 * kk
            if best is None or score > best[0]:
                best = (score, p)
        results[m] = best
    if forced:
        m = forced
    else:
        m = 3 if results[3][0] > 1.35 * results[4][0] + 0.05 else 4
    return m, results[m][1], {"meter_scores": {k: (round(float(v[0]), 3), v[1]) for k, v in results.items()}}


# --------------------------------------------------------------------------
# Melody: harmonic-summation salience + Viterbi tracking
# --------------------------------------------------------------------------
MEL_BPO = 36
MEL_FMIN_MIDI = 45          # A2
MEL_FMAX_MIDI = 86          # D6


def _melody(y_harm: np.ndarray):
    fmin = librosa.midi_to_hz(MEL_FMIN_MIDI)
    n_bins = int(MEL_BPO * 6.2)
    nyq_bins = int(np.floor(MEL_BPO * np.log2((SR / 2 * 0.95) / fmin)))
    n_bins = min(n_bins, nyq_bins)
    M = np.abs(librosa.cqt(y_harm, sr=SR, hop_length=HOP, fmin=fmin, n_bins=n_bins,
                           bins_per_octave=MEL_BPO, filter_scale=0.6))
    L = np.log1p(50.0 * M / (np.percentile(M, 99.5) + 1e-9))
    T = L.shape[1]
    n_f0 = (MEL_FMAX_MIDI - MEL_FMIN_MIDI) * MEL_BPO // 12 + 1
    S = np.zeros((n_f0, T))
    wsum = np.zeros(n_f0)
    for h in range(1, 9):
        off = int(round(MEL_BPO * np.log2(h)))
        w = 0.84 ** (h - 1)
        hi = min(n_f0, n_bins - off)
        if hi <= 0:
            continue
        S[:hi] += w * L[off:off + hi]
        wsum[:hi] += w
    S /= wsum[:, None] + 1e-9
    # the fundamental itself must be present (kills sub-octave ghosts)
    S *= np.clip(L[:n_f0] / (S + 1e-9), 0.15, 1.0) ** 0.75
    midi_axis = MEL_FMIN_MIDI + np.arange(n_f0) * 12.0 / MEL_BPO
    # melody usually sits in the upper-middle register; bass/pads lower
    S *= np.exp(-0.5 * ((midi_axis - 68.0) / 15.0) ** 2)[:, None] ** 0.6

    scale = np.percentile(S.max(axis=0), 95) + 1e-9
    S = S / scale

    contours = _contours(S, midi_axis)
    times = librosa.frames_to_time(np.arange(T), sr=SR, hop_length=HOP)
    midi, sal, vocal = _select_melody(contours, T)
    midi = _fix_octaves(midi, L)

    # onset strength along the chosen line: salience rising against the recent minimum
    track = np.nan_to_num(sal)
    win = np.lib.stride_tricks.sliding_window_view(np.pad(track, (6, 0), mode="edge"), 7)
    onset = np.maximum(0.0, track - win.min(axis=1))
    # contour starts are onsets too
    return times, midi, sal, onset, vocal


@dataclass
class _Contour:
    start: int
    pitch: list            # fractional MIDI per frame
    sal: list
    gap: int = 0
    score: float = 0.0
    vocal: float = 0.0     # 0..1 vibrato / fluctuation evidence

    @property
    def end(self):
        return self.start + len(self.pitch)


def _contours(S: np.ndarray, midi_axis: np.ndarray) -> list[_Contour]:
    """Peak picking + continuity linking (Salamon & Gómez style pitch contours)."""
    n_f0, T = S.shape
    step = 12.0 / MEL_BPO
    # local maxima along the pitch axis
    is_peak = np.zeros_like(S, dtype=bool)
    is_peak[1:-1] = (S[1:-1] > S[:-2]) & (S[1:-1] >= S[2:])
    fmax = S.max(axis=0, keepdims=True)
    is_peak &= S > np.maximum(0.12, 0.55 * fmax)
    # parabolic refinement
    a = np.vstack([S[:1], S[:-1]])
    c = np.vstack([S[1:], S[-1:]])
    denom = a - 2 * S + c
    frac = np.clip(np.where(np.abs(denom) > 1e-9, 0.5 * (a - c) / np.where(denom == 0, 1, denom), 0), -0.5, 0.5)

    active: list[_Contour] = []
    done: list[_Contour] = []
    for t in range(T):
        bins = np.nonzero(is_peak[:, t])[0]
        if len(bins) > 6:
            bins = bins[np.argsort(-S[bins, t])[:6]]
        peaks = sorted(((float(midi_axis[b] + frac[b, t] * step), float(S[b, t])) for b in bins),
                       key=lambda p: -p[1])
        used = set()
        # longer / stronger contours claim their continuation first
        for ctr in sorted(active, key=lambda c: -np.mean(c.sal[-5:])):
            last = ctr.pitch[-1]
            best, bd = None, 0.8
            for i, (p, s) in enumerate(peaks):
                if i in used:
                    continue
                d = abs(p - last)
                if d < bd:
                    best, bd = i, d
            if best is not None:
                used.add(best)
                ctr.pitch.append(peaks[best][0])
                ctr.sal.append(peaks[best][1])
                ctr.gap = 0
            else:
                ctr.gap += 1
                ctr.pitch.append(last)       # bridge short gaps at the last pitch
                ctr.sal.append(0.0)
        still = []
        for ctr in active:
            if ctr.gap > 3:
                for _ in range(ctr.gap):
                    ctr.pitch.pop()
                    ctr.sal.pop()
                done.append(ctr)
            else:
                still.append(ctr)
        active = still
        for i, (p, s) in enumerate(peaks):
            if i not in used:
                active.append(_Contour(start=t, pitch=[p], sal=[s]))
    for ctr in active:
        while ctr.sal and ctr.sal[-1] == 0.0:
            ctr.pitch.pop()
            ctr.sal.pop()
        done.append(ctr)
    out = [c for c in done if len(c.pitch) >= 5]
    out = [piece for c in out for piece in _split_voice_to_instrument(c)]

    # contour features
    for c in out:
        p = np.array(c.pitch)
        s = np.array(c.sal)
        # fluctuation: deviation from a ~200 ms moving average, in cents
        k = min(len(p), 9)
        smooth = np.convolve(np.pad(p, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
        dev_cents = 100 * np.std(p - smooth) if len(p) >= 9 else 0.0
        c.vocal = float(np.clip((dev_cents - 6.0) / 12.0, 0.0, 1.0))
    # A sung line is a chain of contours (one per note).  Short notes have no time to
    # develop vibrato, so let vocal evidence flow along the chain to its neighbours.
    starts = sorted(range(len(out)), key=lambda i: out[i].start)
    by_start: dict[int, list[int]] = {}
    for i in starts:
        by_start.setdefault(out[i].start, []).append(i)
    nbrs: list[list[int]] = [[] for _ in out]
    for i, c in enumerate(out):
        for t in range(c.end - 2, c.end + 4):
            for j in by_start.get(t, []):
                if j != i and abs(out[j].pitch[0] - c.pitch[-1]) <= 4.5:
                    nbrs[i].append(j)
                    nbrs[j].append(i)
    # only short contours borrow (long ones had time to show their own vibrato or lack of it)
    for _ in range(2):
        new = [max([c.vocal] + [0.85 * out[j].vocal for j in nbrs[i]]) if len(c.pitch) < 22 else c.vocal
               for i, c in enumerate(out)]
        for c, v in zip(out, new):
            c.vocal = v

    for c in out:
        p = np.array(c.pitch)
        s = np.array(c.sal)
        mean_sal = float(np.mean(s[s > 0])) if np.any(s > 0) else 0.0
        reg = np.exp(-0.5 * ((np.mean(p) - 69.0) / 14.0) ** 2) ** 0.5
        c.score = mean_sal * (1.0 + 2.0 * c.vocal) * reg * min(1.0, 0.55 + len(p) / 40.0)
    return out


def _remove_octave_ghosts(contours: list[_Contour], T: int) -> list[_Contour]:
    """Melodia-style: of two simultaneous contours an octave apart, drop the one
    farther from the melody's overall pitch trend."""
    midi, _, _ = _select_melody(contours, T, ghost_pass=False)
    x = np.where(np.isfinite(midi), midi, np.nan)
    # ~3 s moving mean of the provisional melody
    k = 130
    valid = np.isfinite(x).astype(float)
    num = np.convolve(np.nan_to_num(x), np.ones(k), mode="same")
    den = np.convolve(valid, np.ones(k), mode="same")
    trend = np.where(den > 5, num / np.maximum(den, 1), np.nanmedian(x) if np.isfinite(x).any() else 66.0)
    drop = set()
    for i, a in enumerate(contours):
        for j in range(i + 1, len(contours)):
            b = contours[j]
            lo, hi = max(a.start, b.start), min(a.end, b.end)
            if hi - lo < 0.5 * min(len(a.pitch), len(b.pitch)):
                continue
            pa = np.mean(a.pitch[lo - a.start:hi - a.start])
            pb = np.mean(b.pitch[lo - b.start:hi - b.start])
            if abs(abs(pa - pb) - 12) > 0.7:
                continue
            tr = float(np.mean(trend[lo:hi]))
            drop.add(i if abs(pa - tr) > abs(pb - tr) else j)
    return [c for i, c in enumerate(contours) if i not in drop]


def _split_voice_to_instrument(c: "_Contour") -> list:
    """A singer's held note can hand over seamlessly to an instrument playing the same pitch
    (the singer breathes, the piano keeps ringing).  Split where a fluctuating (sung) stretch
    turns dead-steady for a while, so the steady part is judged on its own."""
    p = np.array(c.pitch)
    n = len(p)
    if n < 30:
        return [c]
    k = 9
    smooth = np.convolve(np.pad(p, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    dev = np.abs(p - smooth)
    w = 13
    roll = np.array([dev[max(0, i - w // 2):i + w // 2 + 1].std() + dev[max(0, i - w // 2):i + w // 2 + 1].mean()
                     for i in range(n)])
    lively = roll > 0.08                    # > ~8 cents of wobble: a voice
    steady = roll < 0.035                   # < ~3.5 cents: an instrument
    for i in range(12, n - 12):
        if lively[i - 12:i].mean() > 0.7 and steady[i:i + 12].all():
            a = _Contour(start=c.start, pitch=c.pitch[:i], sal=c.sal[:i])
            b = _Contour(start=c.start + i, pitch=c.pitch[i:], sal=c.sal[i:])
            return [a] + _split_voice_to_instrument(b)
    return [c]


def _select_melody(contours: list[_Contour], T: int, ghost_pass: bool = True):
    """Pick the most melody-like contour at each moment; remove octave ghosts first."""
    midi = np.full(T, np.nan)
    sal = np.full(T, np.nan)
    vocal = np.zeros(T)
    if not contours:
        return midi, sal, vocal
    if ghost_pass:
        contours = _remove_octave_ghosts(contours, T)
    scores = np.array([c.score for c in contours])
    # Melodia-style voicing threshold on contour strength
    thr = max(0.0, np.mean(scores) - 0.3 * np.std(scores))
    keep = [c for c in contours if c.score >= thr]

    best_score = np.zeros(T)
    owner = np.full(T, -1)
    for ci, c in enumerate(keep):
        sl = slice(c.start, c.end)
        better = c.score > best_score[sl]
        idx = np.arange(c.start, c.end)[better]
        best_score[idx] = c.score
        owner[idx] = ci

    # hysteresis: drop fragments shorter than 4 frames that interrupt a single owner
    for t in range(1, T - 1):
        if owner[t] != owner[t - 1] and owner[t - 1] >= 0:
            j = t
            while j < T and owner[j] == owner[t] and j - t < 4:
                j += 1
            if j < T and j - t < 4 and owner[j] == owner[t - 1]:
                owner[t:j] = owner[t - 1]

    for t in range(T):
        ci = owner[t]
        if ci < 0:
            continue
        c = keep[ci]
        k = t - c.start
        if 0 <= k < len(c.pitch):
            midi[t] = c.pitch[k]
            sal[t] = c.sal[k]
            vocal[t] = c.vocal
    return midi, sal, vocal


def _fix_octaves(midi: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Harmonic check for low voices.  A low singer's fundamental is often weak, so the tracker
    can lock onto the 2nd, 3rd or 5th harmonic (an octave, an octave + 5th, or two octaves + a
    3rd too high).  If the tracked pitch p is really the k-th harmonic of a lower F0 q = p / k,
    the singer's OTHER harmonics (h*q with h not a multiple of k) are present at frequencies
    that are not harmonics of p.  Strong energy there, relative to p and its octave, moves the
    whole stretch of steady pitch down to q.  (Measured on test songs: wrong stretches score
    0.7-1.4, correct ones 0.0-0.3 at the median.)"""
    out = midi.copy()
    T = min(len(midi), L.shape[1])

    def val(t, p):
        k = int(round((p - MEL_FMIN_MIDI) * MEL_BPO / 12))
        return L[k, t] if 0 <= k < L.shape[0] else 0.0

    tests = []          # (k, semitone shift, offsets of q's other harmonics relative to p, threshold)
    for k, thr in ((5, 0.75), (3, 0.75), (2, 0.7)):
        offs = [12 * np.log2(h / k) for h in range(2, 7) if h % k]
        tests.append((k, 12 * np.log2(k), offs, thr))
    t = 0
    while t < T:
        if not np.isfinite(midi[t]):
            t += 1
            continue
        u = t + 1
        while u < T and np.isfinite(midi[u]) and abs(midi[u] - midi[u - 1]) < 1.5:
            u += 1
        if u - t >= 3:
            for k, shift, offs, thr in tests:
                if np.nanmin(midi[t:u]) - shift < MEL_FMIN_MIDI:
                    continue
                r = [np.mean([val(i, midi[i] + o) for o in offs]) /
                     (0.5 * (val(i, midi[i]) + val(i, midi[i] + 12)) + 1e-6) for i in range(t, u)]
                if np.median(r) > thr:
                    out[t:u] = midi[t:u] - shift
                    break
        t = u
    return out


def _comping_onsets(y_harm: np.ndarray, melody_midi: np.ndarray) -> np.ndarray:
    D = np.abs(librosa.stft(y_harm, n_fft=2048, hop_length=HOP))
    T = min(D.shape[1], len(melody_midi))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    lf = np.log2(np.maximum(freqs, 1.0))[:, None, None]
    H = np.arange(1, 13)[None, None, :]
    for t0 in range(0, T, 400):
        sl = slice(t0, min(T, t0 + 400))
        mm = melody_midi[sl]
        ok = np.isfinite(mm)
        if not ok.any():
            continue
        f0 = librosa.midi_to_hz(np.where(ok, mm, 0))
        near = (np.abs(lf - np.log2(np.maximum(f0[None, :, None] * H, 1e-3))) < 0.06).any(axis=2)
        near[:, ~ok] = False
        blk = D[:, sl]
        blk[near] = 0.0
        D[:, sl] = blk
    mel = librosa.feature.melspectrogram(S=D ** 2, sr=SR, n_mels=64, fmin=250, fmax=5000)
    comp = librosa.onset.onset_strength(S=librosa.power_to_db(mel), sr=SR, hop_length=HOP)
    energy = mel.sum(axis=0)                                  # the band (no singer), per frame
    band = D[(freqs > 250) & (freqs < 5000)] + 1e-7
    flat = np.exp(np.mean(np.log(band), axis=0)) / np.mean(band, axis=0)   # noisy = strummed / scratchy
    return comp / (np.percentile(comp, 95) + 1e-9), energy, flat


def _envelope(env: np.ndarray, onset: np.ndarray, beat_times: np.ndarray) -> np.ndarray:
    """Per beat: how much of each attack is still sounding half a beat later (or just before
    the next attack, if that comes sooner).  0 = a pluck / stab that cuts off at once,
    ~1 = a pad or a held note.  Beats without an attack -> NaN."""
    out_sum = np.zeros(len(beat_times))
    out_n = np.zeros(len(beat_times))
    if len(env) < 10:
        return np.full(len(beat_times), np.nan)
    pk = librosa.util.peak_pick(onset, pre_max=3, post_max=3, pre_avg=5, post_avg=5, delta=0.2, wait=3)
    if len(pk) == 0:
        return np.full(len(beat_times), np.nan)
    hi = np.percentile(env, 95) + 1e-12
    ibi = float(np.median(np.diff(beat_times))) * SR / HOP          # beat length in frames
    bf = librosa.time_to_frames(beat_times, sr=SR, hop_length=HOP)
    for j, f in enumerate(pk):
        nxt = pk[j + 1] if j + 1 < len(pk) else f + int(ibi)
        h = int(max(2, min(0.5 * ibi, 0.8 * (nxt - f))))
        if f + h + 1 >= len(env):
            break
        peak = env[f:f + 3].max()
        if peak < 0.05 * hi:
            continue
        late = env[f + h - 1:f + h + 1].mean()
        b = int(np.searchsorted(bf, f, side="right")) - 1
        if 0 <= b < len(beat_times):
            out_sum[b] += min(1.2, late / (peak + 1e-12))
            out_n[b] += 1
    out = np.full(len(beat_times), np.nan)
    ok = out_n > 0
    out[ok] = out_sum[ok] / out_n[ok]
    return out


def _otsu(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return float(np.median(x)) if len(x) else 0.0
    hist, edges = np.histogram(x, bins=64)
    centers = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    var = w0 * w1 * (m0 - m1) ** 2
    return float(centers[int(np.argmax(var))])


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def analyze(path: str, beats_per_bar: int | None = None, log=print) -> Analysis:
    log("Loading audio…")
    y, _ = librosa.load(path, sr=SR, mono=True)
    if len(y) < SR * 2:
        raise ValueError("Audio is shorter than 2 seconds.")
    y = y / (np.max(np.abs(y)) + 1e-9)
    duration = len(y) / SR

    log("Separating harmonic / percussive parts…")
    y_harm, y_perc = librosa.effects.hpss(y, margin=(1.0, 2.0))

    log("Tracking beats…")
    tempo, beat_times, oenv = _beats(y_perc, y, duration)
    frame_times = librosa.frames_to_time(np.arange(len(oenv)), sr=SR, hop_length=HOP)

    log("Tracking the melody…")
    mt, mmidi, msal, monset, mvocal = _melody(y_harm)

    log("Computing chroma and chords…")
    chroma, bass, treble, band = _chroma(y_harm, mmidi)      # full (with the tune) / band only
    ct = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=SR, hop_length=HOP)
    chroma_b = _beat_sync(chroma, ct, beat_times, np.median)
    bass_b = _beat_sync(bass, ct, beat_times, np.median)
    treble_b = _beat_sync(treble, ct, beat_times, np.median)
    band_b = _beat_sync(band, ct, beat_times, np.median)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    rt = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=HOP)
    beat_rms = _beat_sync(rms[None, :], rt, beat_times)[0]
    beat_rms_db = librosa.amplitude_to_db(beat_rms + 1e-6, ref=np.max(beat_rms) + 1e-9)

    scores = _chord_scores(band_b, bass_b, treble_b)
    path1 = [CHORDS[i] for i in _viterbi_chords(scores, None)]
    weights = np.clip(beat_rms / (beat_rms.max() + 1e-9), 0.05, 1.0)
    key, kdbg = _estimate_key(chroma_b, bass_b, path1, weights)
    key_path = _local_keys(chroma_b, bass_b, path1, weights, key)
    mods = [(i, k) for i, k in enumerate(key_path) if i == 0 or k != key_path[i - 1]]
    log(f"Key: {key.label()}" + ("" if len(mods) == 1 else
        "  (modulates: " + ", ".join(k.label() for _, k in mods) + ")"))
    priors = {}
    prior = np.zeros((len(CHORDS), len(key_path)))
    for i, k in enumerate(key_path):
        if k not in priors:
            priors[k] = _key_prior(k)
        prior[:, i] = priors[k]
    path2 = [CHORDS[i] for i in _viterbi_chords(scores, prior)]

    # groove, texture and timbre features for structure / style detection
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=14, hop_length=HOP)[1:]
    mfcc_b = _beat_sync(mf, librosa.frames_to_time(np.arange(mf.shape[1]), sr=SR, hop_length=HOP), beat_times)
    pr = librosa.feature.rms(y=y_perc, frame_length=2048, hop_length=HOP)[0]
    beat_perc = _beat_sync(pr[None, :], rt[:len(pr)], beat_times)[0] / (beat_rms + 1e-9)
    on_n = oenv / (np.percentile(oenv, 95) + 1e-9)
    ibi = np.diff(np.append(beat_times, beat_times[-1] + np.median(np.diff(beat_times))))
    sub_t = beat_times[:, None] + ibi[:, None] * np.arange(4)[None, :] / 4
    sub_f = np.clip(librosa.time_to_frames(sub_t, sr=SR, hop_length=HOP), 1, len(on_n) - 2)
    beat_sub = np.maximum(np.maximum(on_n[sub_f - 1], on_n[sub_f]), on_n[sub_f + 1])
    # low end (kick + bass) at 12 positions per beat: drives the a cappella bass line
    low = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP, n_mels=12, fmin=30, fmax=160)
    lo_env = librosa.onset.onset_strength(S=librosa.power_to_db(low), sr=SR, hop_length=HOP)
    lo_env = lo_env / (np.percentile(lo_env, 95) + 1e-9)
    t12 = beat_times[:, None] + ibi[:, None] * np.arange(12)[None, :] / 12
    f12 = librosa.time_to_frames(t12, sr=SR, hop_length=HOP)

    def sample(env):
        f = np.clip(f12, 1, len(env) - 2)
        return env[f]                       # exact position: a max-window would blur 1/3 vs 1/2
    beat_low12 = sample(lo_env)
    snS = librosa.feature.melspectrogram(y=y_perc, sr=SR, hop_length=HOP, n_mels=32, fmin=150, fmax=4000)
    sn_env = librosa.onset.onset_strength(S=librosa.power_to_db(snS), sr=SR, hop_length=HOP)
    beat_snare12 = sample(sn_env / (np.percentile(sn_env, 95) + 1e-9))
    full = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP, n_mels=64, fmin=25, fmax=8000)
    mel_f = librosa.mel_frequencies(n_mels=64, fmin=25, fmax=8000)
    sub = full[mel_f < 70].sum(axis=0) / (full.sum(axis=0) + 1e-9)
    mid = np.abs(librosa.stft(y_harm, n_fft=2048, hop_length=HOP))
    fq = librosa.fft_frequencies(sr=SR, n_fft=2048)
    band = mid[(fq > 400) & (fq < 4000)] + 1e-7
    flat = np.exp(np.mean(np.log(band), axis=0)) / np.mean(band, axis=0)
    beat_subbass = _beat_sync(sub[None, :], rt[:len(sub)], beat_times)[0]
    beat_flat = _beat_sync(flat[None, :], rt[:len(flat)], beat_times)[0]

    accent = _beat_sync(oenv[None, :], frame_times, beat_times, np.max)[0]
    bass_nov = np.r_[0, np.linalg.norm(np.diff(bass_b, axis=1), axis=0)]
    # a clean backbeat: snare-band hits mostly ON the beats (not dembow / off-beat patterns)
    on_sn = np.maximum(beat_snare12[:, 0], beat_snare12[:, 1])
    off_sn = beat_snare12[:, 3:11].max(axis=1)
    clean = bool(np.mean(on_sn) > 1.15 * np.mean(off_sn))
    drum_ev = (np.maximum(beat_low12[:, 0], beat_low12[:, 1]), on_sn, beat_perc, clean)
    m, phase, mdbg = _meter_and_phase(path2, accent, bass_nov, beats_per_bar, drums=drum_ev)
    # second chord pass, now that the bar lines are known: half the evidence of each beat comes from
    # its half bar, so a chord struck on 2 and 4 (boom-chick, off-beat stabs) speaks for the beats
    # where only the bass sounds; a clearly heard one-beat change still wins
    alt = _alternating_bass(bass_b, phase, m)
    if alt is not None:
        # root-fifth bass (boom-chick, two-feel): the fifth on 3 is not a new root, so the
        # downbeat's bass speaks for the bar
        scores = _chord_scores(band_b, alt, treble_b)
        log("Alternating root-fifth bass: bass read from the downbeats")
    path2 = [CHORDS[i] for i in _viterbi_chords(_pooled_scores(scores, phase, m), prior)]
    log(f"Tempo ≈ {tempo:.0f} BPM, {m} beats per bar")


    # comping rhythm (piano / guitar), with the singer's harmonics masked out so the voice's
    # own note onsets don't hide the band's pattern; 4 and 12 positions per beat
    comp, comp_energy, comp_flat = _comping_onsets(y_harm, mmidi)
    beat_comp_sustain = _envelope(comp_energy, comp, beat_times)
    beat_comp_noise = _beat_sync(comp_flat[None, :], frame_times[:len(comp_flat)], beat_times)[0]
    low_e = low.sum(axis=0)
    beat_bass_sustain = _envelope(low_e, lo_env, beat_times)
    cf = np.clip(sub_f, 1, len(comp) - 2)
    beat_comp = np.maximum(np.maximum(comp[cf - 1], comp[cf]), comp[cf + 1])
    beat_comp12 = comp[np.clip(f12, 1, len(comp) - 2)]

    dbg = {**kdbg, **mdbg, "chords_pass1": [c.label() for c in path1]}
    return Analysis(duration=duration, tempo=tempo, beat_times=beat_times, beats_per_bar=m,
                    downbeat_phase=phase, key=key, beat_chords=path2, beat_rms_db=beat_rms_db,
                    frame_times=mt, melody_midi=mmidi, melody_salience=msal, melody_vocal=mvocal,
                    onset_env=monset, key_path=key_path, chord_scores=scores, chroma_b=chroma_b, band_b=band_b,
                    mfcc_b=mfcc_b, beat_sub_onsets=beat_sub, beat_comp=beat_comp, beat_perc=beat_perc,
                    beat_comp12=beat_comp12, beat_low12=beat_low12, beat_snare12=beat_snare12,
                    beat_subbass=beat_subbass, beat_flat=beat_flat, beat_comp_sustain=beat_comp_sustain,
                    beat_comp_noise=beat_comp_noise, beat_bass_sustain=beat_bass_sustain,
                    debug=dbg)
