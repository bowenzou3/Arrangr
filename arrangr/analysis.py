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
            table = [(0, "m", 1.0), (5, "m", 0.8), (7, "", 0.9), (7, "7", 0.9), (7, "m", 0.6),
                     (8, "", 0.8), (3, "", 0.8), (10, "", 0.7), (2, "dim", 0.4), (0, "m7", 0.6),
                     (5, "m7", 0.5), (8, "maj7", 0.5), (3, "maj7", 0.5), (7, "sus4", 0.5)]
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
    mfcc_b: np.ndarray | None = None                      # (13, n_beats) timbre
    beat_sub_onsets: np.ndarray | None = None             # (n_beats, 4) onset strength on 16ths
    beat_comp: np.ndarray | None = None                   # (n_beats, 4) comping-instrument onsets
    beat_comp12: np.ndarray | None = None                 # (n_beats, 12) comping onsets, triplet resolution
    beat_low12: np.ndarray | None = None                  # (n_beats, 12) kick/bass onsets
    beat_perc: np.ndarray | None = None                   # percussive share of energy per beat
    debug: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Beats
# --------------------------------------------------------------------------
def _beats(y_perc: np.ndarray, y: np.ndarray, duration: float):
    oenv = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, aggregate=np.median)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP,
                                                 start_bpm=110, tightness=100)
    tempo = float(np.atleast_1d(tempo)[0])
    bt = librosa.frames_to_time(beat_frames, sr=SR, hop_length=HOP)

    # Octave check: if there are consistently strong onsets half-way between beats,
    # the tracker locked onto half the real pulse -> insert the midpoints.
    if len(bt) >= 8 and tempo < 80:
        def strength_at(times):
            fr = librosa.time_to_frames(times, sr=SR, hop_length=HOP)
            fr = np.clip(fr, 2, len(oenv) - 3)
            return np.array([oenv[f - 2:f + 3].max() for f in fr])
        mids = 0.5 * (bt[1:] + bt[:-1])
        ratio = np.median(strength_at(mids)) / (np.median(strength_at(bt)) + 1e-9)
        if tempo < 60 or (tempo < 76 and ratio > 0.85):   # eighth-note subdivisions alone are normal
            # re-track at the doubled tempo (interpolating midpoints would copy any phase slips)
            tempo *= 2
            _, beat_frames = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP,
                                                     bpm=tempo, tightness=400)
            bt = librosa.frames_to_time(beat_frames, sr=SR, hop_length=HOP)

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
    ibi = float(np.median(np.diff(bt)))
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
    ibi = float(np.median(np.diff(bt)))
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


def _chroma(y_harm: np.ndarray):
    C = np.abs(librosa.cqt(y_harm, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1"),
                           n_bins=7 * 36, bins_per_octave=36))
    C = np.log1p(30.0 * C / (C.max() + 1e-9))
    chroma = librosa.feature.chroma_cqt(C=C, sr=SR, hop_length=HOP, bins_per_octave=36,
                                        n_octaves=7, norm=None)
    # bass: only the lowest ~2.5 octaves (C1..F3)
    Cb = C.copy()
    Cb[int(2.45 * 36):, :] = 0
    bass = librosa.feature.chroma_cqt(C=Cb, sr=SR, hop_length=HOP, bins_per_octave=36,
                                      n_octaves=7, norm=None)
    return chroma, bass


# --------------------------------------------------------------------------
# Chords
# --------------------------------------------------------------------------
def _chord_scores(chroma_b: np.ndarray, bass_b: np.ndarray) -> np.ndarray:
    """Return (n_chords, n_beats) similarity scores."""
    n = chroma_b.shape[1]
    cn = chroma_b / (np.linalg.norm(chroma_b, axis=0, keepdims=True) + 1e-9)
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
                     bass_novelty: np.ndarray, forced: int | None) -> tuple[int, int, dict]:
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
    return comp / (np.percentile(comp, 95) + 1e-9)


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

    log("Computing chroma and chords…")
    chroma, bass = _chroma(y_harm)
    ct = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=SR, hop_length=HOP)
    chroma_b = _beat_sync(chroma, ct, beat_times, np.median)
    bass_b = _beat_sync(bass, ct, beat_times, np.median)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    rt = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=HOP)
    beat_rms = _beat_sync(rms[None, :], rt, beat_times)[0]
    beat_rms_db = librosa.amplitude_to_db(beat_rms + 1e-6, ref=np.max(beat_rms) + 1e-9)

    scores = _chord_scores(chroma_b, bass_b)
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

    accent = _beat_sync(oenv[None, :], frame_times, beat_times, np.max)[0]
    bass_nov = np.r_[0, np.linalg.norm(np.diff(bass_b, axis=1), axis=0)]
    m, phase, mdbg = _meter_and_phase(path2, accent, bass_nov, beats_per_bar)
    log(f"Tempo ≈ {tempo:.0f} BPM, {m} beats per bar")

    log("Tracking the melody…")
    mt, mmidi, msal, monset, mvocal = _melody(y_harm)

    # comping rhythm (piano / guitar), with the singer's harmonics masked out so the voice's
    # own note onsets don't hide the band's pattern; 4 and 12 positions per beat
    comp = _comping_onsets(y_harm, mmidi)
    cf = np.clip(sub_f, 1, len(comp) - 2)
    beat_comp = np.maximum(np.maximum(comp[cf - 1], comp[cf]), comp[cf + 1])
    beat_comp12 = comp[np.clip(f12, 1, len(comp) - 2)]

    dbg = {**kdbg, **mdbg, "chords_pass1": [c.label() for c in path1]}
    return Analysis(duration=duration, tempo=tempo, beat_times=beat_times, beats_per_bar=m,
                    downbeat_phase=phase, key=key, beat_chords=path2, beat_rms_db=beat_rms_db,
                    frame_times=mt, melody_midi=mmidi, melody_salience=msal, melody_vocal=mvocal,
                    onset_env=monset, key_path=key_path, chord_scores=scores, chroma_b=chroma_b,
                    mfcc_b=mfcc_b, beat_sub_onsets=beat_sub, beat_comp=beat_comp, beat_perc=beat_perc,
                    beat_comp12=beat_comp12, beat_low12=beat_low12,
                    debug=dbg)
