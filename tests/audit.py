"""Part-writing audit of the four choir parts in an Arrangr MusicXML file (SATB / SSAA / TTBB).
    python tests/audit.py score.musicxml
Checks every sonority (each moment any choir voice starts a note) for: voices out of range,
crossings, too-wide spacing between neighbouring upper voices, and parallel 5ths / octaves."""
import os
import sys

import music21 as m21

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arrangr.ensemble import ENSEMBLES  # noqa: E402

sc = m21.converter.parse(sys.argv[1])
by_name = {p.partName: p for p in sc.parts}
ens = next(e for e in ENSEMBLES.values() if all(v.name in by_name for v in e.voices))
names = [v.name for v in ens.voices]
flat = {nm: list(by_name[nm].flatten().notesAndRests) for nm in names}
onsets = sorted({float(n.offset) for nm in names for n in flat[nm] if isinstance(n, m21.note.Note)})


def at(nm, t):
    for n in flat[nm]:
        if float(n.offset) - 1e-6 <= t < float(n.offset + n.quarterLength) - 1e-6:
            return n.pitch.midi if isinstance(n, m21.note.Note) else None
    return None


pts = [(t, [at(nm, t) for nm in names]) for t in onsets]
issues = {"range": 0, "crossing": 0, "spacing": 0, "parallel5/8": 0}
ex = []
for t, c in pts:
    for v, p in zip(ens.voices, c):
        if p is not None and not v.lo <= p <= v.hi:
            issues["range"] += 1
    for i in range(3):
        if c[i] is not None and c[i + 1] is not None and c[i] < c[i + 1]:
            issues["crossing"] += 1
    for i in range(2):
        if c[i] is not None and c[i + 1] is not None and c[i] - c[i + 1] > ens.max_gap[i]:
            issues["spacing"] += 1
for (t0, a), (t1, b) in zip(pts, pts[1:]):
    for i in range(4):
        for j in range(i + 1, 4):
            if None in (a[i], a[j], b[i], b[j]):
                continue
            i1, i2 = (a[i] - a[j]) % 12, (b[i] - b[j]) % 12
            di, dj = b[i] - a[i], b[j] - a[j]
            if i1 == i2 and i1 in (0, 7) and di != 0 and dj != 0 and (di > 0) == (dj > 0):
                issues["parallel5/8"] += 1
                ex.append((round(t0, 2), names[i], names[j], a, b))
print(f"{ens.name}: checked {len(pts)} choir sonorities: {issues}")
for e in ex[:6]:
    print("   ", e)
