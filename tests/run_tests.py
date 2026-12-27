"""Generate the test songs (the five originals, one per genre, a rapped hip-hop song and a
Passionfruit-like track),
arrange them, score against ground truth, and audit the part-writing.
    python tests/run_tests.py              (all songs, 6 option sets each: about 25 minutes)
    python tests/run_tests.py --quick      (all songs, SATB medium only: about 8 minutes)
    python tests/run_tests.py rock latin   (just these songs)
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
py = sys.executable
quick = "--quick" in sys.argv
SONGS = ["pop_keychange", "ballad", "upbeat_minor", "waltz", "acoustic",
         "hiphop", "hiphop_rap", "passion_like", "rock", "rnb", "latin", "country", "edm"]
pick = [a for a in sys.argv[1:] if not a.startswith("--")]
songs = [s for s in SONGS if not pick or s in pick]
subprocess.run([py, os.path.join(HERE, "songgen.py"), OUT, *songs], check=True)
sys.path.insert(0, ROOT)
from arrangr import Options, run  # noqa: E402

COMBOS = [("SATB", "medium", False, True)] if quick else [
    ("SATB", "medium", False, True), ("SSAA", "advanced", False, True), ("TTBB", "easy", False, True),
    ("SATB", "advanced", True, True),                     # with a beatboxer
    ("SATB", "medium", False, False), ("TTBB", "advanced", False, False)]   # no soloist
clean = total = 0
for name in songs:
    base = os.path.join(OUT, name)
    r = subprocess.run([py, os.path.join(HERE, "eval_song.py"), base + ".mp3"], capture_output=True, text=True)
    print("\n".join(line for line in (r.stdout.rstrip() or r.stderr[-1500:]).splitlines() if "warn" not in line.lower()))
    for ens, level, vp, solo in COMBOS:
        tag = f"{ens}_{level}" + ("_vp" if vp else "") + ("" if solo else "_nosolo")
        out = f"{base}_{tag}.musicxml"
        s = run(base + ".mp3", out, Options(ensemble=ens, level=level, vp=vp, solo=solo), log=lambda x: None)
        a = subprocess.run([py, os.path.join(HERE, "audit.py"), out], capture_output=True, text=True)
        line = a.stdout.strip().splitlines()[0]
        total += 1
        clean += line.endswith("'parallel5/8': 0}") and "'range': 0, 'crossing': 0, 'spacing': 0" in line
        print(f"  {tag:24} ear candy: {len(s['ear_candy']):2}   audit: {line}")
print(f"\nclean part-writing: {clean} / {total} scores")
print("\nLyrics alignment (simulated speech recognition):")
for name in [x for x in ("pop_keychange", "rnb", "latin", "passion_like") if x in songs]:
    r = subprocess.run([py, os.path.join(HERE, "test_lyrics.py"), os.path.join(OUT, name + ".mp3")],
                       capture_output=True, text=True)
    print("  " + (r.stdout.strip() or r.stderr[-500:]))
