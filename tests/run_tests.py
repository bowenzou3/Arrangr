"""Generate the five genre test songs, arrange them, score against ground truth, and audit
the part-writing in all three ensembles.
    python tests/run_tests.py              (about 6 minutes)
    python tests/run_tests.py --quick      (SATB only, about 2 minutes)
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
py = sys.executable
quick = "--quick" in sys.argv
subprocess.run([py, os.path.join(HERE, "songgen.py"), OUT], check=True)
sys.path.insert(0, ROOT)
from arrangr import Options, run  # noqa: E402

for name in ["pop_keychange", "ballad", "upbeat_minor", "waltz", "acoustic"]:
    base = os.path.join(OUT, name)
    r = subprocess.run([py, os.path.join(HERE, "eval_song.py"), base + ".mp3"], capture_output=True, text=True)
    print(r.stdout.rstrip() or r.stderr[-1500:])
    combos = [("SATB", "medium")] if quick else [("SATB", "medium"), ("SSAA", "advanced"), ("TTBB", "easy"),
                                                  ("TTBB", "advanced")]
    if not quick:
        combos = combos + [("SATB", "advanced+vp")]
    for ens, level in combos:
        vp = level.endswith("+vp")
        lv = level.replace("+vp", "")
        out = f"{base}_{ens}_{level.replace('+', '_')}.musicxml"
        s = run(base + ".mp3", out, Options(ensemble=ens, level=lv, vp=vp), log=lambda x: None)
        a = subprocess.run([py, os.path.join(HERE, "audit.py"), out], capture_output=True, text=True)
        print(f"  {ens} {level:12} ear candy: {len(s['ear_candy']):2}   audit: {a.stdout.strip().splitlines()[0]}")
