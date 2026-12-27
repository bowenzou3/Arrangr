"""Arrange a generated test song and score the MusicXML output against its ground truth.
    python tests/eval_song.py songs/pop_keychange.mp3 [--key-lift auto|off|1|2] [--style ...]
"""
import json
import os
import sys

import music21 as m21

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arrangr import Options, run  # noqa: E402

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def family(label):
    """root + triad quality (G and Gmaj7 are the same family; G and Gm are not)."""
    if label is None:
        return None
    q = "m" if (label.endswith("m") or "m7" in label and "maj7" not in label or "dim" in label) else ""
    root = label.rstrip("m7majdisu4")
    return (NAMES.index(root) if root in NAMES else root, q)


def main(argv):
    audio = argv[0]
    args = dict(zip(argv[1::2], argv[2::2]))
    gt = json.load(open(audio[:-4] + ".json"))
    out = audio[:-4] + "_SATB.musicxml"
    opts = Options(key_lift=args.get("--key-lift", "auto"), style=args.get("--style", "auto"))
    s = run(audio, out, opts, log=lambda x: None)
    m = gt["beats_per_bar"]
    lift_bar = s["key_lift"]["bar"] if s["key_lift"] else None
    lift_amt = s["key_lift"]["semitones"] if s["key_lift"] else 0

    def gt_shift(beat):
        return lift_amt if lift_bar and beat >= (lift_bar - 1) * m else 0

    sc = m21.converter.parse(out)
    solo = sc.parts[0].flatten()
    sol = [(float(n.offset), n.pitch.midi) for n in solo.notes if isinstance(n, m21.note.Note)]
    # merge tied continuations
    sol2 = []
    for n in solo.notes:
        if isinstance(n, m21.note.Note) and not (n.tie and n.tie.type in ("stop", "continue")):
            sol2.append((float(n.offset), n.pitch.midi))
    hit = sum(any(abs(o - st) <= 0.5 and p == mm + gt_shift(st) for o, p in sol2) for st, d, mm in gt["voice_notes"])
    prec = sum(any(abs(o - st) <= 0.5 and p == mm + gt_shift(st) for st, d, mm in gt["voice_notes"]) for o, p in sol2)
    # chords: chord symbol sounding on each beat (pivot bar before a lift is the arranger's choice)
    syms = sorted((float(c.offset), c.figure) for c in solo.getElementsByClass(m21.harmony.ChordSymbol))
    ok = tot = 0
    for b, lab in enumerate(gt["beat_chords"]):
        if lab is None or (lift_bar and (lift_bar - 1) * m - 2 <= b < (lift_bar - 1) * m):
            continue
        cur = None
        for o, f in syms:
            if o <= b + 1e-6:
                cur = f
        f = family(cur.replace("b", "#").replace("-", "b") if cur else None)
        # convert flat spellings to pitch class
        if cur:
            r = cur[0] + ("#" if len(cur) > 1 and cur[1] == "#" else "")
            pc = NAMES.index(cur[0]) + (1 if "#" in cur[:2] else -1 if len(cur) > 1 and cur[1] in "b-" else 0)
            f = (pc % 12, "m" if family(cur)[1] == "m" else "")
        g = family(lab)
        g = ((g[0] + gt_shift(b)) % 12, g[1])
        tot += 1
        ok += f == g
    det = " | ".join(f"{x['bars']} {x['label']}" for x in s["sections"])
    truth = " | ".join(f"{x['start_bar']}-{x['start_bar'] + x['bars'] - 1} {x['type']}" for x in gt["sections"])
    print(f"=== {gt['name']}")
    print(f"  style    {s['style']:9} (truth {gt['groove']})   tempo {s['tempo_bpm']} ({gt['tempo']})   meter {s['time_signature']}")
    print(f"  keys     {[(k['bar'], k['key'], k['source']) for k in s['key_changes']]}   truth {gt['key']}"
          + ("".join(f", +{x['transpose']} at bar {x['start_bar']}" for x in gt['sections'] if x['transpose'] and x['start_bar'] == min(y['start_bar'] for y in gt['sections'] if y['transpose']))))
    if s["key_lift"]:
        kl = s["key_lift"]
        print(f"  lift     bar {kl['bar']}: {kl['from']} -> {kl['to']} via {kl['pivot_chord']}")
    print(f"  form     {det}")
    print(f"  truth    {truth}")
    print("  choir    " + " | ".join(f"{x['label']}: {x['choir']} {x['dynamic']}" for x in s["sections"]))
    print(f"  chords (family, every beat) {ok}/{tot} = {ok / tot:.0%}   melody recall {hit}/{len(gt['voice_notes'])}"
          f" = {hit / len(gt['voice_notes']):.0%}  precision {prec}/{len(sol2)} = {prec / max(1, len(sol2)):.0%}")


if __name__ == "__main__":
    main(sys.argv[1:])
