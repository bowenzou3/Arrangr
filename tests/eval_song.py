"""Arrange a generated test song and score the MusicXML output against its ground truth.
    python tests/eval_song.py songs/pop_keychange.mp3 [--key-lift auto|off|1|2] [--genre ...]

The output's bar 1 is aligned to the truth with the time the arranger reports for it, so a
spoken intro (no beat) or trimmed lead-in doesn't shift the comparison.
"""
import json
import os
import sys

import music21 as m21

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arrangr import Options, run  # noqa: E402

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
GENRE_OK = {          # acceptable answers for the older test songs, whose genre is ambiguous
    "pop_keychange": {"pop"}, "ballad": {"pop", "rnb", "country"}, "upbeat_minor": {"pop", "edm"},
    "waltz": {"country", "pop", "rnb"}, "acoustic": {"country", "pop"}, "passion_like": {"hiphop", "rnb"},
}


def family(label):
    if label is None:
        return None
    q = "m" if (label.endswith("m") or "m7" in label and "maj7" not in label or "dim" in label) else ""
    root = label.rstrip("m7majdisu4")
    return (NAMES.index(root) if root in NAMES else root, q)


def sym_family(cur):
    pc = NAMES.index(cur[0]) + (1 if "#" in cur[:2] else -1 if len(cur) > 1 and cur[1] in "b-" else 0)
    body = cur[1:].lstrip("#b-")
    minor = body.startswith("m") and not body.startswith("maj") or "dim" in body or body.startswith("o")
    return (pc % 12, "m" if minor else "")


def is_triplet(x):
    return abs(x * 4 - round(x * 4)) > 1e-3          # not on a 16th-note position


def main(argv):
    audio = argv[0]
    args = dict(zip(argv[1::2], argv[2::2]))
    gt = json.load(open(audio[:-4] + ".json"))
    out = audio[:-4] + "_SATB.musicxml"
    opts = Options(key_lift=args.get("--key-lift", "auto"), genre=args.get("--genre", "auto"))
    s = run(audio, out, opts, log=lambda x: None)
    m = gt["beats_per_bar"]
    B = 60.0 / gt["tempo"]
    off = int(round((s["bar1_time"] - gt["first_downbeat_time"]) / B))     # truth beat = out beat + off
    lift_bar = s["key_lift"]["bar"] if s["key_lift"] else None
    lift_amt = s["key_lift"]["semitones"] if s["key_lift"] else 0

    def gt_shift(out_beat):
        return lift_amt if lift_bar and out_beat >= (lift_bar - 1) * m else 0

    sc = m21.converter.parse(out)
    solo = sc.parts[0].flatten()
    sol = []
    for n in solo.notes:
        if isinstance(n, m21.note.Note) and not (n.tie and n.tie.type in ("stop", "continue")):
            sol.append((float(n.offset), float(n.quarterLength), n.pitch.midi))
    truth = [(st - off, d, mm) for st, d, mm in gt["voice_notes"]]
    hit = exact = 0
    for st, d, mm in truth:
        cand = [o for o, _, p in sol if abs(o - st) <= 0.5 and p == mm + gt_shift(st)]
        if cand:
            hit += 1
            exact += min(abs(o - st) for o in cand) < 1e-3
    prec = sum(any(abs(o - st) <= 0.5 and p == mm + gt_shift(o) for st, d, mm in truth) for o, _, p in sol)
    trip_out = sum(is_triplet(o) for o, _, _ in sol)
    xs = [float(n.offset) for n in solo.notes if isinstance(n, m21.note.Note) and n.notehead == "x"
          and not (n.tie and n.tie.type in ("stop", "continue"))]
    rap_gt = [st - off for st, _, _ in gt.get("rap_notes", [])]
    trip_gt = sum(is_triplet(st) for st, _, _ in gt["voice_notes"])

    syms = sorted((float(c.offset), c.figure) for c in solo.getElementsByClass(m21.harmony.ChordSymbol))
    if not syms and len(sc.parts) > 1:
        for p in sc.parts:
            syms = sorted((float(c.offset), c.figure) for c in p.flatten().getElementsByClass(m21.harmony.ChordSymbol))
            if syms:
                break
    ok = tot = 0
    for tb, lab in enumerate(gt["beat_chords"]):
        b = tb - off                                  # output beat
        if lab is None or b < 0 or (lift_bar and (lift_bar - 1) * m - 2 <= b < (lift_bar - 1) * m):
            continue
        cur = None
        for o, f in syms:
            if o <= b + 1e-6:
                cur = f
        f = sym_family(cur) if cur else None
        g = family(lab)
        g = ((g[0] + gt_shift(b)) % 12, g[1])
        tot += 1
        ok += f == g
    det = " | ".join(f"{x['bars']} {x['label']}" for x in s["sections"])
    ob = off / m
    truth_form = " | ".join(f"{x['start_bar'] - ob:g}-{x['start_bar'] + x['bars'] - 1 - ob:g} {x['type']}"
                            for x in gt["sections"])
    g_ok = s["genre"] in GENRE_OK.get(gt["name"], {gt.get("genre", gt["groove"])})
    print(f"=== {gt['name']}")
    print(f"  genre    {s['genre']:8} ({'ok' if g_ok else 'WRONG'}, truth {gt.get('genre', gt['groove'])})   "
          f"tempo {s['tempo_bpm']} ({gt['tempo']})   meter {s['time_signature']}   bar-1 offset {off:+d} beats")
    print(f"  keys     {[(k['bar'], k['key'], k['source']) for k in s['key_changes']]}   truth {gt['key']}")
    if s["key_lift"]:
        kl = s["key_lift"]
        print(f"  lift     bar {kl['bar']}: {kl['from']} -> {kl['to']} via {kl['pivot_chord']}")
    print(f"  form     {det}")
    print(f"  truth    {truth_form}")
    print("  choir    " + " | ".join(f"{x['label']}: {x['choir']} {x['dynamic']}" for x in s["sections"]))
    print(f"  chords (family, every beat) {ok}/{tot} = {ok / max(1, tot):.0%}   melody recall {hit}/{len(truth)}"
          f" = {hit / max(1, len(truth)):.0%}  precision {prec}/{len(sol)} = {prec / max(1, len(sol)):.0%}"
          f"  exact onset {exact}/{max(1, hit)} = {exact / max(1, hit):.0%}")
    print(f"  triplets in the solo: {trip_out} written, {trip_gt} in the recording")
    if rap_gt or xs:
        rec = sum(any(abs(x - r) <= 0.26 for x in xs) for r in rap_gt)
        wrong = sum(not any(abs(x - r) <= 0.5 for r in rap_gt) for x in xs)
        print(f"  rap: {rec}/{len(rap_gt)} rapped syllables written as rhythm (x), {wrong} x-notes outside the rap")


if __name__ == "__main__":
    main(sys.argv[1:])
