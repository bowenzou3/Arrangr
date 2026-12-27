"""
Command line (a cappella: Solo + SATB / SSAA / TTBB):
    python arrangr_cli.py song.mp3                          -> song_SATB.musicxml
    python arrangr_cli.py song.mp3 --ensemble TTBB --level advanced
    python arrangr_cli.py song.mp3 --vp                     (with a beatboxer)
    python arrangr_cli.py song.mp3 --style ballad           (ballad|pop|upbeat|waltz|acoustic)
    python arrangr_cli.py song.mp3 --key-lift 1             (auto|off|1|2: final chorus up N semitones)
    python arrangr_cli.py song.mp3 --chords song            (auto|song|simple)
    python arrangr_cli.py song.mp3 --meter 3 --transpose -2 --solo-start 14.5
"""
import argparse
import json
import os
import sys

from arrangr import Options, run


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audio -> SATB + Solo MusicXML")
    ap.add_argument("audio", help="MP3 / WAV / FLAC / M4A / OGG file")
    ap.add_argument("-o", "--out", help="output .musicxml path")
    ap.add_argument("--ensemble", default="SATB", choices=["SATB", "SSAA", "TTBB"],
                    help="who sings the backing parts (the solo line is added on top)")
    ap.add_argument("--level", default="medium", choices=["easy", "medium", "advanced"],
                    help="easy: plain chords, no triplets/ear candy; advanced: every effect the song allows")
    ap.add_argument("--feel", default="auto", choices=["auto", "straight", "triplet"],
                    help="the band's groove (auto: detected per section)")
    ap.add_argument("--vp", action="store_true",
                    help="add a written vocal-percussion (beatbox) part; without it the voices carry the beat")
    ap.add_argument("--style", default="auto", choices=["auto", "ballad", "pop", "upbeat", "waltz", "acoustic"],
                    help="arranging style (default: detect from the recording)")
    ap.add_argument("--key-lift", default="auto", choices=["auto", "off", "1", "2"],
                    help="move the final chorus up 1 or 2 semitones (auto: only for pop/ballad/upbeat "
                         "songs with 2+ choruses that don't already modulate)")
    ap.add_argument("--chords", default="auto", choices=["auto", "song", "simple"],
                    help="song: every chord change in the recording; simple: max 2 chords per bar")
    ap.add_argument("--meter", type=int, choices=[3, 4], help="force beats per bar")
    ap.add_argument("--transpose", type=int, default=0, help="semitones up (+) or down (-)")
    ap.add_argument("--solo-start", type=float, help="seconds where the singer enters")
    ap.add_argument("--no-gating", action="store_true", help="give the soloist every melody note")
    ap.add_argument("--title")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    a = ap.parse_args(argv)
    out = a.out or os.path.splitext(a.audio)[0] + "_SATB.musicxml"
    opts = Options(beats_per_bar=a.meter, ensemble=a.ensemble, level=a.level, feel=a.feel, vp=a.vp, style=a.style, key_lift=a.key_lift, chord_rhythm=a.chords,
                   transpose=a.transpose, solo_start_seconds=a.solo_start,
                   solo_gating="off" if a.no_gating else "auto", title=a.title)
    s = run(a.audio, out, opts, log=lambda x: print(x, file=sys.stderr))
    if a.json:
        print(json.dumps(s, indent=2, default=str))
        return
    print(f"\n{s['title']}: Solo + {s['ensemble']} ({s['level']}), {s['key']}, {s['time_signature']}, "
          f"~{s['tempo_bpm']} BPM, {s['bars']} bars, {s['style']} style")
    for k in s["key_changes"][1:]:
        print(f"  key change at bar {k['bar']} -> {k['key']} ({k['source']})")
    if s["key_lift"]:
        kl = s["key_lift"]
        print(f"  (pivot chord {kl['pivot_chord']} leads into the lift)")
    for x in s["sections"]:
        print(f"  bars {x['bars']:>7}  {x['label']:<13} {x['choir']:<20} {x['bass']:<19} {x['dynamic']:<3} "
              f"\"{x['vowel']}\"" + (f"  ({x['note']})" if x["note"] else ""))
    if s["ear_candy"]:
        print("  ear candy: " + "; ".join(f"bar {c['bar']} {c['what']}" for c in s["ear_candy"]))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
