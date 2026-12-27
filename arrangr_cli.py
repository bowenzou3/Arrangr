"""
Command line (a cappella: Solo + SATB / SSAA / TTBB, or the group alone):
    python arrangr_cli.py song.mp3                          -> song_SATB.musicxml
    python arrangr_cli.py song.mp3 --ensemble TTBB --level advanced
    python arrangr_cli.py song.mp3 --no-solo                (no soloist: the top voice sings the tune)
    python arrangr_cli.py song.mp3 --vp                     (with a beatboxer)
    python arrangr_cli.py song.mp3 --lyrics words.txt       (your lyrics; or .lrc with timings)
    python arrangr_cli.py song.mp3 --lyrics off             (no words; default: auto = speech
                                                             recognition if faster-whisper is installed)
    python arrangr_cli.py song.mp3 --genre hiphop           (hiphop|pop|rock|rnb|latin|country|edm)
    python arrangr_cli.py song.mp3 --key-lift 1             (auto|off|1|2: final chorus up N semitones)
    python arrangr_cli.py song.mp3 --chords song            (auto|song|simple)
    python arrangr_cli.py song.mp3 --meter 3 --transpose -2 --solo-start 14.5
"""
import argparse
import json
import os
import sys

from arrangr import Options, run
from arrangr.genres import GENRES, normalize_genre


def _genre(x: str) -> str:
    try:
        return normalize_genre(x) or "auto"
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Audio -> a cappella (Solo +) SATB / SSAA / TTBB MusicXML")
    ap.add_argument("audio", help="MP3 / WAV / FLAC / M4A / OGG file")
    ap.add_argument("-o", "--out", help="output .musicxml path")
    ap.add_argument("--ensemble", default="SATB", choices=["SATB", "SSAA", "TTBB"],
                    help="who sings the backing parts")
    ap.add_argument("--no-solo", action="store_true",
                    help="no soloist: the top voice of the group sings the tune")
    ap.add_argument("--level", default="medium", choices=["easy", "medium", "advanced"],
                    help="easy: plain chords, no ear candy; advanced: every effect the song allows")
    ap.add_argument("--feel", default="auto", choices=["auto", "straight", "triplet"],
                    help="the band's groove (auto: detected; triplets are written only where it swings)")
    ap.add_argument("--vp", action="store_true",
                    help="add a written vocal-percussion (beatbox) part; without it the voices carry the beat")
    ap.add_argument("--genre", default="auto", type=_genre, metavar="{auto," + ",".join(GENRES) + "}",
                    help="arranging genre (default: detect from the recording)")
    ap.add_argument("--style", help=argparse.SUPPRESS)            # Arrangr <= 6 name for --genre
    ap.add_argument("--key-lift", default="auto", choices=["auto", "off", "1", "2"],
                    help="move the final chorus up 1 or 2 semitones (auto: pop / R&B / country / rock "
                         "and ballads with 2+ choruses that don't already modulate)")
    ap.add_argument("--chords", default="auto", choices=["auto", "song", "simple"],
                    help="song: every chord change in the recording; simple: max 2 chords per bar")
    ap.add_argument("--meter", type=int, choices=[3, 4], help="force beats per bar")
    ap.add_argument("--transpose", type=int, default=0, help="semitones up (+) or down (-)")
    ap.add_argument("--solo-start", type=float, help="seconds where the singer enters")
    ap.add_argument("--no-gating", action="store_true", help="give the soloist every melody note")
    ap.add_argument("--lyrics", default="auto",
                    help="auto (speech recognition, needs `pip install faster-whisper`), off, or a .txt / .lrc file")
    ap.add_argument("--whisper-model", default="base", choices=["tiny", "base", "small", "medium", "large-v3"],
                    help="speech-recognition model size (bigger: better words, slower)")
    ap.add_argument("--language", help="language of the lyrics, e.g. en (default: detect)")
    ap.add_argument("--title")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    a = ap.parse_args(argv)
    out = a.out or os.path.splitext(a.audio)[0] + f"_{a.ensemble}.musicxml"
    genre = a.genre if a.genre != "auto" else (a.style or "auto")
    opts = Options(beats_per_bar=a.meter, ensemble=a.ensemble, level=a.level, feel=a.feel, vp=a.vp,
                   genre=genre, solo=not a.no_solo, key_lift=a.key_lift, chord_rhythm=a.chords,
                   transpose=a.transpose, solo_start_seconds=a.solo_start,
                   solo_gating="off" if a.no_gating else "auto", title=a.title,
                   lyrics=a.lyrics, whisper_model=a.whisper_model, language=a.language)
    s = run(a.audio, out, opts, log=lambda x: print(x, file=sys.stderr))
    if a.json:
        print(json.dumps(s, indent=2, default=str))
        return
    who = f"Solo + {s['ensemble']}" if s["solo"] else s["ensemble"]
    print(f"\n{s['title']}: {who} ({s['level']}), {s['key']}, {s['time_signature']}, "
          f"~{s['tempo_bpm']} BPM, {s['bars']} bars, {s['genre_name']} ({s['genre_chosen_by']})")
    for k in s["key_changes"][1:]:
        print(f"  key change at bar {k['bar']} -> {k['key']} ({k['source']})")
    if s["key_lift"]:
        kl = s["key_lift"]
        print(f"  (pivot chord {kl['pivot_chord']} leads into the lift)")
    elif s.get("key_lift_skipped"):
        print(f"  no final-chorus lift: {s['key_lift_skipped']}")
    for a in s.get("key_change_anchors", []):
        bits = []
        if a.get("anchor"):
            bits.append(f"{a['anchor']['voice']} anchor on {a['anchor']['note']}")
        if a.get("bass_walk"):
            bits.append("bass walks into the new root")
        if bits:
            print(f"  bar {a['bar']} into {a['to']}: " + ", ".join(bits))
    for x in s["sections"]:
        print(f"  bars {x['bars']:>7}  {x['label']:<13} {x['choir']:<28} {x['bass']:<19} {x['dynamic']:<3} "
              f"\"{x['vowel']}\"" + (f"  ({x['note']})" if x["note"] else ""))
    ly = s.get("lyrics") or {}
    if ly.get("source"):
        print(f"  lyrics ({ly['source']}): " + ", ".join(f"{k} {v}" for k, v in ly.items() if k != "source"))
    elif ly.get("hint"):
        print(f"  lyrics: none ({ly['hint']} to add them)")
    if s.get("rap_sections"):
        print("  rap (written as rhythm): bars " + ", ".join(s["rap_sections"]))
    if s["ear_candy"]:
        print("  ear candy: " + "; ".join(f"bar {c['bar']} {c['what']}" for c in s["ear_candy"]))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
