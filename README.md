# Arrangr v6.1: a song in, a pop a cappella chart out

Upload an MP3 (or WAV/FLAC/M4A/OGG) and get a pop a cappella arrangement as MusicXML: a **Solo**
line plus a four-part group in **SATB, SSAA or TTBB**. Every arrangement includes:
- chord symbols and section marks;
- dynamics and hairpins;
- syllables ("Oo", "Doo", "Dm", "Ba da da");
- triplets and key changes.

It opens in MuseScore (free), Finale, Sibelius, Dorico and Noteflight.

## Install and run

```bash
pip install -r requirements.txt
python app.py                         # web app: http://127.0.0.1:5000
python arrangr_cli.py song.mp3 --ensemble TTBB --level advanced
```

| Option | Values | What it does |
|---|---|---|
| `--ensemble` | SATB, SSAA, TTBB | Who sings the backing parts. The solo moves into the group's register (down an octave for TTBB, up for SSAA). |
| `--level` | easy, medium, advanced | How much colour and ear candy. Easy: plain triads, no triplets or decorations. Advanced: every effect the song allows. |
| `--feel` | auto, straight, triplet | The band's groove. Auto detects it per section. |
| `--vp` | (flag) | You have a beatboxer: write a vocal-percussion staff (kick / snare / hi-hat) where the recording has drums. Without it, the voices carry the beat. |
| `--style` | auto, ballad, pop, upbeat, waltz, acoustic | The arranging plan. Auto detects it from tempo, meter, drums and groove. |
| `--key-lift` | auto, off, 1, 2 | Moves the final chorus up a half or whole step, with a V7 pivot chord. |
| `--chords` | auto, song, simple | Chord changes as in the recording, every change, or at most two per bar. |
| `--meter`, `--transpose`, `--solo-start`, `--no-gating`, `--title`, `--json` | | As before. |

## The group is the band

- **Bass line:** where the recording has a rhythmic low end (drums and bass), the lowest voice
  sings "Dm" on the kick and bass pattern, alternating root and fifth, with walk-ups into chord
  changes. In quiet sections it sustains.
- **Upper voices:**
  - sustained pads ("Oo"), with only the lower voices humming ("Mm") in sparse openings;
  - the band's comping rhythm on "Doo" / "Bah" (staccato, with accents in upbeat songs);
  - **doo-wop triplets** when the band plays in triplets (12/8 feel);
  - in the chorus, the top voice doubles the tune while the others harmonize it.
- **Intros and interludes:** if the band has a hook where nobody sings, the group sings it.

## Pop a cappella production

The voices are treated like a studio production, keeping to "melody + bass + one background
texture" at any moment.

| Section | Pop / upbeat (no beatboxer) | With `--vp` |
|---|---|---|
| Verse | Synth-pluck "Dn" on the band's comping rhythm (accents on the "&" of 2 and 4); bass "Bm / Dm / Dn" | Same, plus kick/snare/hat |
| Pre-chorus | **Side-chain swells**: sustained "Ah" grows every bar and cuts off on the "&" of 4; long bass notes | Hi-hats on quarters, snare build in the last bar |
| Chorus | Tune on top; middle voices are the **snare** ("Ka" stabs on 2 and 4); bass is the **kick** (four on the floor) | Tune + open-voiced harmony; full groove in the VP |
| Bridge | Strip back to pure, lush harmony | VP drops out |

- **Bass attacks** imitate a bass guitar: "Bm" on downbeats, "Dm"/"Du" on beats, "Dn" plucks off the beat.
- **Body percussion** (no beatboxer): finger snaps on 2 and 4 in later verses and in the
  breakdown, plus claps in the final chorus at advanced level.
- **Contrast:** long verses change texture after 8 bars. One **stop-time** moment at the end of
  a chorus (the group hits beat 1 and cuts out, the soloist hangs). A **breakdown** down to bass
  (+ snaps) before the final chorus, then everyone slams back in.
- **Transitions:** each chorus entrance gets *one* device, varied through the song: a breathy
  **vocal riser** (sliding "hoo") out of the first pre-chorus, **one** triplet "Ba da da" fill as
  spice, and plain "Ba-da" eighth pickups elsewhere. Triplets are used sparingly by design: one
  fill per song, and in a 12/8 ballad's doo-wop backing only one triplet every few bars.
- **Voicing:**
  - at least a 5th between the bass and the voice above it (a clear low end);
  - wide open voicings in loud choruses;
  - inner voices kept under the soloist so the lead is never buried.

## Situational decisions

- **Style and section role** pick the texture. A ballad opens with a hum and saves the full
  group for the chorus; upbeat songs groove from the first bar; a waltz gets oom-pah-pah.
- **Loudness in the recording** moves a section's dynamic up or down a step.
- **"Inherent dynamics":** loud sections are voiced higher in each part's range, soft ones lower.
- **Colour tones:** add9 on major chords and m7 on minor chords, kept in the middle voices.
  They're skipped wherever they would sit a half step from the melody (a tuning risk), and
  there are no maj7 chords.
- **Voice leading:** contrary and oblique motion are preferred, with no parallel 5ths/8ves and
  resolved leading tones and 7ths. Held voices stay put while the bass moves.

## Ear candy (each effect checks the music first and is listed in the summary)

| Effect | When it fires | Level |
|---|---|---|
| Pickup fill + crescendo | One device per chorus entrance (riser, then one triplet "Ba da da", then eighth "Ba-da"), only if it can be written without crossings or parallels against every voice | medium+ |
| Vocal riser | Out of the first swelling pre-chorus in pop / upbeat songs, if no voice would dip under the one below | medium+ |
| Stop-time | Once, at the end of a non-final chorus in pop / upbeat | medium+ |
| Echo of the solo | The soloist leaves a gap after a phrase in a quiet section, and the echoed notes fit the chord | medium (1 per section), advanced (2) |
| Bell-chord entrance | Intro on sustained chords (and under the final chorus at advanced) | medium+ |
| Breakdown | Pop/upbeat/ballad: bass alone for a bar before the final chorus, *subito p*, then everyone back in (on the pivot chord if there's a lift) | medium+ |
| 4-3 suspension | On the final chord, in a voice holding the 3rd | medium+ |
| add9 final chord | Major ending, in an inner voice that was doubling the root | medium+ |
| Swell (< >) | Long held chords in ballads and acoustic songs | medium+ |
| Moving inner voice | Neighbour-note motion in long pads, if it doesn't clash with or crowd the other voices | advanced |
| Bass walk-ups | Leaps of a 3rd to a 5th into the next chord, if they don't clash or make parallels | medium+ |

A final **proof-reading pass** scans the finished parts like an auditor and repairs anything that
slipped through at section seams. It changes only inner notes, never the tune.

## Tests

```bash
python tests/run_tests.py
```
This generates five songs with exact ground truth (pop with a real key change, a 12/8 ballad, an
upbeat minor dance track, a waltz, and a strummed acoustic song). The singers breathe between
phrases and sing triplets. It then arranges each song in several ensemble/level combinations and
audits every score for range, crossing, spacing and parallel 5ths/8ves.

Results on the full 5 songs × 3 ensembles × 3 levels matrix (45 scores):
- **44 are fully clean.** The 8 VP versions (4 songs × SATB/TTBB) are clean too.
- Each arrangement has exactly one triplet fill.
- The other one has a single moment where the tune leaps 14 semitones above a held alto. No alto
  note fits there without crossing the tune, so it's left alone.

## Known limits

- The tests use synthetic songs. Real recordings (reverb, backing vocals, loud guitars) will score
  lower, mostly on melody and section boundaries.
- Breaths are only detected when the accompaniment doesn't keep re-striking the singer's pitch. In
  a busy pop mix a breath can come out as a held note, so echoes are rarer there.
- Triplet notes in the melody are found reliably when the pitch is tracked: 21 of 30 in the test
  ballad, fewer under heavy drums.
- No lyrics yet: the soloist's line has no words.
