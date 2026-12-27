# Arrangr v8.3: a song in, an a cappella chart out

Upload an MP3 (or WAV/FLAC/M4A/OGG) and get an a cappella arrangement as MusicXML: a four-part
group in **SATB, SSAA or TTBB**, with or without a **Solo** line. Every arrangement includes:
- with a soloist, a top voice with its own part (a halo above the solo, harmony under it, or
  backbeat stabs); it doubles the solo only in the final chorus;
- chord symbols and section marks;
- dynamics and hairpins;
- syllables chosen to imitate each instrument's envelope ("Bum", "Dn", "Chk", "Doo", "Ah", "Mm");
- the solo's **lyrics**, split into syllables under its notes;
- **rap** verses written as rhythm (x noteheads);
- key changes the group can tune: at most one added lift, with a held common tone and a bass walk
  into the new key.

It opens in MuseScore (free), Finale, Sibelius, Dorico and Noteflight. Arrangr reads seven genres:
**hip-hop / rap, pop, rock, R&B / soul, Latin, country, electronic / EDM**.

## Install and run

```bash
pip install -r requirements.txt
python app.py                         # web app: http://127.0.0.1:5000
python arrangr_cli.py song.mp3 --ensemble TTBB --level advanced
python arrangr_cli.py song.mp3 --no-solo --genre hiphop
python arrangr_cli.py song.mp3 --lyrics words.txt     # or let it listen: pip install faster-whisper
```

| Option | Values | What it does |
|---|---|---|
| `--ensemble` | SATB, SSAA, TTBB | Who sings. A soloist moves into the group's register (down an octave for TTBB, up for SSAA). |
| `--no-solo` | (flag) | No soloist. The top voice of the group sings the tune, and every effect leaves that line alone. |
| `--genre` | auto, hiphop, pop, rock, rnb, latin, country, edm | The arranging plan. Auto detects it from the recording (see below). |
| `--level` | easy, medium, advanced | How much colour and ear candy. |
| `--feel` | auto, straight, triplet | The band's groove. Auto: triplets only where the band really swings. |
| `--vp` | (flag) | You have a beatboxer: write a vocal-percussion staff where the recording has drums. |
| `--key-lift` | auto, off, 1, 2 | Moves the final chorus up a half or whole step, with a V7 pivot chord. Auto adds it only when it is earned (see v8.2). |
| `--chords` | auto, song, simple | Chord changes as in the recording, every change, or at most two per bar. |
| `--lyrics` | auto, off, a .txt or .lrc file | Auto: speech recognition if faster-whisper is installed (else no words). A file: your lyrics, one sung line per line, or .lrc lines with [mm:ss] times. |
| `--whisper-model` | tiny, base, small, medium, large-v3 | Recognition model size: bigger is more accurate and slower. |
| `--language` | e.g. en | The lyrics' language (default: detect). |
| `--meter`, `--transpose`, `--solo-start`, `--no-gating`, `--title`, `--json` | | As before. |

## What's new in v8.3: the top voice stops doubling the soloist

In contemporary a cappella, the sopranos (the top voice in SSAA/TTBB) don't sing the solo note
for note. Doubling makes the texture heavy and choral, and it ties the soloist's hands: every
run, scoop or late entrance clashes. Now, whenever there is a soloist, the top voice gets its
own job in every chorus except the last.

**Top voice: halo.** This is the default for sustained choruses.
- The top voice holds a high chord tone above the solo, on "Oo". It prefers the 5th, then the
  9th or 7th; the root and 3rd sound like doubling the chord.
- It is marked one dynamic softer than the rest of the group.
- It moves as little as possible between chords, never sits a half step from the solo, and
  always stays at least 3 semitones above the solo.
- If one chord leaves no room above the solo, it steps under for that chord, by step, never by
  a leap.

**Top voice: harmony under the solo.** This is for when the soloist sits too high for a halo
(belting).
- The top voice sings a 3rd or 6th below, on the solo's long notes only. It skips the fast
  lyrics, so the line stays simpler than the lead and the lead cuts through on top.

**Top voice: on the stabs.** In punchy choruses (pop, Latin, EDM) it joins the altos and
tenors on the backbeat hits, like a horn section.

**Doubling is kept for the final chorus only,** the biggest hook. On "easy", even the final
chorus gets harmony instead.

**Answering the solo:** these choruses are now open to the ear-candy echoes of the soloist's
phrase endings. The top voice repeats the last few notes in the solo's pauses, a short
call-and-response that fills the gap without stepping on the words.

**The summary says which one each section got,** for example "sustained chords + halo above
the solo".

**Results on the test songs** (13 songs × the 5 option sets with a soloist):
- choruses before the last: 70 halo, 27 stabs, 9 harmony underneath;
- 8 where none fit: there the top voice stays in the backing chords, under the solo;
- 60 final choruses doubled.

Part-writing is still clean on all 104 test charts. To keep it that way, the proof-reader can now
also re-pitch just the end of a held note, when that is the only way out of a parallel.

## What's new in v8.2: key changes the group can tune

With no piano to give the new key, every modulation is a tuning risk. Arrangr now treats a key
change as something to earn, cap, and anchor.

**When Arrangr adds a lift (auto mode)**
- **Only one, and only into the final chorus,** after a chorus has already been heard.
- **Not if the recording already modulates** after the first chorus, or changes key twice.
  The song has already spent its lift, and every extra key is one more the group must find on
  its own.
- **Not if it would tire the singer:**
  - with a soloist: the line's highest note must fit, and its middle (median) must sit at least
    7 semitones below the top;
  - without one: the tune must fit the top voice with room to spare.
  - If a whole step is too high, Arrangr tries a half step; if that is too high too, it skips
    the lift.
- **The summary says why** when it doesn't lift, for example "the final chorus already sits
  high for the soloist; a lift would tire them" (the country song).
- `--key-lift 1` or `2` still forces it.

**How it anchors the change**
- **Held common tone:** over the pivot chord, an inner voice holds a note that the old chord and
  the pivot share. When the group drops out before the pivot (a breakdown), it holds the note
  that the pivot and the first new chord share instead.
  - It can step onto that note from a whole step away.
  - If no chord tone is shared, the voice moves by a half step, the smallest move there is.
  - The voice's staff is marked, for example "hold C#".
- **Bass walk:** over the pivot chord, the bass walks up the new key's scale into the first new
  chord's root: 5-6-7-1 when the chorus starts on the tonic (in a minor key, with the raised
  7th). It is marked "walk up to F#".
- **Rehearsal note:** the final chorus's note spells out the plan, for example "key change: up a
  whole step; sopranos hold C# from the pivot chord into the new key, basses walk up into F#".
- **Key changes in the recording** get the held note (or half step) across the seam too. A
  distant one (a tritone, or three or more steps around the circle of fifths) also gets a note
  naming the pitch to find it from.
- **Spelling:** the pivot bar is written in the new key (E#, not F, on the way up to F# major).
- **Safety:** every anchor is checked for range, crossings, spacing and parallels before it is
  kept.

**Results on the five test songs that usually get a lift (ballad, waltz, acoustic, rock, R&B; 8 option sets each)**
- 38 added lifts. 35 have an anchor: 31 a bass walk, 27 a held or half-step note.
- The 3 without an anchor are no-soloist charts where the top voice sings the tune and the
  others have nowhere to go.
- Part-writing is still clean on all 104 test charts.
- **Also fixed:** a stray "melody" note far below the singer's range (the tracker following the
  bass in a breakdown) no longer reaches the solo staff.

## What's new in v8.1

- **Sections:** every test song now has the right form, boundaries on the right bar.
  - EDM's first chorus was cut 2 bars short by a short break in the beat. A gap of 2 bars or less
    after a sung section now counts as that section's tail, not a new section.
  - A drop that comes back after the last chorus is called an interlude, not the outro.
  - A verse whose second half sounds different (louder, higher) stays a verse when it repeats the
    first half's chords. This fixed the acoustic, R&B and country songs, where that half was
    called a pre-chorus and the boundary came out 2 bars off.
  - The summary shows a verse as one span when both halves are arranged the same way.
- **Country chords: 75% → 96%.** A boom-chick bass plays the root on 1 and the fifth on 3. The
  fifth was being heard as a new root, so G became D and A became E. When most bars alternate
  root and fifth, Arrangr now reads the bass from the downbeat for the whole bar. No other song
  changed.
- **Part-writing: 104 of 104 clean.** The last three were no-soloist charts where the tune sits at
  the bottom of its voice. The proof-reader can now:
  - move a voice to any chord tone in reach to fix wide spacing (before, it only tried an octave);
  - re-pitch the note just before a parallel when the note after has nowhere to go;
  - check every change against the notes on both sides, so two fixes can't undo each other.

## What's new in v8

### Lyrics under the solo

- **Speech recognition** (faster-whisper, if installed) gives every word with its time. The words
  are split into syllables (pyphen) and laid onto the solo's notes:
  - one syllable per note, with hyphens (begin / middle / end) so notation programs draw them;
  - extra notes in a word become a melisma on its last syllable;
  - if a word has more syllables than notes, the leftovers share the last note.
- **Re-attacks from the words:** a new word starting in the middle of a held note is a
  re-attack the pitch tracker merged (reverb, repeated notes), so the note is split there.
- **Your own lyrics:** a lyrics file (`--lyrics`, or the box in the web app) is laid onto the sung
  phrases line by line, with one syllable per note. An .lrc file's [mm:ss] times anchor each line.
- **Without a soloist:** the words go under the tune in the top voice.

Speech-recognition models can't be downloaded in the environment where Arrangr was built and
tested, so the recognizer itself is untested on real songs. Its word-to-note alignment is tested
by `tests/test_lyrics.py`, which feeds the pipeline invented words with realistic timing jitter
on the test songs' true sung notes. The share of syllables that land on the right note:
- pop: 90%;
- R&B: 81%;
- Passionfruit-like: 59% (reverb hides 45% of its notes from the pitch tracker).

### Rap

A rapped syllable slides through a few semitones and never settles; a sung note holds its pitch
through the vibrato. Arrangr measures each note's steadiness. On the test songs, sung notes score
0.96+ at the median and rapped ones 0.67, so a section whose median is below 0.8 is a rap verse.
- **Notation:** rap verses are written as rhythm (x noteheads on one line), with the words when
  recognition is available. The rhythm then comes from the words' timings.
- **Backing:** the group backs the rapper instead of doubling a "tune" that isn't there.
- **Without a soloist,** a "Rap" staff is kept for those verses only.

On the rapped test song, 160 of 180 rapped syllables are written as rhythm, and no sung song gets
a false rap verse.

### Syllables from the instrument's envelope

For every section, Arrangr measures how the band's chords and the bass behave after each attack:
how much is still sounding half a beat later (or just before the next attack).

| Measured (test songs) | Chords → upper voices | Bass |
|---|---|---|
| Cuts off at once (stabs, plucks: 0.1-0.3) | "Bap" brass stabs when loud, else "Dn" plucks, short with air | "Bum" punchy downbeat (pop / rock / R&B / country), "Dm" on beats, "Dn" syncopated staccato |
| Rounder (piano, strums, chugs: 0.3-0.6) | "Doo", up to a beat long | |
| Rings (Rhodes, pads: 0.6+) | "Doo", allowed to ring two beats | "Dum" / held notes ring |

Rules applied whatever the envelope:
- **Country boom-chick:** "Chk" on 2 and 4.
- **EDM and hip-hop builds:** "Zzz" (a buzzing synth build), and the riser into the drop is a
  "Shh" white-noise sweep in x noteheads.
- **Sustained bass:** "Doo" legato roots.
- **Pads:** "Oo" in verses and "Ah" in choruses. Voices below A3 sing the darker "Oh" (bright
  vowels low in the chord get muddy).
- **Intros and outros:** "Mm".
- **Fast 16th runs** alternate tongue positions ("Di-ga-di-ga", "Du-ga") instead of repeating one
  consonant.

### Weak spots from v7, improved

- **Sections in loop songs:**
  - A lead-in or tail joins the hook only if it's closer to the hook than to the verse, in register
    and loudness together.
  - A run of one-off sections between two choruses is the bridge.
  - Over one loop, sections that are much louder or quieter than each other aren't the same
    section.
  - Within one harmony, repeats whose tune sits 4+ semitones higher form a separate section (an EDM
    chorus over the verse's loop).

  The hip-hop, rapped hip-hop and Passionfruit-like test songs now come out exactly right, bridge
  included. The EDM song gets verse, pre-chorus, chorus and drops in the right places.
- **Chords:**
  - A second chord pass, once the bar lines are known, takes half of each beat's evidence from its
    half bar. A chord struck on 2 and 4 then speaks for the beats where only the bass plays.
  - The minor-key chord table now includes the natural-minor v and v7 (Em7 in A minor), so
    they're no longer pushed to E7.
  - Results: country 69% → 75%, hip-hop 75% → 82%; everything else 92-100%.

## What changed in v7

### Rhythm: tighter, and triplets only where they belong

**Tempo** is chosen among candidates (½, ⅔, ¾, 1, 4/3, 3/2 and 2 times the tracker's first guess).
Each candidate is scored on:
- pulse strength at one beat and at two;
- how well the strong onsets fit a straight 16th grid;
- a broad tempo prior;
- a half-time check: if the kick or snare keeps hitting between the beats, the real beat is twice
  as fast.

This fixed rock and EDM, which were read at half speed, and reggaeton, where the dembow pulled the
tempo to 4/3. The beat period is a trimmed mean, not a frame-quantized median, so 126 BPM reads as
126, not 123.

**Downbeats** use the drums when there's a clean backbeat (kick on 1, snare on 2 and 4). Chord
changes still decide between 1 and 3. Off-beat patterns like dembow are left to the chords.

**Melody rhythm** is written on a straight 8th/16th grid. Triplets are written only where:
- the band swings (12/8 or shuffle, detected from the comping and the hi-hats), or
- a melody makes an unmistakable triplet: exactly three notes, evenly spaced across one beat.

On the 12 test songs, straight songs get 0 triplets, and the two swung songs get them where the
recording has them. A tempo off by 4/3 used to turn 16ths into fake triplets; that can't happen
any more.

**Fills** never use triplets in a straight song. The once-per-song "spice" pickup is a 16th-note
"Ba da ba da" in punchy genres (an eighth "Ba-da" otherwise). Triplet fills are reserved for songs
that swing.

### Pitch

- **Tuning:** recordings that aren't at A440 are corrected, for both the melody and the chords.
- **Notes:** each note's pitch is the median of its middle, so scoops and falls don't count. A
  note keeps going while the pitch stays within ¾ semitone of its centre, so vibrato doesn't
  split it.
- **Low voices** (a big one for rap and R&B): a low singer's fundamental is weak, so trackers lock
  onto the 2nd, 3rd or 5th harmonic. Arrangr tests each stretch for the singer's *other*
  harmonics and moves it down when they're there. On the test songs, wrong stretches score
  0.7–1.4 and correct ones 0.0–0.3. Hip-hop melody went from 44% to 78–81%, and the
  Passionfruit-like test from 7% to 55%.
- **Chords** are heard from the band:
  - the sung line's harmonics are turned down before the chords are matched;
  - the chords' quality is judged mostly from the upper register;
  - the bass's odd overtones (its 3rd harmonic is a 5th above) are damped, so a bass on the 5th
    no longer turns D into Asus.
  - The bass still votes for the root, and a little for the 5th (alternating bass).

### Structure

- **Spoken intros:** pitched talking before the music starts is not taken for a tune, and a
  one-beat "chord" in silence or talking doesn't start the song.
- **Songs built on one chord loop** (most hip-hop, Passionfruit) are split into verse and hook
  by what's sung over the loop. Over one loop, a short lead-in is the hook's first half, not a
  pre-chorus.
- **Same chords, different sections:** sections that share chords but not loudness (the drums
  come in) are told apart.
- **Phrases** are counted from the end of the intro, which can be up to 16 bars long.
- **Timbre** is standardized over the bars that actually sound, so silence around the song doesn't
  move boundaries.

### Robustness

Each stage that can fail on an odd recording has a fallback:
- the structure falls back to plain 8-bar sections;
- the labels fall back to a verse/chorus plan;
- if the ear candy or the proof-reading fails, the plain arrangement is kept.

A strange song gets a simpler chart instead of an error.

## Genres

Detection scores each genre's fingerprints. Pop is the default; another genre has to show its own
evidence to beat it.

| Genre | What Arrangr listens for | How it arranges |
|---|---|---|
| Hip-hop / rap | 808 sub-bass, tempo under 100, a low narrow 16th-note vocal, syncopated low end | Low hums ("Mm") and "Dn" plucks over a heavy syncopated bass that follows the 808; the hook gets "Ka" snare stabs |
| Pop | (default) | Pads in verse 1, "Dn" synth plucks later, side-chain swell pre-chorus, tune + "Ka" on 2 and 4 + four-on-the-floor bass in the chorus |
| Rock | Distorted guitars (spectral flatness), hard backbeat, plain triads, tempo 100+ | Driving "Dah" eighths, swelling pre-chorus, big open choruses, no colour tones |
| R&B / soul | 7th chords, shuffle/triplet feel, slower | Warm pads with colour tones, "Doo" grooves, hums; doo-wop triplets only where the band swings |
| Latin | Dembow / tresillo snare pattern | "Pa" stabs on the band's syncopation; chorus stabs on the dembow (the "e" of 1, "&" of 2…) |
| Country | Guitar on 2 and 4, bass on 1 and 3, plain major triads | **Boom-chick**: bass on 1 and 3 alternating root and fifth, chords on 2 and 4 |
| Electronic / EDM | Four-on-the-floor kick, dance tempo, sub-bass, off-beat bass | "Dt" plucks, build-ups that swell into the drop, four-on-the-floor bass; instrumental drops are sung by the group |

**Songs without drums** use a ballad plan if slow (pads, hums, the tune in the choir at the climax)
or an unplugged plan if moving. 3/4 songs get oom-pah-pah.

## The group is the band

- **Bass line:** where the recording has a rhythmic low end, the lowest voice follows the kick and
  bass. It sings "Bm" on downbeats, "Dm"/"Du" on beats and "Dn" plucks off the beat, alternating
  root and fifth, with walk-ups. In quiet sections it sustains.
- **Upper voices:**
  - pads ("Oo");
  - hums ("Mm");
  - the band's comping rhythm ("Dn", "Doo", "Dah", "Pa"), with accents on the off-beat punches;
  - side-chain swells;
  - snare stabs ("Ka");
  - boom-chick.
- **The tune:** without a soloist, it's in the top voice ("Loo" in sections where the others
  keep their texture).
- **Hooks:** if the band plays a hook where nobody sings (an intro, an EDM drop), the group sings it.
- **Voicing:**
  - at least a 5th between the bass and the voice above it;
  - wide open voicings in loud choruses;
  - inner voices under the soloist;
  - add9 / m7 colour kept in the middle voices, never a half step from the tune;
  - no parallel 5ths/8ves;
  - "inherent dynamics": loud sections sit higher in each range.

## Ear candy (each effect checks the music first and is listed in the summary)

| Effect | When it fires | Level |
|---|---|---|
| Pickup fill + crescendo | One device per chorus entrance: a vocal riser out of the first build (pop / rock / EDM), then **one** "spice" pickup (16ths in punchy genres, triplets only if the band swings), then eighth "Ba-da" pickups | medium+ |
| Vocal riser | Each voice slides 3–5 scale steps into the chorus, chosen so no two voices slide in parallel 5ths/8ves | medium+ |
| Stop-time | Once, at the end of a non-final chorus (pop, rock, EDM, hip-hop, Latin) | medium+ |
| Breakdown | Bass (+ snaps or hi-hats) alone for a bar before the final chorus, then everyone back in | medium+ |
| Body percussion | Snaps on 2 and 4 in later verses (no beatboxer), claps in the final chorus at advanced | medium+ |
| Echo of the solo | The soloist leaves a gap in a quiet section and the echo fits the chord | medium (1/section), advanced (2) |
| Bell-chord entrance, 4-3 suspension, add9 final chord, swells, moving inner voice, bass walk-ups | As in v6 | medium+ / advanced |

**Proof-reading:** a final pass scans every attack and repairs parallels, crossings and spacing.
It changes only inner notes, never the tune.
- If a held note only crosses while the tune dips, it is re-sung for just that moment.
- If nothing fits, the inner voice breathes for that moment instead.

## Tests

```bash
python tests/run_tests.py            # all 13 songs x 6 option sets
python tests/run_tests.py --quick    # SATB only
```

The test set is 13 songs with exact ground truth:
- **The original five:** pop with a real key change, a 12/8 ballad, upbeat minor, a waltz,
  acoustic.
- **One per genre:** hip-hop, rock, R&B (shuffle), Latin (dembow), country (boom-chick),
  EDM (build-ups, instrumental drops).
- **A rapped hip-hop song:** speech-like gliding syllables on a 16th-note flow, with a sung hook.
- **A Passionfruit-like track:**
  - a talking intro with no beat;
  - one maj7/m7 loop the whole song;
  - a quiet, low, reverb-soaked male voice with 16th-note flow;
  - a dancehall/tropical groove;
  - a fade-out.

| Song | Genre detected | Tempo | Chords | Melody found | Exact onsets | Triplets written / in the song |
|---|---|---|---|---|---|---|
| pop (key change) | pop | 100 ✓ | 98% | 86% | 96% | 2 / 2 |
| ballad 12/8 | pop (ballad) | 68 ✓ | 100% | 91% | 95% | 13 / 16 |
| upbeat minor | EDM | 124 ✓ | 100% | 87% | 95% | 0 / 0 |
| waltz | pop (waltz) | 84 ✓ | 99% | 100% | 100% | 0 / 0 |
| acoustic | country (unplugged) | 104 ✓ | 99% | 88% | 100% | 0 / 0 |
| hip-hop | hip-hop | 88 ✓ | 82% | 78% | 81% | 0 / 0 |
| rapped hip-hop | hip-hop | 92 ✓ | 95% | (rap: 160/180 as rhythm) | | |
| Passionfruit-like | hip-hop | 112 ✓ | 83% | 55% | 73% | 0 / 0 |
| rock | rock | 140 ✓ | 100% | 77% | 97% | 0 / 0 |
| R&B shuffle | R&B | 72 ✓ | 100% | 83% | 93% | 22 / 28 |
| Latin | Latin | 94 ✓ | 92% | 88% | 99% | 0 / 0 |
| country | country | 116 ✓ | 96% | 87% | 98% | 0 / 0 |
| EDM | EDM | 126 ✓ | 100% | 89% | 99% | 0 / 0 |

"Chords" counts the right root and major/minor on every beat (Am7 sung as Am counts).

**Sections:** all 13 songs come out with the right form and every boundary on the right bar,
EDM's two drops and the Passionfruit-like bridge included.

**Part-writing audit:** 104 of 104 scores (13 songs × 8 option sets, including with a beatboxer
and without a soloist) have no range, crossing, spacing or parallel-5th/8ve problems. v6.1, by
comparison, crashed on the country song and read rock and EDM at half speed.

## Known limits

- **Synthetic tests:** real recordings (reverb, backing vocals, autotune, ad-libs) will score
  lower, mostly on melody and section boundaries. Genre detection is a set of rules, not a
  trained model, so use `--genre` when it guesses wrong.
- **Loop-based songs** (one chord loop throughout) are still the hardest to divide into sections
  on real recordings, where verse and chorus can differ only in the vocal.
- **Lyrics recognition untested here:** speech recognition couldn't be run where this was built
  (the model downloads are blocked). The alignment is tested; the words themselves depend on the
  recognizer and on how clear the vocal is in the mix.
- **Rap rhythm without words** comes from the pitch tracker's note starts. That's approximate in
  a dense flow; with recognition installed it comes from the words.
- **Section boundaries:** some can still land 2 bars off in songs with a 2-bar intro or a 6-bar
  phrase (R&B, rock and country test songs).
