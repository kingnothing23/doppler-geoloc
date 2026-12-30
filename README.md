# doppler-geoloc

Find **where** a recording was made, when the time is known, from the Doppler
curves of aircraft heard in the background, matched against historical ADS-B
trajectories.

*En bref (FR) : outil qui retrouve le lieu d'un enregistrement (heure connue)
à partir de l'effet Doppler des avions entendus en fond, comparé aux
trajectoires ADS-B. Inspiré de la vidéo de colsto « I discovered a sound that
leaks your exact location ».*

Inspired by colsto's video *"I discovered a sound that leaks your exact
location"*. This is an independent re-implementation with a different search
method (an ADS-B-guided matched filter), a built-in confidence verdict, and an
honest evaluation, including where it fails.

## Status in one table

| Test | Result |
|---|---|
| **AeroSonicDB** (Adelaide, 3 microphones at published positions, protocol frozen before reading the truth) | 3 of 3 confident answers correct: **113, 177 and 345 m** from the published point, which is itself a road near the microphone. 2 more sessions with a single usable aircraft were close (108 and 248 m) but correctly returned "no reliable answer". |
| Shifted-clock controls (37 searches that are wrong by construction) | 0 false "located" |
| Aberdeen airport livestream (30 min, helicopters + ATR) | located, 4 independent aircraft; agrees within ~80 m with the older line-detection pipeline. Ground truth not established. |
| Six other airport livestream extracts, Heathrow 12 h | no reliable answer (jets only, wind, single aircraft) |

Caveats:
- The AeroSonicDB clips are cut around audible aircraft near an approach path, which is easier than a continuous video.
- The confidence safeguards in `doppler_geo/confidence.py` were partly added after a false positive on Heathrow. They have not yet been tested on fresh data.

What it needs: a known recording time (to about a minute), a search area of a
few km, at least ~10 minutes of continuous audio, and aircraft with clear
tones (**propeller aircraft and helicopters**). Jets alone give mostly
broadband noise and almost never locate.

## Setup

```
pip install -r requirements.txt          # plus ffmpeg on PATH
python -m doppler_geo.aircraft_db --download   # aircraft type table (tar1090-db), ~2 MB
python tests/test_pipeline.py --quick    # stage-1 unit tests
python tests/mf_synth.py 2.0             # matched-filter simulation (~1 min)
```

ADS-B data comes from the OpenSky Network historical database (Trino). You
need your own approved OpenSky account; see "Data and licences" below.

## Quick start: matched filter (recommended)

```
python fetch_adsb.py --user YOUR_OPENSKY_USER --start 2026-05-27T08:00Z --end 2026-05-27T09:00Z \
    --center LAT LON --radius-km 30 --out adsb/area.csv.gz

python mf_locate.py recording.mp4 --adsb adsb/area.csv.gz --clip-start-utc 2026-05-27T08:10:00Z \
    --center LAT LON --radius-km 5 --grid-m 250 --dt-window 60 --dt-step 3 \
    --ground-m 60 --geoid-m 47 --temp 15 --fs 8000 --fmax 3500 --null-shift --out results/x
```

The last line of the output is the verdict: `LOCATED`, or
`NO RELIABLE ANSWER (reason)`. `results/x/result.json` holds the position,
the clock offset, the per-aircraft evidence and the verdict.

Inputs:
- one file;
- several consecutive files of one recording (`mf_locate.py part1.flac part2.flac ...`);
- separate clips from one fixed microphone (`--clips clips.csv --session NAME`).

`--null-shift` without values skips the optional control runs (the verdict
does not need them). Give values, e.g. `--null-shift -300 450`, to also run
searches with a deliberately wrong clock.

## How the matched filter works (`doppler_geo/matched.py`)

There is no line detection. For every candidate receiver position and clock
offset, the Doppler curve of every ADS-B pass is predicted from the real 3D
trajectory, with the sound travel time solved by iteration. The spectrogram
energy is then summed along that curve:

- Log-frequency spectrogram (1 s window, 0.5 s step). A rest frequency f0 is
  just a vertical shift there, so all f0 are tested at once.
- Per pass, two controls:
  - frequency contrast: the curve minus the same curve ±8 % in frequency;
  - shape: the curve minus the same curve played backwards in time, so that a
    stationary tone (hum, idling engine) cancels.
- Frames are weighted by r_min/r, which centres each pass on its closest approach.
- Passes are weighted by engine class, from the ICAO type: propeller aircraft,
  turboprops and helicopters 1, jets 0.3.
- Optional silence constraint (`--silence-km`): a propeller aircraft or
  helicopter predicted to pass close by must be heard.
- ADS-B positions are timed by OpenSky's `lastposupdate`.
- Numba kernel. Aircraft flying circuits are split into separate passes.

### Confidence verdict (`doppler_geo/confidence.py`)

"Located" only if all four hold:
1. at least **2 independent aircraft** each point, on their own evidence, to within 1 km
   of the answer. Different aircraft types sharing the same tone (±2 %, or a
   ×1.5, ×2 or ×3 multiple) count once: that is a hum in the recording;
2. removing any single aircraft moves the answer by less than 1 km;
3. the clock offset found is not at the edge of the searched window;
4. at least one witness is a propeller aircraft or a helicopter with clear evidence.

`tools/reassess.py` recomputes the verdict of a finished run without a new search.

## Older pipeline: detect lines, then match (`scan.py` + `locate.py`)

```
python scan.py recording.mp4 --temp 15 --out results
python locate.py --events results/recording_scan/events.json --adsb adsb/area.csv.gz \
    --clip-start-utc 2026-05-27T08:10:00Z --dt-window 60 --center LAT LON --radius-km 5 \
    --ground-m 60 --geoid-m 47 --out results/locate
```

Stage 1 (`scan.py`) finds and fits each flyover on its own: speed, closest
distance, rest frequency. It labels each event *reliable*, *usable* or
*rejected*. Stage 2 (`locate.py`) searches a ground grid for the spot whose
ADS-B traffic explains those events.

This pipeline is still useful for measuring individual flyovers. It is weaker
for locating: noise events that pass as "usable" pollute the search, and it
has no confidence verdict.

## Stage 1 in detail (`scan.py`)

1. **Audio** (`audio.py`): ffmpeg decodes any video to mono, with no filtering.
2. **Spectrogram** (`spectro.py`): a Hann STFT in three dB views:
   - *white*: the slow per-frequency background is removed (block medians over
     2 min, so a long hum disappears but a passing tone doesn't).
   - *line*: white minus a local median across ±8 Hz. Broadband bursts (speech,
     wind, a door) cancel out; narrow aircraft tones survive.
   - Defaults for faint jets: 2 s window, 0.5 s hop, and power averaged over 4 s
     before taking dB. This roughly doubles detectability for slow sweeps.
3. **Detection** (`detect.py`):
   1. Peaks: per frame, only the strongest peak within ±4 Hz above 3σ.
   2. Linking: tracks follow a predicted slope and tolerate dropouts of up to 4 s.
   3. Merging: broken pieces of the same line are joined.
   4. Filtering: long, well-filled tracks whose frequency goes down are kept.
   5. Grouping: harmonics are grouped when their frequency ratio stays constant
      (Doppler scales every line of one aircraft by the same factor). The
      strongest event then absorbs any other track its curve explains, and
      nearby events are merged when one joint fit explains them better.
   6. Second pass: each candidate is re-measured on a sharper spectrogram
      (1 s window), searching only a narrow band around the first fit. This
      recovers the fast middle of the sweep, which the averaged spectrogram
      smears. An off-source control stops it from confirming its own guess:
      the same search runs on parallel bands ±8 % away, and a harmonic is kept
      only if its detection rate is at least 2.5× theirs (and at least 35 %).
4. **Physics** (`physics.py`): the exact model for a straight, constant-speed
   pass. The emission time is solved in closed form, so the sound travel time is
   exact: `f(tr) = f0·c / (c + v_r(te))`.
5. **Fitting** (`fit.py`): a joint robust least-squares fit across harmonics.
   Speed, CPA distance and CPA time are shared; each line gets its own rest
   frequency. Multiple starting values are used for the distance.
6. **Quality checks**: an event is marked unreliable when:
   - a parameter is stuck at a fit limit;
   - the uncertainties are too large;
   - the curve doesn't follow the track;
   - there is no down-sweep;
   - CPA falls outside the tracked span;
   - the track doesn't reach ±1.2·d/v either side of CPA. A short fragment of a
     sweep can be fitted confidently but wrongly, because speed and distance
     trade off against each other;
   - the steep part around CPA isn't observed, or too few frames are detected
     before, around or after CPA. This catches two unrelated steady tones
     joined across a gap;
   - the sweep is faster than the analysis window can resolve.

   Each event is also labelled **aircraft-like** (≥ 25 m/s and ≥ 100 m) or
   **ground-like**. Passing cars and scooters produce real Doppler curves, but
   they can't match ADS-B. Only reliable aircraft-like events go into the
   time offsets.

Validation on synthetic data (`tests/`):

- **Two jets at 5.5 km and 2.5 km, heard 920 s apart:** recovered to within 1 %
  in speed and 2 % in distance, with the offset to within 0.1 s.
- **Same jets 6 dB fainter:** still recovered.
- **10 dB fainter:** the fits are flagged unreliable rather than reported as
  wrong.
- **An aircraft-free recording:** no reliable events.

Real recordings tested so far:

- **Gatwick planespotting live stream, 27 May 2026, 4 h 48:** run with
  `--close --fmax 3000 --start-clock 05:46`. 39 candidates; 1 reliable
  aircraft-like event, at 10:06:05: 58.5 ± 1.5 m/s, CPA at 167 ± 15 m,
  rest tone 120.3 Hz. On the video it's an Aurigny ATR 72 passing overhead, and
  6-blade propellers at 1200 rpm give 120 Hz. Passes of jets taking off or
  rolling on the runway were rejected (they accelerate). Most passes were
  missed: broadband jet noise, commentary on top, and very close geometry with
  ground-reflection fringes.

- **myNoise "Forest Dusk", 2 h:** no candidates.
- **Kyoto ambience, 1 h 49 min:** 36 candidates, none passing. Before the
  steady-tone and off-source checks, several were false positives.

Real recordings will be harder still: wind, turning aircraft, ground
reflections.

## Other tools

- `overview.py clip.mp4 [--view line|white|raw] [--win 2 --smooth 4]`:
  spectrogram images for looking by eye. The line view cancels speech and wind
  and keeps narrow tones.
- `analyze.py clip.mp4 --t0 .. --t1 .. --band FMIN FMAX`: manual fit of one
  flyover you picked yourself.
- `make_test_clip.py --scenario close-prop|faint-jets [--level 0.5]`:
  synthetic recordings with known truth. `faint-jets` is a 20-minute ambient clip
  with two distant jets heard 920 s apart, plus speech, birds and wind.

- `eval_flights.py`: clock calibration from a list of identified flights
  (video time + flight number) and ADS-B.
- `audio_quality.py`: rough wind, speech and clipping indicators.
- `aerosonicdb/`: scripts used for the AeroSonicDB ground-truth test (the dataset itself is not included).

## Data and licences

- **Code:** MIT (see `LICENSE`).
- **ADS-B:** OpenSky Network historical data, accessed with your own account. It
  is for non-commercial research under OpenSky's terms; follow their
  efficient-use rules (`fetch_adsb.py` does: hourly partitions, sequential
  queries). No ADS-B data is redistributed here.
- **Aircraft types:** built locally from tar1090-db (wiedehopf / Mictronics), not
  redistributed here.
- **AeroSonicDB YPAD-0523:** CC BY-NC 4.0, downloaded separately from Zenodo
  (record 8371595). Not redistributed here.
- `testdata/`: synthetic clips generated with `make_test_clip.py`.

## Use responsibly

This technique can reveal where a recording was made. Use it on your own
recordings, on public places, for verification work, or to measure how much a
clip leaks before publishing it. Do not use it to locate private individuals
without their consent.
