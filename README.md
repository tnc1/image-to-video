# image-to-video

Turns still photographs of property into short real-estate videos made for
social media, using Google's generative models for the footage and ffmpeg for
the editing.

The project has three command-line tools that build on each other:

| Tool | Input → output | Uses | Cost |
|---|---|---|---|
| `main.py` | one photo → one cinematic clip | Gemini Omni (`gemini-omni-1.2-flash`) | paid, per second of video |
| `social_cut.py` | a finished clip → a vertical 9:16 social edit | ffmpeg | free |
| `house_tour.py` | 5 room photos → one ~13 s vertical house tour | Nano Banana 2 + Gemini Omni + ffmpeg | paid (~$2 per tour) |

```
                photo ──► main.py ──► 16:9 clip ──► social_cut.py ──► 9:16 social cut

  house_tour.py:
   photos  (Nano Banana 2, or your real photos)   tours/<name>/photos/
      │
   clips   (Gemini Omni, one 3 s clip per room)   tours/<name>/clips/
      │
   assemble (ffmpeg: transitions, grade, text)    tours/<name>/tour.mp4
```

## Demo

[`tours/demo/tour.mp4`](tours/demo/tour.mp4): a 13.4 s vertical tour of a
generated house, made by `house_tour.py` from the five photos in
[`tours/demo/photos/`](tours/demo/photos/) (settings in
[`tour.json`](tours/demo/tour.json), costs in
[`tour_cost_breakdown.pdf`](tours/demo/tour_cost_breakdown.pdf)). The house is
AI-generated and does not exist.

## The core idea: generate the footage, edit with an editor

A video model is good at **physical motion inside a scene**: a camera gliding
through a room, curtains lifting, lights switching on. It is poor at
**precise editing**: it treats a request like "zoom punch at 0.3 s" or "teal
and orange grade" as a vague hint. So the work is split:

- **Generative models** (paid, slow, non-deterministic) create the footage
  and the "moments" that make a clip feel real.
- **ffmpeg** (free, fast, exact) applies everything a social editor would:
  vertical framing, hooks, speed ramps, transitions, colour, text.

Keeping them apart means an edit can be redone as often as you like without
paying for new footage.

## Project layout

```
main.py              photo → clip (Gemini Omni); camera moves and "scene life"
social_cut.py        clip → 9:16 social cut (ffmpeg filter graph)
house_tour.py        multi-room house tour: photos → clips → assembly
tests/               pytest suite (fake API clients; no key, no cost)
samples/             CC0 test photos (see "Sample images")
property.jpg         default sample photo
videos/              output of main.py and social_cut.py
tours/<name>/        output of house_tour.py (photos/, clips/, tour.mp4, tour.json)
bin/                 ffmpeg + ffprobe binaries (git-ignored, see Setup)
```

## Setup

### Python and API key

```bash
/usr/local/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # or requirements.txt for runtime only

cp .env.example .env                  # then put your key in .env
set -a; source .env; set +a           # export GEMINI_API_KEY into the shell
```

The only runtime dependency is `google-genai`. The `.env` file is git-ignored;
never commit it.

### ffmpeg (for `social_cut.py` and `house_tour.py assemble`)

On macOS 13 Homebrew has no prebuilt ffmpeg and compiling it from source
failed, so the project uses the static macOS build linked from ffmpeg.org
([evermeet.cx](https://evermeet.cx/ffmpeg/), v9.1, x86_64), stored in `bin/`.
Put it first on `PATH` in each new shell:

```bash
export PATH="$PWD/bin:$PATH"
```

On a machine where `brew install ffmpeg` works, that is fine too: the scripts
look for `ffmpeg`/`ffprobe` on `PATH`. The text overlays need ffmpeg with
freetype (`drawtext`) and use macOS's Arial Black font (override with
`--font`).

## 1. One photo → one clip: `main.py`

Each run picks, at random, one professional camera move (dolly push-in,
slider, crane rise, orbit, …) plus 1–2 kinds of natural "scene life"
(shifting sunlight, curtains in a breeze, drifting clouds, …) that only
animate what is already in the photo. Reproducible with `--seed`.

```bash
python main.py property.jpg                       # -> videos/property.mp4
python main.py room.png --seed 42                 # reproducible effect choice
python main.py house.jpg --scene exterior         # outdoor moves: drone rise, clouds…
python main.py property.jpg --aspect-ratio 9:16   # native vertical video
python main.py property.jpg --force               # overwrite existing output
python main.py property.jpg --duration 3 --resolution 360p   # cheap test (~$0.07)
```

- `--duration` 3–15 s (model default 10); `--resolution` 360p, 720p, 1080p or
  4k (default 720p); `--aspect-ratio` 16:9 (default) or 9:16.
- Output: `videos/<image name>.mp4` (or `-o`), plus `<name>.srt` naming the
  effects applied (VLC shows it automatically; QuickTime does not).
- The call blocks until the video is ready and is capped at 10 minutes
  (`REQUEST_TIMEOUT_S`). SDK retries are disabled, because each retry would be
  a new paid generation.
- Exit codes: `0` success, `1` bad input (missing/unsupported image, output
  exists), `2` API failure or no video returned (e.g. safety-filtered).

## 2. Clip → social cut: `social_cut.py`

Re-edits a finished clip into a 1080×1920 vertical video for Reels, TikTok or
Shorts. No API call, so it is free and takes seconds. Each run picks one
option per category, seeded and at random:

| Category | Options |
|---|---|
| Framing | 9:16 window panning left→right, right→left, or held centre |
| Hook (first ~0.5 s) | zoom punch-in, white flash, blur snapping into focus |
| Rhythm | speed ramp (fast → slow-mo → fast, same total length), zoom beats, slow push-in |
| Look | golden hour, teal and orange, bright and airy, vivid pop |
| Texture | film grain, soft glow, or clean; vignette 60% of the time |
| Text hook | e.g. "Would you live here?", boxed or outlined, top of frame |
| Ending | fade to black or flash out |

```bash
python social_cut.py videos/*.mp4                        # -> videos/<name>_social.mp4
python social_cut.py videos/kitchen.mp4 --seed 7 --force # re-roll one cut
python social_cut.py videos/exterior_house.mp4 --scene exterior --text "Dream\nhome"
python social_cut.py videos/bedroom.mp4 --no-text        # no text hook
```

Re-running on `videos/*.mp4` skips existing `*_social.mp4` files. The output
has no audio: speed ramps would distort it, and creators add trending
(licensed) audio inside the app when posting.

Cropping 16:9 to 9:16 keeps only 405 of 720 pixels across, so social cuts of
720p clips look soft. For sharp vertical video, generate with
`--aspect-ratio 9:16` (as `house_tour.py` does).

## 3. Photos → house tour: `house_tour.py`

Builds one vertical tour video, at most 15 s, of a single house: 5 rooms ×
3 s, joined by 0.4 s transitions = **13.4 s**.

| Room | Attention moment animated in the clip |
|---|---|
| Exterior at blue hour | the windows light up one by one |
| Living room | the TV switches on, the floor lamp glows |
| Kitchen | pendant lights flick on, steam rises from a coffee cup |
| Main bedroom | sheer curtains billow, morning sun sweeps in |
| Terrace | string lights switch on, the pool ripples |

The edit adds a white flash and a text hook at the start, a room label on each
shot, random transitions (circle reveal, slide, smooth wipe, radial, white
flash, blur), one colour grade, a vignette, and a "Book your viewing today"
end card before a fade to black.

It runs as three stages, each run separately:

```bash
python house_tour.py photos      # 5 consistent 9:16 photos       (~$0.51)
python house_tour.py clips       # 5 × 3 s clips, 1080p, parallel (~$1.50)
python house_tour.py assemble    # one edited video → tours/demo/tour.mp4 (free)
```

```bash
python house_tour.py photos --redo bedroom          # regenerate one photo
python house_tour.py clips --redo kitchen           # regenerate one clip
python house_tour.py assemble --seed 3191888104 --force   # re-edit, same choices
python house_tour.py assemble --force               # re-edit, new random choices
python house_tour.py photos --from-dir my_photos/   # use real photos instead
python house_tour.py photos --name villa            # separate tour in tours/villa/
```

How it keeps the result convincing:

- **One house, five rooms.** Every photo prompt contains the same "house
  bible" (materials, palette, window frames, lens), and each room is generated
  with the earlier photos attached as reference images.
- **Before → after.** A light can only switch on in the clip if it is off in
  the photo, so each photo prompt fixes the starting state (TV black, lamps
  off, curtains still) and the clip prompt describes the change.
- **Pay once.** Each stage saves its output under `tours/<name>/` and skips
  anything that already exists, so a failed or disliked room is redone with
  `--redo` without paying for the rest. One failed clip never loses the
  others.
- **Reproducible edits.** `tour.json` records the seed, look, transitions and
  hook used, so `assemble --seed <seed>` recreates the same edit.

For real listings use `--from-dir` with files named `exterior`, `living`,
`kitchen`, `bedroom`, `terrace` (`.jpg` or `.png`). Advertising rules require
a listing to show the real property; generated photos are for demos and
concepts only.

## Costs

Every Gemini call is billed to your API key; ffmpeg editing is free.

| Item | Approximate price |
|---|---|
| Gemini Omni video | $0.023/s at 360p, $0.07/s at 720p, $0.10/s at 1080p, $0.21/s at 4k |
| Nano Banana 2 image at 2K | ~$0.10 per image (~$0.05 via the Batch API) |
| One house tour (5 photos + 15 s of 1080p video) | ~$2.01 |
| Redo one tour clip / one photo | ~$0.30 / ~$0.10 |

The image price is from Google's
[Gemini API pricing page](https://ai.google.dev/gemini-api/docs/pricing); the
video rates are this project's working figures and were not confirmed against
an official per-second price. Check Google AI Studio billing for exact
amounts. A tour drops to ~$1.56 with 720p video and to ~$1.05 with 720p video
and real photos. The breakdown for the demo tour is in
`tours/demo/tour_cost_breakdown.pdf`.

## Tests

```bash
export PATH="$PWD/bin:$PATH"   # without it, the 2 real-render tests are skipped
pytest
```

Tests use fake API clients, so they never call Google, need no key and cost
nothing. They cover effect selection and seeding, prompt construction, the
ffmpeg filter graphs, the caching and `--redo` behaviour of each tour stage,
and the 15-second limit. Two integration tests render a synthetic clip with
the real ffmpeg and check the output is 1080×1920 with the same length.

## Sample images

`property.jpg` is [Living room (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Living_room_(Unsplash).jpg)
from Wikimedia Commons (CC0, public domain), downscaled to 1920×1281.

More test photos in `samples/`, all CC0 from Wikimedia Commons, downscaled to 1920 px wide:

| File | Source | Tests |
|---|---|---|
| `kitchen.jpg` | [Blue white kitchen interior (Unsplash)](https://commons.wikimedia.org/wiki/File:Blue_white_kitchen_interior_(Unsplash).jpg) | furniture/layout preservation |
| `bedroom.jpg` | [Hotel bedroom windows (Unsplash)](https://commons.wikimedia.org/wiki/File:Hotel_bedroom_windows_(Unsplash).jpg) | colour grading kept |
| `dining_city_view.jpg` | [Dining with a view (Unsplash)](https://commons.wikimedia.org/wiki/File:Dining_with_a_view_(Unsplash).jpg) | window parallax on zoom |
| `dining_country.jpg` | [Dining room at the inn Dans les bras de Morphée](https://commons.wikimedia.org/wiki/File:Dining_room_at_the_inn_Dans_les_bras_de_Morph%C3%A9e,_located_on_%C3%8Ele_d%27Orl%C3%A9ans.jpg) | fine detail / morphing |
| `exterior_house.jpg` | [Lonealy house (Unsplash)](https://commons.wikimedia.org/wiki/File:Lonealy_house_(Unsplash).jpg) | exterior, sky and grass motion |

```bash
python main.py samples/kitchen.jpg --seed 42                 # -> videos/kitchen.mp4
python main.py samples/exterior_house.jpg --scene exterior    # -> videos/exterior_house.mp4
```

## Limitations

- Video models can miss a scripted moment in a 3 s clip or subtly change a
  room (morphing). Check each clip and redo it with `--redo`.
- Some colour-grade and texture combinations in `social_cut.py` can look
  unnatural (e.g. a magenta sky); re-roll with a different `--seed`.
- Generated output carries Google's SynthID watermark.
- Images of recognisable people, or of minors in the EEA/CH/UK, are rejected
  by the video model.
- No audio is produced; add music in the posting app.
