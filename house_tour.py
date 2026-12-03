"""Build a short vertical house-tour video: photos -> clips -> one edited tour.

Three stages, each run separately and each cached on disk, so a failed or
disliked step can be redone without paying for the others again:

  python house_tour.py photos     # Nano Banana: one photo per room, same house
  python house_tour.py clips      # Gemini Omni: one 3 s clip per photo
  python house_tour.py assemble   # ffmpeg: transitions, grade, text -> tour.mp4

Add --redo <room> to regenerate one room's photo or clip. For a real listing,
skip the photos stage with ``photos --from-dir <dir>`` (files named
<room>.jpg/.png): advertising rules require a listing to show the real
property, so generated photos are for demos and concepts only.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import main as gen
import social_cut as sc

IMAGE_MODEL = "gemini-3.1-flash-image"  # Nano Banana 2
VIDEO_MODEL = gen.DEFAULT_MODEL
ASPECT_RATIO = "9:16"
CLIP_S = 3  # Gemini Omni's minimum; social tours cut every 2-3 s
RESOLUTION = "1080p"
TRANSITION_S = 0.4
OUT_W, OUT_H, FPS = 1080, 1920, 30
TOURS_DIR = Path("tours")

# Written into every photo prompt so all rooms read as one house.
HOUSE_BIBLE = """\
A contemporary Mediterranean-style family house. Materials: warm white
lime-plaster walls, pale oak floors, natural travertine stone, black steel
window frames, linen and boucle fabrics, terracotta and olive-green accents.
Large floor-to-ceiling windows. Calm, upscale, lived-in but tidy.
Photographed by a professional real-estate photographer: vertical 9:16 frame,
wide-angle 16 mm lens at chest height, straight verticals, natural light,
true-to-life colours, sharp focus. No people, no animals, no text, no
watermarks."""


@dataclass(frozen=True)
class Shot:
    """One room of the tour.

    ``start_state`` is what the photo shows; ``moment`` is the change the clip
    animates. They must agree: a lamp can only switch on if it starts off.
    """

    key: str
    label: str  # on-screen room label ("" = none)
    photo: str  # what the photo shows, including its starting state
    camera: str
    moment: str
    refs: tuple[str, ...] = ()  # earlier shots used as style references


SHOTS: list[Shot] = [
    Shot(
        "exterior", "",
        "The front of the house at blue hour, just after sunset, seen from the "
        "front path. Deep blue sky. All windows are DARK: every interior light "
        "is off. Olive trees and lavender beside the path.",
        "Slow push toward the front door",
        "The interior lights switch on window by window, from left to right, "
        "starting at about 0.5 seconds, until every window glows warm amber",
    ),
    Shot(
        "living", "The living room",
        "The open-plan living room in soft daylight: a low linen sofa, a "
        "travertine coffee table, a large wall-mounted TV whose screen is OFF "
        "and black, and an arched floor lamp that is OFF.",
        "Lateral slider move from left to right with visible parallax",
        "At about 0.5 seconds the TV switches on, showing a calm ocean "
        "sunset, and the floor lamp clicks on with a warm glow",
        refs=("exterior",),
    ),
    Shot(
        "kitchen", "The kitchen",
        "The kitchen with an oak and travertine island, three glass pendant "
        "lights above it that are OFF, open shelves, and a ceramic coffee cup "
        "on the island.",
        "Slow dolly push-in toward the island",
        "At about 0.5 seconds the three pendant lights flick on one after "
        "another, and thin steam rises from the coffee cup",
        refs=("exterior", "living"),
    ),
    Shot(
        "bedroom", "The main bedroom",
        "The main bedroom in early morning: a linen-covered bed, oak "
        "nightstands, and floor-length sheer white curtains drawn across a "
        "large open window, hanging still.",
        "Slow orbit around the bed",
        "From the start, a breeze lifts the sheer curtains so they billow "
        "into the room, and golden morning sunlight sweeps across the bed",
        refs=("exterior", "living"),
    ),
    Shot(
        "terrace", "The terrace",
        "The back terrace at dusk: a rectangular pool with still water, "
        "outdoor lounge chairs, olive trees, and festoon string lights hung "
        "overhead that are OFF.",
        "Crane rise revealing the pool and the view",
        "At about 0.5 seconds the string lights switch on with a warm glow, "
        "and a gentle breeze ripples the pool so it sparkles",
        refs=("exterior", "living"),
    ),
]

# xfade transitions that suit a fast-paced tour (no slow or kitschy ones).
# Not "zoomin": it magnifies the outgoing frame until a few pixels fill the
# screen, giving a blocky blow-up and a flat single-colour frame.
TRANSITIONS = ["smoothleft", "smoothup", "slideup", "circleopen", "fadewhite",
               "radial", "hblur", "slideleft"]
HOOKS = ["Would you\nlive here?", "Wait till you see\nthe terrace",
         "Come tour this\nhome with me", "POV: you just\ngot the keys"]
TOUR_LOOKS = ["Golden hour", "Bright and airy", "Vivid pop"]
END_CARD = "Book your\nviewing today"
END_CARD_S = 2.0
FONT = sc.DEFAULT_FONT


# --- photos ----------------------------------------------------------------------

def photo_prompt(shot: Shot) -> str:
    refs = ""
    if shot.refs:
        refs = ("The attached images show other parts of THIS SAME house. Match "
                "their architecture, materials, colour palette, window frames "
                "and styling exactly.\n\n")
    return f"{refs}{HOUSE_BIBLE}\n\nThis photo: {shot.photo}"


def generate_photo(client: Any, prompt: str, refs: list[bytes],
                   model: str = IMAGE_MODEL) -> bytes:
    """Call the image model and return the image bytes (PNG or JPEG)."""
    from google.genai import types

    contents: list[Any] = [
        types.Part.from_bytes(data=r, mime_type=gen.detect_mime_type(r)) for r in refs
    ]
    contents.append(prompt)
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=ASPECT_RATIO, image_size="2K"),
        ),
    )
    for candidate in response.candidates or []:
        for part in (candidate.content.parts if candidate.content else None) or []:
            if part.inline_data and part.inline_data.data:
                return part.inline_data.data
    raise gen.VideoGenerationError(
        "No image returned (it may have been blocked by safety filters)."
    )


def photo_path(tour: Path, index: int, shot: Shot, data: bytes | None = None) -> Path:
    """Existing photo for the shot, or the path a new one should be saved at."""
    stem = f"{index + 1:02d}_{shot.key}"
    for existing in sorted((tour / "photos").glob(stem + ".*")):
        return existing
    ext = ".png" if data is None or gen.detect_mime_type(data) == "image/png" else ".jpg"
    return tour / "photos" / f"{stem}{ext}"


def stage_photos(tour: Path, client: Any, redo: set[str], from_dir: Path | None) -> int:
    (tour / "photos").mkdir(parents=True, exist_ok=True)
    made: dict[str, bytes] = {}
    for i, shot in enumerate(SHOTS):
        existing = photo_path(tour, i, shot)
        if shot.key in redo and existing.exists():
            existing.unlink()
        if existing.exists():
            print(f"  {shot.key}: kept {existing}")
            made[shot.key] = existing.read_bytes()
            continue
        if from_dir is not None:
            src = next((p for p in sorted(from_dir.glob(f"{shot.key}.*"))
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png")), None)
            if src is None:
                print(f"Error: no {shot.key}.jpg/.png in {from_dir}", file=sys.stderr)
                return 1
            data = src.read_bytes()
        else:
            print(f"  {shot.key}: generating photo...")
            try:
                data = generate_photo(client, photo_prompt(shot),
                                      [made[r] for r in shot.refs])
            except Exception as exc:
                print(f"Error: photo for {shot.key} failed "
                      f"({type(exc).__name__}): {exc}", file=sys.stderr)
                return 2
        out = photo_path(tour, i, shot, data)
        gen.save_video(data, out)  # same atomic write; works for any bytes
        made[shot.key] = data
        print(f"  {shot.key}: saved {out}")
    return 0


# --- clips -------------------------------------------------------------------------

def clip_prompt(shot: Shot) -> str:
    return f"""
Turn this photograph into a {CLIP_S}-second real-estate video clip, as if shot
on location by a professional videographer.

Camera move (smooth, clearly visible, lasting the whole clip):
- {shot.camera}

Key moment (must clearly happen inside the {CLIP_S} seconds):
- {shot.moment}

Requirements:
- Preserve the architecture, layout, furniture, materials and colours exactly.
- Change only what the key moment describes; do not add new objects, people
  or animals.
- Lights that switch on must cast realistic light and soft shadows.
- Smooth, physically plausible motion; no flicker, morphing or distortion.
""".strip()


def clip_path(tour: Path, index: int, shot: Shot) -> Path:
    return tour / "clips" / f"{index + 1:02d}_{shot.key}.mp4"


def _make_clip(client: Any, tour: Path, index: int, shot: Shot) -> str:
    photo = photo_path(tour, index, shot)
    image_b64, mime = gen.load_image(photo)
    video = gen.generate_video(
        client, image_b64, mime, clip_prompt(shot), VIDEO_MODEL,
        duration_s=CLIP_S, resolution=RESOLUTION, aspect_ratio=ASPECT_RATIO,
    )
    out = clip_path(tour, index, shot)
    gen.save_video(video, out)
    return str(out)


def stage_clips(tour: Path, client: Any, redo: set[str]) -> int:
    (tour / "clips").mkdir(parents=True, exist_ok=True)
    todo = []
    for i, shot in enumerate(SHOTS):
        if not photo_path(tour, i, shot).exists():
            print(f"Error: photo for {shot.key} missing: run the photos stage first.",
                  file=sys.stderr)
            return 1
        out = clip_path(tour, i, shot)
        if shot.key in redo:
            out.unlink(missing_ok=True)
        if out.exists():
            print(f"  {shot.key}: kept {out}")
        else:
            todo.append((i, shot))
    if not todo:
        return 0
    print(f"  generating {len(todo)} clip(s) in parallel "
          f"(~${0.10 * CLIP_S * len(todo):.2f} at {RESOLUTION})...")
    status = 0
    # Each call blocks for minutes on the network, so threads (not processes)
    # are the right tool: the GIL is released while waiting on I/O.
    with ThreadPoolExecutor(max_workers=len(todo)) as pool:
        futures = {pool.submit(_make_clip, client, tour, i, s): s for i, s in todo}
        for future, shot in futures.items():
            try:
                print(f"  {shot.key}: saved {future.result()}")
            except Exception as exc:  # one failed room must not lose the others
                print(f"Error: clip for {shot.key} failed "
                      f"({type(exc).__name__}): {exc}", file=sys.stderr)
                status = 2
    return status


# --- assembly ----------------------------------------------------------------------

@dataclass(frozen=True)
class Edit:
    look: str
    hook: str
    text_style: str
    transitions: list[str]


def select_edit(rng: random.Random, cuts: int) -> Edit:
    return Edit(
        look=rng.choice(TOUR_LOOKS),
        hook=rng.choice(HOOKS),
        text_style=rng.choice(sc.TEXT_STYLES),
        # No transition twice in a row, so each cut feels different.
        transitions=_no_repeats(rng, TRANSITIONS, cuts),
    )


def _no_repeats(rng: random.Random, options: list[str], n: int) -> list[str]:
    picked: list[str] = []
    for _ in range(n):
        picked.append(rng.choice([o for o in options if not picked or o != picked[-1]]))
    return picked


def tour_length(durations: list[float], transition_s: float = TRANSITION_S) -> float:
    """Each transition overlaps two clips, so it shortens the total."""
    return sum(durations) - transition_s * (len(durations) - 1)


def xfade_offsets(durations: list[float], transition_s: float = TRANSITION_S) -> list[float]:
    """Start time of each transition within the growing joined stream."""
    offsets, elapsed = [], 0.0
    for d in durations[:-1]:
        elapsed += d - transition_s
        offsets.append(elapsed)
    return offsets


def label_end(duration: float, clip_start: float, end_card_start: float) -> float:
    """When a room label disappears, in the clip's own time."""
    return min(duration - TRANSITION_S, end_card_start - clip_start)


def build_tour_graph(edit: Edit, durations: list[float], text_dir: Path,
                     font: Path = FONT) -> str:
    """One filter graph: per-clip prep, room labels, xfade chain, hook, end card."""
    graph = []
    starts = [0.0] + xfade_offsets(durations)
    total = tour_length(durations)
    end_start = total - END_CARD_S
    for i, (shot, d) in enumerate(zip(SHOTS, durations)):
        chain = [
            # Clips should already be 1080x1920; this guarantees it, because
            # xfade needs identical size, frame rate and pixel format.
            f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase",
            f"crop={OUT_W}:{OUT_H}", f"fps={FPS}", "setsar=1", "format=yuv420p",
            f"trim=duration={d:.3f}", "setpts=PTS-STARTPTS", "settb=AVTB",
        ]
        if shot.label:
            # Appears just after the transition into this room ends, and is
            # gone before the next transition or the end card (times here are
            # local to the clip, which starts at starts[i] in the tour).
            chain.append(sc.text_overlay(
                "Outlined", text_dir / f"label_{i}.txt", font,
                start=0.45 if i else 0.0,
                end=label_end(d, starts[i], end_start),
                y_frac=0.66, fontsize=60))
        graph.append(f"[{i}:v]" + ",".join(chain) + f"[c{i}]")

    prev = "[c0]"
    for i, (name, offset) in enumerate(zip(edit.transitions, starts[1:]), start=1):
        out = f"[x{i}]"
        graph.append(f"{prev}[c{i}]xfade=transition={name}:"
                     f"duration={TRANSITION_S}:offset={offset:.3f}{out}")
        prev = out

    graph.append(prev + ",".join([
        sc.LOOK_FILTERS[edit.look],
        "vignette=angle=PI/5",
        "fade=t=in:st=0:d=0.3:color=white",  # a flash on the very first frame
        sc.text_overlay(edit.text_style, text_dir / "hook.txt", font,
                        start=0.0, end=2.4),
        # Darken the last room so the end card reads clearly.
        f"drawbox=x=0:y=0:w=iw:h=ih:color=black@0.45:t=fill:"
        f"enable='gte(t,{end_start:.2f})'",
        sc.text_overlay("Boxed", text_dir / "end.txt", font,
                        start=end_start, end=total + 1, y_frac=0.42, fontsize=86),
        f"fade=t=out:st={total - 0.4:.2f}:d=0.4:color=black",
        "format=yuv420p",
    ]) + "[out]")
    return ";".join(graph)


def write_texts(edit: Edit, text_dir: Path) -> None:
    # Text goes through files so no escaping is needed (see social_cut).
    for i, shot in enumerate(SHOTS):
        if shot.label:
            (text_dir / f"label_{i}.txt").write_text(shot.label, encoding="utf-8")
    (text_dir / "hook.txt").write_text(edit.hook, encoding="utf-8")
    (text_dir / "end.txt").write_text(END_CARD, encoding="utf-8")


def stage_assemble(tour: Path, seed: int, force: bool) -> int:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"Error: {tool} not found (brew install ffmpeg).", file=sys.stderr)
            return 1
    clips = [clip_path(tour, i, s) for i, s in enumerate(SHOTS)]
    missing = [c for c in clips if not c.exists()]
    if missing:
        print(f"Error: missing clips {missing}: run the clips stage first.",
              file=sys.stderr)
        return 1
    out = tour / "tour.mp4"
    if out.exists() and not force:
        print(f"Error: {out} already exists (use --force).", file=sys.stderr)
        return 1

    durations = [min(sc.probe_duration(c), CLIP_S) for c in clips]
    edit = select_edit(random.Random(seed), len(clips) - 1)
    total = tour_length(durations)
    print(f"  seed {seed}: look {edit.look}, transitions {edit.transitions}, "
          f"hook {edit.hook!r}, {total:.1f} s")

    tmp = tour / "tour.tmp.mp4"
    with tempfile.TemporaryDirectory() as tmpdir:
        text_dir = Path(tmpdir)
        write_texts(edit, text_dir)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        for c in clips:
            cmd += ["-i", str(c)]
        cmd += ["-filter_complex", build_tour_graph(edit, durations, text_dir),
                "-map", "[out]", "-t", f"{total:.3f}", "-an",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                "-movflags", "+faststart", str(tmp)]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            tmp.unlink(missing_ok=True)
            print(f"Error: ffmpeg failed (exit {exc.returncode}).", file=sys.stderr)
            return 2
    tmp.replace(out)

    plan = {
        "seed": seed, "look": edit.look, "hook": edit.hook,
        "transitions": edit.transitions, "length_s": round(total, 2),
        "shots": [{"key": s.key, "label": s.label, "moment": s.moment,
                   "photo": str(photo_path(tour, i, s).relative_to(tour)),
                   "clip": str(clip_path(tour, i, s).relative_to(tour))}
                  for i, s in enumerate(SHOTS)],
    }
    (tour / "tour.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"  -> {out} ({total:.1f} s)")
    return 0


# --- CLI ------------------------------------------------------------------------------

def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["photos", "clips", "assemble"])
    parser.add_argument("--name", default="demo", help="Tour folder under tours/")
    parser.add_argument("--redo", action="append", default=[],
                        choices=[s.key for s in SHOTS],
                        help="Regenerate this room's photo or clip (repeatable)")
    parser.add_argument("--from-dir", type=Path,
                        help="photos stage: use real photos named <room>.jpg/.png")
    parser.add_argument("--seed", type=int, help="assemble: seed for the edit")
    parser.add_argument("--force", action="store_true",
                        help="assemble: overwrite tour.mp4")
    return parser.parse_args(argv)


def _client() -> Any:
    from google import genai

    # Same settings as main.py: v1beta for Omni, and no silent paid retries.
    return genai.Client(
        http_options={"api_version": "v1beta", "retry_options": {"attempts": 1}}
    )


def main(argv: list[str] | None = None, client: Any = None) -> int:
    args = parse_args(argv)
    tour = TOURS_DIR / args.name
    redo = set(args.redo)
    if args.stage == "photos":
        if client is None and args.from_dir is None:
            client = _client()
        return stage_photos(tour, client, redo, args.from_dir)
    if args.stage == "clips":
        return stage_clips(tour, client or _client(), redo)
    seed = args.seed if args.seed is not None else random.randrange(2**32)
    return stage_assemble(tour, seed, args.force)


if __name__ == "__main__":
    sys.exit(main())

