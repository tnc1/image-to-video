"""Turn a property photograph into short cinematic footage with Gemini Omni."""

from __future__ import annotations

import argparse
import base64
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "gemini-omni-1.2-flash"

SCENES = ["interior", "exterior"]

# All generated videos are collected here unless -o says otherwise.
VIDEOS_DIR = Path("videos")

# The model's clip length when --duration is not given (used for subtitles).
DEFAULT_DURATION_S = 10

# Wall-clock budget for the whole generation call, in seconds. Without it, a
# connection the server drops mid-generation leaves the script hanging forever.
REQUEST_TIMEOUT_S = 600.0

# Output options documented for Gemini Omni. Lower values are cheaper:
# cost scales with seconds of video and with resolution.
RESOLUTIONS = ["360p", "720p", "1080p", "4k"]
ASPECT_RATIOS = ["16:9", "9:16"]
MIN_DURATION_S, MAX_DURATION_S = 3, 15

# What a real-estate videographer would shoot. Each clip gets ONE camera move,
# which spans the whole clip, plus 1-2 kinds of "scene life": natural motion
# of things already in the photo. Stylised edits (zoom, blur, ripple, grain)
# are deliberately not here: a video model treats them as vague hints, while
# an editor (e.g. ffmpeg, as a later step) applies them exactly.
#
# Wording is concrete and clearly visible on purpose; "subtle"/"gentle" camera
# moves produced motion too small to notice in short clips.
@dataclass(frozen=True)
class Effect:
    """A short label (shown in the video's subtitles) and the prompt text."""

    label: str
    prompt: str


CAMERA_MOVES: dict[str, list[Effect]] = {
    "interior": [
        Effect("Dolly push-in",
               "Dolly push-in: the camera physically moves forward into the room, so "
               "near objects grow faster than distant ones"),
        Effect("Slider move, left to right",
               "Lateral slider move from left to right, with foreground furniture "
               "passing in front of the background (visible parallax)"),
        Effect("Slider move, right to left",
               "Lateral slider move from right to left, with foreground furniture "
               "passing in front of the background (visible parallax)"),
        Effect("Crane rise",
               "Crane rise: the camera rises smoothly from table height to standing "
               "eye level, revealing more of the room"),
        Effect("Orbit around centrepiece",
               "Slow orbit: the camera arcs around the room's main centrepiece "
               "(e.g. sofa, table or island), keeping it centred"),
        Effect("Foreground reveal",
               "Foreground reveal: the camera starts close to the nearest object in "
               "the frame and glides past it to reveal the room"),
        Effect("Gimbal walk-through",
               "Gimbal walk-through: a steady forward walk into the room at walking "
               "pace, as in a property viewing"),
    ],
    "exterior": [
        Effect("Push toward the house",
               "Slow push toward the house: the camera glides forward, so the house "
               "grows in the frame"),
        Effect("Drone rise",
               "Drone rise: the camera ascends smoothly, revealing more of the "
               "surroundings around the house"),
        Effect("Tracking move, left to right",
               "Lateral tracking move from left to right along the front of the "
               "property, with foreground plants passing in front (visible parallax)"),
        Effect("Tracking move, right to left",
               "Lateral tracking move from right to left along the front of the "
               "property, with foreground plants passing in front (visible parallax)"),
        Effect("Orbit around the house",
               "Slow orbit: the camera arcs partway around the house, keeping it "
               "centred"),
    ],
}

# Each item only animates something that is already in the photo ("if
# present"), so the model is never invited to add objects.
SCENE_LIFE: dict[str, list[Effect]] = {
    "interior": [
        Effect("Shifting sunlight",
               "Sunlight shifts slowly across the floor and walls, as if the sun "
               "moved over a few minutes"),
        Effect("Curtains in a breeze",
               "If there are curtains or sheer drapes, they move gently as if in a "
               "light breeze"),
        Effect("Plants moving",
               "If there are plants, their leaves move very slightly"),
        Effect("Dust in a sunbeam",
               "If there is a sunbeam, fine dust drifts slowly through it"),
        Effect("Shifting reflections",
               "Reflections on glass, polished floors and screens shift naturally "
               "as the camera moves"),
        Effect("Lamps and candles lit",
               "If there are lamps or candles, they are lit and glow warmly"),
    ],
    "exterior": [
        Effect("Drifting clouds",
               "Clouds drift slowly across the sky, with their shadows passing over "
               "the scene"),
        Effect("Grass and trees in the wind",
               "Grass and trees sway naturally in the wind"),
        Effect("Rippling water",
               "If there is water, its surface ripples and reflects the sky"),
        Effect("Light turning golden",
               "Light changes gradually toward golden hour"),
        Effect("Window lights coming on",
               "If there are windows, warm interior lights come on one by one"),
    ],
}
MAX_SCENE_LIFE = 2


@dataclass(frozen=True)
class Shot:
    """What happens in one clip."""

    camera_move: Effect
    scene_life: list[Effect]

# Gemini Omni accepts JPEG and PNG image input. We detect the type from the
# file's leading "magic bytes" rather than trusting the file extension.
_MAGIC_BYTES = {
    b"\xff\xd8\xff": "image/jpeg",
    b"\x89PNG\r\n\x1a\n": "image/png",
}


class VideoGenerationError(RuntimeError):
    """The API answered, but did not return a usable video."""


def detect_mime_type(data: bytes) -> str:
    for signature, mime_type in _MAGIC_BYTES.items():
        if data.startswith(signature):
            return mime_type
    raise ValueError("Unsupported image format: only JPEG and PNG are accepted.")


def load_image(path: Path) -> tuple[str, str]:
    """Return (base64 data, mime type) for the image at ``path``."""
    data = path.read_bytes()  # raises FileNotFoundError if missing
    mime_type = detect_mime_type(data)
    return base64.b64encode(data).decode("ascii"), mime_type


def select_shot(rng: random.Random, scene: str) -> Shot:
    """Pick one camera move and 1-2 different kinds of scene life."""
    if scene not in SCENES:
        raise ValueError(f"scene must be one of {SCENES}")
    camera_move = rng.choice(CAMERA_MOVES[scene])
    life_count = rng.randint(1, MAX_SCENE_LIFE)
    return Shot(camera_move, rng.sample(SCENE_LIFE[scene], k=life_count))


def describe_shot(shot: Shot) -> str:
    """The full effect descriptions, as sent to the model."""
    life = "\n".join(f"- {item.prompt}" for item in shot.scene_life)
    return f"Camera move:\n- {shot.camera_move.prompt}\nScene life:\n{life}"


def shot_caption(shot: Shot) -> str:
    """Two short subtitle lines naming the effects applied in the clip."""
    life = ", ".join(item.label for item in shot.scene_life)
    return f"Camera: {shot.camera_move.label}\nScene: {life}"


def _srt_time(seconds: float) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(caption: str, duration_s: float) -> str:
    """A one-cue SubRip file that shows ``caption`` for the whole clip.

    The camera move and scene life run for the entire clip, so a single cue
    is accurate. Players such as VLC load ``<video>.srt`` automatically.
    """
    if duration_s <= 0:
        raise ValueError("duration must be positive")
    return f"1\n{_srt_time(0)} --> {_srt_time(duration_s)}\n{caption}\n"


def subtitles_path_for(video: Path) -> Path:
    return video.with_suffix(".srt")


def build_prompt(shot: Shot) -> str:
    return f"""
Turn this property photograph into realistic real-estate video footage, as if
shot by a professional videographer on location.

{describe_shot(shot)}

The camera move must be clearly visible and last the whole clip. The scene life
is natural background motion and runs throughout.

Requirements:
- Preserve the original architecture and room layout.
- Do not change furniture, windows, doors or proportions.
- Keep all wall art, pictures, text and screen contents exactly as in the photo.
- Only animate things that are already in the photograph; do not introduce
  new objects, people or animals.
- Use realistic lighting and natural shadows.
- Make camera movement smooth and physically plausible.
- Avoid flickering, morphing and artificial distortions.
""".strip()


def build_response_format(
    duration_s: int | None,
    resolution: str | None,
    aspect_ratio: str | None = None,
) -> dict[str, str] | None:
    """Only send the options the user set, so the model defaults apply otherwise."""
    if duration_s is None and resolution is None and aspect_ratio is None:
        return None
    fmt = {"type": "video"}
    if duration_s is not None:
        fmt["duration"] = f"{duration_s}s"
    if resolution is not None:
        fmt["resolution"] = resolution
    if aspect_ratio is not None:
        fmt["aspect_ratio"] = aspect_ratio
    return fmt


def _duration(value: str) -> int:
    seconds = int(value)
    if not MIN_DURATION_S <= seconds <= MAX_DURATION_S:
        raise argparse.ArgumentTypeError(
            f"must be between {MIN_DURATION_S} and {MAX_DURATION_S} seconds"
        )
    return seconds


def generate_video(
    client: Any,
    image_b64: str,
    mime_type: str,
    prompt: str,
    model: str,
    timeout_s: float = REQUEST_TIMEOUT_S,
    duration_s: int | None = None,
    resolution: str | None = None,
    aspect_ratio: str | None = None,
) -> bytes:
    """Call Gemini Omni and return the raw MP4 bytes.

    Inline delivery is synchronous: the call blocks until the video is ready.
    The per-call ``timeout`` bounds the whole call, including SDK retries and
    continuation hops (unlike ``http_options.timeout``, which is per request).
    """
    kwargs: dict[str, Any] = {}
    response_format = build_response_format(duration_s, resolution, aspect_ratio)
    if response_format:
        kwargs["response_format"] = response_format

    interaction = client.interactions.create(
        model=model,
        input=[
            {"type": "image", "data": image_b64, "mime_type": mime_type},
            {"type": "text", "text": prompt},
        ],
        timeout=timeout_s,
        **kwargs,
    )
    # A blocked (safety-filtered) or failed request can come back without a
    # video instead of raising, so check before decoding.
    video = getattr(interaction, "output_video", None)
    data = getattr(video, "data", None)
    if not data:
        status = getattr(interaction, "status", "unknown")
        raise VideoGenerationError(
            f"No video returned (interaction status: {status}). "
            "The prompt or image may have been blocked by safety filters."
        )
    return base64.b64decode(data)


def default_output_for(image: Path) -> Path:
    return VIDEOS_DIR / f"{image.stem}.mp4"


def save_video(video_bytes: bytes, output: Path) -> None:
    """Write atomically, so a crash never leaves a half-written MP4 behind."""
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    tmp.write_bytes(video_bytes)
    os.replace(tmp, output)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Property photo (JPEG or PNG)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help=f"Output MP4 path (default: {VIDEOS_DIR}/<image name>.mp4)",
    )
    parser.add_argument(
        "--seed", type=int, help="Seed for effect selection (for reproducible runs)"
    )
    parser.add_argument(
        "--scene",
        choices=SCENES,
        default="interior",
        help="Picks fitting camera moves and scene life (default: interior)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--duration",
        type=_duration,
        help=f"Video length in seconds ({MIN_DURATION_S}-{MAX_DURATION_S}; model default 10)",
    )
    parser.add_argument(
        "--resolution", choices=RESOLUTIONS, help="Output resolution (model default 720p)"
    )
    parser.add_argument(
        "--aspect-ratio",
        choices=ASPECT_RATIOS,
        help="Output aspect ratio, e.g. 9:16 for vertical (model default 16:9)",
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite the output file if it exists"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, client: Any = None) -> int:
    args = parse_args(argv)
    if args.output is None:
        args.output = default_output_for(args.image)

    if args.output.exists() and not args.force:
        print(f"Error: {args.output} already exists (use --force).", file=sys.stderr)
        return 1

    try:
        image_b64, mime_type = load_image(args.image)
    except FileNotFoundError:
        print(f"Error: image not found: {args.image}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    seed = args.seed if args.seed is not None else random.randrange(2**32)
    shot = select_shot(random.Random(seed), args.scene)
    print(f"Seed: {seed} (scene: {args.scene})")
    print(describe_shot(shot))

    if client is None:
        # Imported here so tests and --help don't need the SDK or an API key.
        from google import genai

        # Reads GEMINI_API_KEY from the environment. gemini-omni-1.x models are
        # only served on the v1beta API; the SDK's default version 404s on them.
        #
        # Retries are disabled (attempts=1). By default the SDK silently retries
        # 408/409/429/5XX and connection errors up to 5 times, each attempt
        # getting the full timeout, so a 10-minute timeout could become ~50
        # minutes of silence, and every retry is a new paid generation request.
        client = genai.Client(
            http_options={"api_version": "v1beta", "retry_options": {"attempts": 1}}
        )

    try:
        video_bytes = generate_video(
            client,
            image_b64,
            mime_type,
            build_prompt(shot),
            args.model,
            duration_s=args.duration,
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
        )
    except VideoGenerationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # SDK errors: auth, quota, timeout, network
        # The type name makes timeouts (e.g. ReadTimeout) obvious in the message.
        print(
            f"Error: video generation failed ({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )
        return 2

    save_video(video_bytes, args.output)
    duration_s = args.duration if args.duration is not None else DEFAULT_DURATION_S
    subtitles = subtitles_path_for(args.output)
    subtitles.write_text(build_srt(shot_caption(shot), duration_s), encoding="utf-8")
    print(f"Video saved as {args.output}")
    print(f"Effect labels saved as {subtitles} (shown automatically by VLC)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
