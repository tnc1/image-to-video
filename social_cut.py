"""Re-edit a generated clip into a vertical (9:16) social-media cut with ffmpeg.

The video model produces calm, cinematic 16:9 footage. Feeds reward the
opposite: vertical framing, motion in the first second, rhythm and bold
colour. Those edits are exact, deterministic operations, so an editor
(ffmpeg) applies them here instead of asking the model for them.

Each run picks, at random but reproducibly (--seed), one option from each
effect category, builds a single ffmpeg filter graph, and renders
``<name>_social.mp4``. This step is free and fast, so a clip can be re-cut
many times without paying for a new generation.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from main import build_srt

OUT_W, OUT_H = 1080, 1920  # 9:16, the size Reels/TikTok/Shorts expect
FPS = 30
# zoompan rounds its crop window to whole pixels, which makes slow zooms
# wobble. Zooming on a 2x larger frame halves that rounding error.
SUPERSAMPLE = 2
# Arial Black ships with macOS; any bold TTF works (see --font).
DEFAULT_FONT = Path("/System/Library/Fonts/Supplemental/Arial Black.ttf")
HOOK_SHOW_S = 2.6  # how long the text hook stays on screen

SCENES = ["interior", "exterior"]

# --- effect library ----------------------------------------------------------
# Each category is a list of labels; build_filtergraph() turns a label into
# ffmpeg filters. Keeping the menu as plain data makes selection testable
# without ffmpeg.

PANS = ["Pan left to right", "Pan right to left", "Centre hold"]
HOOKS = ["Zoom punch-in", "White flash", "Blur snap to focus"]
RHYTHMS = ["Speed ramp", "Zoom beats", "Slow push-in"]
LOOKS = ["Golden hour", "Teal and orange", "Bright and airy", "Vivid pop"]
TEXTURES = ["Film grain", "Soft glow", "Clean"]
FINISHES = ["Fade to black", "Flash out"]
TEXT_STYLES = ["Boxed", "Outlined"]

HOOK_TEXTS: dict[str, list[str]] = {
    "interior": [
        "Wait for it...",
        "POV: you just\ngot the keys",
        "Would you\nlive here?",
        "Rate this room\n1 to 10",
        "This one hits\ndifferent",
        "Tell me this isn't\nyour dream room",
    ],
    "exterior": [
        "Imagine coming\nhome to this",
        "Dream home\nalert",
        "Would you\nlive here?",
        "POV: this is\nyour driveway",
        "Rate this house\n1 to 10",
    ],
}


@dataclass(frozen=True)
class Cut:
    """Every effect chosen for one social cut."""

    pan: str
    hook: str
    rhythm: str
    look: str
    vignette: bool
    texture: str
    finish: str
    text: str | None
    text_style: str

    def labels(self) -> list[str]:
        parts = [self.pan, self.hook, self.rhythm, self.look]
        if self.vignette:
            parts.append("Vignette")
        if self.texture != "Clean":
            parts.append(self.texture)
        parts.append(self.finish)
        return parts


def select_cut(
    rng: random.Random, scene: str, text: str | None = None, with_text: bool = True
) -> Cut:
    """Pick one option per category. ``text`` overrides the random hook text."""
    if scene not in SCENES:
        raise ValueError(f"scene must be one of {SCENES}")
    # Draw every value in a fixed order so a seed always gives the same
    # effects, whether or not the caller overrides the text.
    pan = rng.choice(PANS)
    hook = rng.choice(HOOKS)
    rhythm = rng.choice(RHYTHMS)
    look = rng.choice(LOOKS)
    vignette = rng.random() < 0.6
    texture = rng.choice(TEXTURES)
    finish = rng.choice(FINISHES)
    random_text = rng.choice(HOOK_TEXTS[scene])
    text_style = rng.choice(TEXT_STYLES)
    if not with_text:
        chosen_text = None
    else:
        chosen_text = text if text is not None else random_text
    return Cut(pan, hook, rhythm, look, vignette, texture, finish, chosen_text, text_style)


# --- filter graph ------------------------------------------------------------

# (start fraction, end fraction, PTS multiplier). A PTS multiplier of 0.5
# plays twice as fast. Output lengths 0.4*0.5 + 0.3*2 + 0.3/1.5 = 0.2 + 0.6
# + 0.2 = 1.0, so the ramp keeps the clip's total length.
SPEED_RAMP = [(0.0, 0.4, 0.5), (0.4, 0.7, 2.0), (0.7, 1.0, 1 / 1.5)]


def _speed_ramp(duration: float) -> str:
    """Fast -> slow-mo -> fast, as filter-graph text ending in [ramped]."""
    n = len(SPEED_RAMP)
    parts = ["[0:v]split=%d%s" % (n, "".join(f"[s{i}]" for i in range(n)))]
    for i, (start, end, factor) in enumerate(SPEED_RAMP):
        parts.append(
            f"[s{i}]trim=start={start * duration:.3f}:end={end * duration:.3f},"
            f"setpts={factor:.4f}*(PTS-STARTPTS)[r{i}]"
        )
    parts.append("".join(f"[r{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[ramped]")
    return ";".join(parts)


def _zoom_expr(cut: Cut, duration: float) -> str:
    """zoompan zoom factor over input time ``it`` (1 = no zoom)."""
    terms = ["1"]
    if cut.hook == "Zoom punch-in":
        # Starts 35% zoomed in and eases out over the first 0.6 s.
        terms.append("0.35*pow(max(0,1-it/0.6),2)")
    if cut.rhythm == "Zoom beats":
        # Short Gaussian "pulses" at one and two thirds of the clip.
        for t in (duration / 3, 2 * duration / 3):
            terms.append(f"0.12*exp(-pow((it-{t:.2f})/0.12,2))")
    if cut.rhythm == "Slow push-in":
        terms.append(f"0.10*it/{duration:.2f}")
    return "+".join(terms)


def _crop_x(cut: Cut, duration: float) -> str:
    travel = {
        "Pan left to right": f"t/{duration:.2f}",
        "Pan right to left": f"1-t/{duration:.2f}",
        "Centre hold": "0.5",
    }[cut.pan]
    return f"(iw-ow)*({travel})"


LOOK_FILTERS = {
    "Golden hour": "colorbalance=rm=0.06:bm=-0.06:rh=0.08:bh=-0.08,"
                   "eq=saturation=1.15:contrast=1.05",
    "Teal and orange": "colorbalance=rs=-0.08:bs=0.10:rh=0.10:bh=-0.10,"
                       "eq=saturation=1.2:contrast=1.08",
    "Bright and airy": "eq=brightness=0.04:contrast=0.95:saturation=1.05,"
                       "curves=preset=lighter",
    "Vivid pop": "eq=contrast=1.12:saturation=1.35,unsharp=5:5:0.6",
}


def text_overlay(
    style: str,
    text_file: Path,
    font: Path,
    start: float = 0.0,
    end: float = HOOK_SHOW_S,
    y_frac: float = 0.17,
    fontsize: int = 80,
) -> str:
    """A drawtext filter showing ``text_file`` from ``start`` to ``end`` seconds.

    Fades in over 0.2 s, holds, fades out over 0.3 s, and slides up 40 px as
    it appears. Single quotes protect the commas inside expressions from the
    filter-graph parser.
    """
    alpha = (f"'if(lt(t,{start + 0.2:.2f}),(t-{start:.2f})/0.2,"
             f"if(lt(t,{end - 0.3:.2f}),1,max(0,({end:.2f}-t)/0.3)))'")
    y = f"'h*{y_frac}+40*max(0,1-(t-{start:.2f})/0.25)'"
    if style == "Boxed":
        look = f"fontcolor=black:box=1:boxcolor=white@0.92:boxborderw={fontsize // 3}"
    else:
        look = "fontcolor=white:borderw=7:bordercolor=black:shadowx=4:shadowy=4"
    return (
        f"drawtext=fontfile='{font}':textfile='{text_file}':fontsize={fontsize}:"
        f"text_align=center:line_spacing={fontsize // 6}:{look}:"
        f"x=(w-text_w)/2:y={y}:alpha={alpha}:"
        f"enable='between(t,{start:.2f},{end:.2f})'"
    )


def _text_filter(cut: Cut, text_file: Path, font: Path) -> str:
    # Top of frame, below the platforms' status/UI area (~14% of height).
    return text_overlay(cut.text_style, text_file, font)


def build_filtergraph(
    cut: Cut, duration: float, text_file: Path | None, font: Path = DEFAULT_FONT
) -> str:
    """The whole edit as one ffmpeg -filter_complex graph ending in [out]."""
    graph = []
    if cut.rhythm == "Speed ramp":
        graph.append(_speed_ramp(duration))
        src = "[ramped]"
    else:
        src = "[0:v]"

    # Geometry and colour: everything before an optional glow.
    base = [
        f"fps={FPS}",
        # Full-height 9:16 window, panned across the wide frame over time.
        f"crop=w=ih*9/16:h=ih:x='{_crop_x(cut, duration)}':y=0",
        f"scale={OUT_W * SUPERSAMPLE}:{OUT_H * SUPERSAMPLE}:flags=lanczos",
        f"zoompan=z='{_zoom_expr(cut, duration)}':d=1:"
        f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={OUT_W}x{OUT_H}:fps={FPS}",
        LOOK_FILTERS[cut.look],
    ]
    finish = []
    if cut.vignette:
        finish.append("vignette=angle=PI/5")
    if cut.texture == "Film grain":
        finish.append("noise=alls=7:allf=t")
    if cut.hook == "White flash":
        finish.append("fade=t=in:st=0:d=0.35:color=white")
    elif cut.hook == "Blur snap to focus":
        # Three blur steps approximate a rack focus snapping in.
        finish += [
            "gblur=sigma=28:enable='lt(t,0.15)'",
            "gblur=sigma=12:enable='between(t,0.15,0.3)'",
            "gblur=sigma=4:enable='between(t,0.3,0.45)'",
        ]
    if text_file is not None:
        finish.append(_text_filter(cut, text_file, font))
    fade_color = "black" if cut.finish == "Fade to black" else "white"
    finish.append(f"fade=t=out:st={duration - 0.4:.2f}:d=0.4:color={fade_color}")
    finish.append("format=yuv420p")

    if cut.texture == "Soft glow":
        # Blend a blurred copy over the image in "screen" mode: a soft bloom.
        graph.append(src + ",".join(base) + ",split[base][g]")
        graph.append("[g]gblur=sigma=18[blur]")
        graph.append("[base][blur]blend=all_mode=screen:all_opacity=0.25,"
                     + ",".join(finish) + "[out]")
    else:
        graph.append(src + ",".join(base + finish) + "[out]")
    return ";".join(graph)


# --- running ffmpeg ------------------------------------------------------------

def probe_duration(video: Path) -> float:
    """Clip length in seconds, read with ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def ffmpeg_command(src: Path, dst: Path, graph: str, duration: float) -> list[str]:
    # An argument list, never a shell string: file names cannot inject commands.
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-filter_complex", graph, "-map", "[out]",
        "-t", f"{duration:.3f}",
        # No audio: speed ramps would distort it, and creators add trending
        # (licensed) audio inside the app when posting.
        "-an",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-movflags", "+faststart",  # playable before fully downloaded
        str(dst),
    ]


def default_output_for(video: Path) -> Path:
    return video.with_name(f"{video.stem}_social.mp4")


def cut_caption(cut: Cut) -> str:
    labels = cut.labels()
    return ", ".join(labels[:3]) + "\n" + ", ".join(labels[3:])


def render(src: Path, dst: Path, cut: Cut, font: Path) -> None:
    duration = probe_duration(src)
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    with tempfile.TemporaryDirectory() as tmpdir:
        text_file = None
        if cut.text is not None:
            # drawtext reads the text from a file, so quotes, colons and
            # newlines in the hook need no filter-graph escaping.
            text_file = Path(tmpdir) / "hook.txt"
            text_file.write_text(cut.text, encoding="utf-8")
        graph = build_filtergraph(cut, duration, text_file, font)
        try:
            subprocess.run(ffmpeg_command(src, tmp, graph, duration), check=True)
        except subprocess.CalledProcessError:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(dst)  # atomic: never leaves a half-written video behind
    dst.with_suffix(".srt").write_text(build_srt(cut_caption(cut), duration),
                                       encoding="utf-8")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", type=Path, nargs="+", help="Generated MP4 clip(s)")
    parser.add_argument("-o", "--output", type=Path,
                        help="Output path (single input only; default <name>_social.mp4)")
    parser.add_argument("--seed", type=int, help="Seed for effect selection")
    parser.add_argument("--scene", choices=SCENES, default="interior",
                        help="Picks fitting hook texts (default: interior)")
    parser.add_argument("--text", help="Custom hook text (use \\n for a line break)")
    parser.add_argument("--no-text", action="store_true", help="No text hook")
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT)
    parser.add_argument("--force", action="store_true", help="Overwrite outputs")
    args = parser.parse_args(argv)
    if args.output and len(args.videos) > 1:
        parser.error("-o/--output works with a single input video only")
    if args.text is not None:
        args.text = args.text.replace("\\n", "\n")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"Error: {tool} not found (brew install ffmpeg).", file=sys.stderr)
            return 1
    if not args.no_text and not args.font.is_file():
        print(f"Error: font not found: {args.font}", file=sys.stderr)
        return 1

    status = 0
    for src in args.videos:
        if src.stem.endswith("_social"):
            # Lets `social_cut.py videos/*.mp4` be re-run safely.
            print(f"Skipping {src} (already a social cut).")
            continue
        dst = args.output or default_output_for(src)
        if not src.is_file():
            print(f"Error: video not found: {src}", file=sys.stderr)
            status = 1
            continue
        if dst.exists() and not args.force:
            print(f"Error: {dst} already exists (use --force).", file=sys.stderr)
            status = 1
            continue
        seed = args.seed if args.seed is not None else random.randrange(2**32)
        cut = select_cut(random.Random(seed), args.scene, args.text, not args.no_text)
        print(f"{src.name}: seed {seed}")
        print("  " + " | ".join(cut.labels()))
        if cut.text:
            print(f"  Hook text ({cut.text_style}): {cut.text!r}")
        try:
            render(src, dst, cut, args.font)
        except subprocess.CalledProcessError as exc:
            print(f"Error: ffmpeg failed on {src} (exit {exc.returncode}).",
                  file=sys.stderr)
            status = 2
            continue
        print(f"  -> {dst}")
    return status


if __name__ == "__main__":
    sys.exit(main())
