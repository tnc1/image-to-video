import random
import shutil
import subprocess
from pathlib import Path

import pytest

import social_cut as sc

# --- selection -----------------------------------------------------------------

@pytest.mark.parametrize("scene", sc.SCENES)
@pytest.mark.parametrize("seed", range(50))
def test_select_cut_picks_valid_options(scene, seed):
    cut = sc.select_cut(random.Random(seed), scene)
    assert cut.pan in sc.PANS
    assert cut.hook in sc.HOOKS
    assert cut.rhythm in sc.RHYTHMS
    assert cut.look in sc.LOOKS
    assert cut.texture in sc.TEXTURES
    assert cut.finish in sc.FINISHES
    assert cut.text in sc.HOOK_TEXTS[scene]
    assert cut.text_style in sc.TEXT_STYLES


def test_same_seed_gives_same_cut():
    assert sc.select_cut(random.Random(7), "interior") == sc.select_cut(
        random.Random(7), "interior"
    )


def test_custom_text_keeps_the_seeded_effects():
    random_text = sc.select_cut(random.Random(7), "interior")
    custom = sc.select_cut(random.Random(7), "interior", text="Hello")
    assert custom.text == "Hello"
    assert custom.labels() == random_text.labels()


def test_no_text():
    assert sc.select_cut(random.Random(1), "interior", with_text=False).text is None


def test_unknown_scene_rejected():
    with pytest.raises(ValueError):
        sc.select_cut(random.Random(1), "garage")


def test_every_option_appears_across_seeds():
    cuts = [sc.select_cut(random.Random(s), "interior") for s in range(500)]
    for options, attr in [(sc.PANS, "pan"), (sc.HOOKS, "hook"),
                          (sc.RHYTHMS, "rhythm"), (sc.LOOKS, "look"),
                          (sc.TEXTURES, "texture"), (sc.FINISHES, "finish")]:
        assert {getattr(c, attr) for c in cuts} == set(options)


# --- filter graph ----------------------------------------------------------------

def make_cut(**overrides):
    values = dict(pan="Centre hold", hook="White flash", rhythm="Slow push-in",
                  look="Vivid pop", vignette=False, texture="Clean",
                  finish="Fade to black", text=None, text_style="Boxed")
    values.update(overrides)
    return sc.Cut(**values)


def test_speed_ramp_keeps_total_length():
    # A PTS multiplier f stretches a segment's length by f.
    out = sum((end - start) * factor for start, end, factor in sc.SPEED_RAMP)
    assert out == pytest.approx(1.0)


def test_graph_outputs_vertical_frame_and_ends_in_out():
    graph = sc.build_filtergraph(make_cut(), 10.0, None)
    assert "s=1080x1920" in graph
    assert "crop=w=ih*9/16:h=ih" in graph
    assert graph.endswith("[out]")


def test_speed_ramp_only_when_chosen():
    assert "[ramped]" not in sc.build_filtergraph(make_cut(), 10.0, None)
    graph = sc.build_filtergraph(make_cut(rhythm="Speed ramp"), 10.0, None)
    assert "concat=n=3" in graph and graph.startswith("[0:v]split=3")


def test_fade_out_ends_at_clip_end():
    graph = sc.build_filtergraph(make_cut(finish="Flash out"), 8.0, None)
    assert "fade=t=out:st=7.60:d=0.4:color=white" in graph


def test_text_hook_uses_textfile_not_inline_text(tmp_path):
    text_file = tmp_path / "hook.txt"
    graph = sc.build_filtergraph(make_cut(text="It's: 'quoted'"), 10.0, text_file)
    assert f"textfile='{text_file}'" in graph
    assert "quoted" not in graph  # never interpolated into the graph


def test_no_drawtext_without_text_file():
    assert "drawtext" not in sc.build_filtergraph(make_cut(), 10.0, None)


def test_soft_glow_builds_blend_branch():
    graph = sc.build_filtergraph(make_cut(texture="Soft glow"), 10.0, None)
    assert "split[base][g]" in graph and "blend=all_mode=screen" in graph


def test_zoom_expression_terms():
    assert sc._zoom_expr(make_cut(rhythm="Speed ramp", hook="White flash"), 10) == "1"
    assert "it/0.6" in sc._zoom_expr(make_cut(hook="Zoom punch-in"), 10)
    assert sc._zoom_expr(make_cut(rhythm="Zoom beats"), 9).count("exp(") == 2


def test_ffmpeg_command_is_an_argument_list():
    cmd = sc.ffmpeg_command(Path("a b; rm -rf.mp4"), Path("out.mp4"), "g", 10.0)
    assert cmd[0] == "ffmpeg"
    assert "a b; rm -rf.mp4" in cmd  # passed as one argument, never shell-parsed
    assert "-an" in cmd


def test_default_output_name():
    assert sc.default_output_for(Path("videos/kitchen.mp4")) == Path(
        "videos/kitchen_social.mp4"
    )


def test_cli_rejects_output_with_many_inputs():
    with pytest.raises(SystemExit):
        sc.parse_args(["a.mp4", "b.mp4", "-o", "x.mp4"])


def test_cli_text_line_break():
    assert sc.parse_args(["a.mp4", "--text", "one\\ntwo"]).text == "one\ntwo"


def test_main_skips_existing_social_cuts(monkeypatch, capsys):
    monkeypatch.setattr(sc.shutil, "which", lambda tool: "/usr/bin/" + tool)
    assert sc.main(["videos/kitchen_social.mp4", "--no-text"]) == 0
    assert "already a social cut" in capsys.readouterr().out


# --- integration: real ffmpeg render -------------------------------------------

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg not installed",
)


def _synthetic_clip(path: Path, seconds: float = 2.0) -> None:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", f"testsrc2=size=640x360:rate=24:duration={seconds}",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


def _probe(path: Path) -> tuple[int, int, float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    return int(out[0]), int(out[1]), float(out[2])


@needs_ffmpeg
@pytest.mark.parametrize("cut", [
    make_cut(rhythm="Speed ramp", texture="Soft glow", hook="Zoom punch-in",
             text="Wait for it...", vignette=True),
    make_cut(rhythm="Zoom beats", texture="Film grain", hook="Blur snap to focus",
             text="Two\nlines", text_style="Outlined", pan="Pan right to left"),
], ids=["ramp-glow-punch", "beats-grain-blur"])
def test_render_produces_vertical_clip_of_same_length(tmp_path, cut):
    if not sc.DEFAULT_FONT.is_file():
        pytest.skip("default font missing")
    src, dst = tmp_path / "clip.mp4", tmp_path / "clip_social.mp4"
    _synthetic_clip(src)
    sc.render(src, dst, cut, sc.DEFAULT_FONT)
    width, height, duration = _probe(dst)
    assert (width, height) == (1080, 1920)
    assert duration == pytest.approx(2.0, abs=0.1)
    assert dst.with_suffix(".srt").is_file()
    assert not (tmp_path / "clip_social.tmp.mp4").exists()
