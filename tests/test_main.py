import base64
import random
from types import SimpleNamespace

import pytest

import main

JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"fake-jpeg-body"
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"fake-png-body"
VIDEO_BYTES = b"fake-mp4-bytes"


class FakeInteractions:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def fake_client(response):
    return SimpleNamespace(interactions=FakeInteractions(response))


def ok_response():
    data = base64.b64encode(VIDEO_BYTES).decode()
    return SimpleNamespace(status="completed", output_video=SimpleNamespace(data=data))


# --- shot selection ---------------------------------------------------------

@pytest.mark.parametrize("scene", main.SCENES)
@pytest.mark.parametrize("seed", range(100))
def test_select_shot_picks_one_move_and_one_or_two_life_items(scene, seed):
    shot = main.select_shot(random.Random(seed), scene)
    assert shot.camera_move in main.CAMERA_MOVES[scene]
    assert 1 <= len(shot.scene_life) <= main.MAX_SCENE_LIFE
    assert len(set(shot.scene_life)) == len(shot.scene_life)  # no duplicates
    assert all(item in main.SCENE_LIFE[scene] for item in shot.scene_life)


def test_select_shot_is_reproducible_with_same_seed():
    assert main.select_shot(random.Random(42), "interior") == main.select_shot(
        random.Random(42), "interior"
    )


def test_select_shot_varies_across_seeds():
    moves = {main.select_shot(random.Random(s), "interior").camera_move for s in range(50)}
    counts = {len(main.select_shot(random.Random(s), "interior").scene_life) for s in range(50)}
    assert len(moves) > 1
    assert counts == {1, 2}


def test_select_shot_rejects_unknown_scene():
    with pytest.raises(ValueError):
        main.select_shot(random.Random(0), "underwater")


def test_scene_lists_do_not_mix():
    # Interior-only motion must never be offered for an exterior shot.
    assert not any("curtain" in i.prompt.lower() for i in main.SCENE_LIFE["exterior"])
    assert not any("cloud" in i.prompt.lower() for i in main.SCENE_LIFE["interior"])


def test_effect_wording_is_not_too_subtle():
    # "Subtle"/"gentle" camera moves were invisible in earlier test videos.
    for move in main.CAMERA_MOVES["interior"] + main.CAMERA_MOVES["exterior"]:
        assert "subtle" not in move.prompt.lower()


def test_build_prompt_includes_shot_and_faithfulness_rules():
    shot = main.Shot(
        main.Effect("Move", "MOVE-X"),
        [main.Effect("A", "LIFE-A"), main.Effect("B", "LIFE-B")],
    )
    prompt = main.build_prompt(shot)
    assert "Camera move:\n- MOVE-X" in prompt
    assert "Scene life:\n- LIFE-A\n- LIFE-B" in prompt
    assert "clearly visible" in prompt
    assert "wall art, pictures, text and screen contents" in prompt
    assert "Only animate things that are already in the photograph" in prompt
    assert "Preserve the original architecture" in prompt


def test_cli_scene_defaults_to_interior_and_validates():
    assert main.parse_args(["in.jpg"]).scene == "interior"
    assert main.parse_args(["in.jpg", "--scene", "exterior"]).scene == "exterior"
    with pytest.raises(SystemExit):
        main.parse_args(["in.jpg", "--scene", "garden"])


# --- image loading ----------------------------------------------------------

@pytest.mark.parametrize(
    "data,expected", [(JPEG_BYTES, "image/jpeg"), (PNG_BYTES, "image/png")]
)
def test_detect_mime_type(data, expected):
    assert main.detect_mime_type(data) == expected


def test_detect_mime_type_rejects_other_formats():
    with pytest.raises(ValueError):
        main.detect_mime_type(b"GIF89a...")


def test_load_image_uses_content_not_extension(tmp_path):
    path = tmp_path / "photo.jpg"  # misleading extension
    path.write_bytes(PNG_BYTES)
    b64, mime = main.load_image(path)
    assert mime == "image/png"
    assert base64.b64decode(b64) == PNG_BYTES


# --- video generation -------------------------------------------------------

def test_generate_video_sends_image_and_prompt_and_decodes_output():
    client = fake_client(ok_response())
    result = main.generate_video(client, "aW1n", "image/png", "prompt", "model-x")
    assert result == VIDEO_BYTES
    call = client.interactions.calls[0]
    assert call["model"] == "model-x"
    assert call["timeout"] == main.REQUEST_TIMEOUT_S == 600.0
    assert "response_format" not in call  # model defaults apply
    assert call["input"] == [
        {"type": "image", "data": "aW1n", "mime_type": "image/png"},
        {"type": "text", "text": "prompt"},
    ]


def test_generate_video_sends_response_format_when_options_set():
    client = fake_client(ok_response())
    main.generate_video(client, "x", "image/jpeg", "p", "m", duration_s=3, resolution="360p")
    assert client.interactions.calls[0]["response_format"] == {
        "type": "video", "duration": "3s", "resolution": "360p"
    }


def test_generate_video_sends_aspect_ratio():
    client = fake_client(ok_response())
    main.generate_video(client, "x", "image/jpeg", "p", "m", aspect_ratio="9:16")
    assert client.interactions.calls[0]["response_format"] == {
        "type": "video", "aspect_ratio": "9:16"
    }


def test_main_passes_aspect_ratio(tmp_path):
    image = tmp_path / "in.jpg"
    image.write_bytes(JPEG_BYTES)
    client = fake_client(ok_response())
    out = tmp_path / "out.mp4"
    assert main.main([str(image), "-o", str(out), "--aspect-ratio", "9:16"], client=client) == 0
    assert client.interactions.calls[0]["response_format"]["aspect_ratio"] == "9:16"


@pytest.mark.parametrize("args", [["--duration", "2"], ["--duration", "16"],
                                  ["--resolution", "480p"], ["--aspect-ratio", "4:3"]])
def test_cli_rejects_invalid_output_options(args):
    with pytest.raises(SystemExit):
        main.parse_args(["in.jpg", *args])


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(status="blocked", output_video=None),
        SimpleNamespace(status="completed", output_video=SimpleNamespace(data="")),
        SimpleNamespace(status="completed"),
    ],
)
def test_generate_video_raises_when_no_video(response):
    with pytest.raises(main.VideoGenerationError):
        main.generate_video(fake_client(response), "x", "image/jpeg", "p", "m")


# --- end to end through main() ---------------------------------------------

def test_main_writes_video(tmp_path):
    image = tmp_path / "in.jpg"
    image.write_bytes(JPEG_BYTES)
    out = tmp_path / "out.mp4"
    code = main.main([str(image), "-o", str(out), "--seed", "1"], client=fake_client(ok_response()))
    assert code == 0
    assert out.read_bytes() == VIDEO_BYTES
    assert not (tmp_path / "out.mp4.tmp").exists()


def test_main_missing_image_returns_error(tmp_path, capsys):
    code = main.main([str(tmp_path / "nope.jpg")], client=fake_client(ok_response()))
    assert code == 1
    assert "image not found" in capsys.readouterr().err


def test_main_refuses_to_overwrite_without_force(tmp_path):
    image = tmp_path / "in.jpg"
    image.write_bytes(JPEG_BYTES)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"existing")
    client = fake_client(ok_response())
    assert main.main([str(image), "-o", str(out)], client=client) == 1
    assert out.read_bytes() == b"existing"
    assert client.interactions.calls == []  # no paid API call was made

    assert main.main([str(image), "-o", str(out), "--force"], client=client) == 0
    assert out.read_bytes() == VIDEO_BYTES


def test_main_reports_api_failure(tmp_path, capsys):
    image = tmp_path / "in.jpg"
    image.write_bytes(JPEG_BYTES)
    out = tmp_path / "out.mp4"
    code = main.main([str(image), "-o", str(out)], client=fake_client(RuntimeError("quota")))
    assert code == 2
    assert "quota" in capsys.readouterr().err
    assert not out.exists()


def test_main_reports_timeout_by_name(tmp_path, capsys):
    image = tmp_path / "in.jpg"
    image.write_bytes(JPEG_BYTES)
    out = tmp_path / "out.mp4"
    code = main.main([str(image), "-o", str(out)], client=fake_client(TimeoutError("took too long")))
    assert code == 2
    assert "(TimeoutError)" in capsys.readouterr().err
    assert not out.exists()


# --- output location ---------------------------------------------------------

def test_default_output_goes_to_videos_folder_named_after_image():
    assert main.default_output_for(main.Path("samples/kitchen.jpg")) == main.Path("videos/kitchen.mp4")


def test_main_without_output_saves_into_videos_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep the test out of the real videos/ folder
    (tmp_path / "room.jpg").write_bytes(JPEG_BYTES)
    assert main.main(["room.jpg", "--seed", "1"], client=fake_client(ok_response())) == 0
    assert (tmp_path / "videos" / "room.mp4").read_bytes() == VIDEO_BYTES


def test_save_video_creates_missing_parent_folders(tmp_path):
    out = tmp_path / "a" / "b" / "clip.mp4"
    main.save_video(VIDEO_BYTES, out)
    assert out.read_bytes() == VIDEO_BYTES


# --- effect labels (subtitles) ----------------------------------------------

ALL_EFFECTS = [e for lists in (main.CAMERA_MOVES, main.SCENE_LIFE) for v in lists.values() for e in v]


def test_every_effect_has_a_short_label():
    for effect in ALL_EFFECTS:
        assert effect.label and len(effect.label) <= 30, effect.label
        assert effect.label != effect.prompt


def test_shot_caption_names_camera_move_and_scene_life():
    shot = main.Shot(main.Effect("Dolly push-in", "p"),
                     [main.Effect("Shifting sunlight", "p"), main.Effect("Plants moving", "p")])
    assert main.shot_caption(shot) == "Camera: Dolly push-in\nScene: Shifting sunlight, Plants moving"


@pytest.mark.parametrize("seconds,expected", [
    (0, "00:00:00,000"), (3.029, "00:00:03,029"), (15, "00:00:15,000"), (3725.5, "01:02:05,500"),
])
def test_srt_time_format(seconds, expected):
    assert main._srt_time(seconds) == expected


def test_build_srt_is_one_cue_covering_whole_clip():
    srt = main.build_srt("Camera: X\nScene: Y", 5)
    assert srt == "1\n00:00:00,000 --> 00:00:05,000\nCamera: X\nScene: Y\n"


def test_build_srt_rejects_non_positive_duration():
    with pytest.raises(ValueError):
        main.build_srt("x", 0)


def test_main_writes_subtitles_next_to_video(tmp_path):
    image = tmp_path / "in.jpg"
    image.write_bytes(JPEG_BYTES)
    out = tmp_path / "out.mp4"
    assert main.main([str(image), "-o", str(out), "--seed", "1", "--duration", "5"],
                     client=fake_client(ok_response())) == 0
    srt = (tmp_path / "out.srt").read_text()
    shot = main.select_shot(random.Random(1), "interior")
    assert "00:00:00,000 --> 00:00:05,000" in srt
    assert f"Camera: {shot.camera_move.label}" in srt


def test_main_writes_no_subtitles_when_generation_fails(tmp_path):
    image = tmp_path / "in.jpg"
    image.write_bytes(JPEG_BYTES)
    out = tmp_path / "out.mp4"
    assert main.main([str(image), "-o", str(out)], client=fake_client(RuntimeError("x"))) == 2
    assert not (tmp_path / "out.srt").exists()
