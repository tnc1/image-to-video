import base64
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

import house_tour as ht

PNG = b"\x89PNG\r\n\x1a\n" + b"fake-png"
JPEG = b"\xff\xd8\xff\xe0" + b"fake-jpeg"
MP4 = b"fake-mp4"


# --- timing -------------------------------------------------------------------------

def test_planned_tour_is_at_most_15_seconds():
    total = ht.tour_length([ht.CLIP_S] * len(ht.SHOTS))
    assert total <= 15.0
    assert total == pytest.approx(5 * 3 - 4 * 0.4)


def test_xfade_offsets_start_each_transition_before_clip_end():
    assert ht.xfade_offsets([3, 3, 3], 0.4) == pytest.approx([2.6, 5.2])


def test_end_card_fits_after_last_transition():
    durations = [ht.CLIP_S] * len(ht.SHOTS)
    last_transition_end = ht.xfade_offsets(durations)[-1] + ht.TRANSITION_S
    assert ht.tour_length(durations) - ht.END_CARD_S <= last_transition_end + 1.0


# --- plan and prompts -------------------------------------------------------------------

def test_shot_keys_unique_and_refs_point_backwards():
    keys = [s.key for s in ht.SHOTS]
    assert len(keys) == len(set(keys))
    for i, shot in enumerate(ht.SHOTS):
        assert set(shot.refs) <= set(keys[:i])


def test_lights_that_switch_on_start_off_in_the_photo():
    for shot in ht.SHOTS:
        if "switch on" in shot.moment or "flick on" in shot.moment:
            assert "OFF" in shot.photo or "DARK" in shot.photo, shot.key


def test_photo_prompt_includes_bible_and_reference_note():
    first, second = ht.SHOTS[0], ht.SHOTS[1]
    assert ht.HOUSE_BIBLE in ht.photo_prompt(first)
    assert "SAME house" not in ht.photo_prompt(first)
    assert "SAME house" in ht.photo_prompt(second)


def test_clip_prompt_names_camera_and_moment():
    prompt = ht.clip_prompt(ht.SHOTS[1])
    assert ht.SHOTS[1].camera in prompt and ht.SHOTS[1].moment in prompt
    assert f"{ht.CLIP_S}-second" in prompt


@pytest.mark.parametrize("seed", range(100))
def test_select_edit_never_repeats_a_transition_back_to_back(seed):
    edit = ht.select_edit(random.Random(seed), 4)
    assert len(edit.transitions) == 4
    assert all(a != b for a, b in zip(edit.transitions, edit.transitions[1:]))
    assert set(edit.transitions) <= set(ht.TRANSITIONS)


def test_last_room_label_ends_before_end_card():
    durations = [3.0] * 5
    total = ht.tour_length(durations)
    last_start = ht.xfade_offsets(durations)[-1]
    end = ht.label_end(3.0, last_start, total - ht.END_CARD_S)
    assert last_start + end <= total - ht.END_CARD_S + 1e-9
    # Earlier rooms keep their label until their outgoing transition.
    assert ht.label_end(3.0, 0.0, total - ht.END_CARD_S) == pytest.approx(2.6)


def test_tour_graph_structure(tmp_path):
    edit = ht.select_edit(random.Random(3), 4)
    graph = ht.build_tour_graph(edit, [3.0] * 5, tmp_path)
    assert graph.count("xfade=") == 4
    assert graph.count("drawtext=") == 4 + 2  # 4 room labels + hook + end card
    assert "offset=2.600" in graph and "offset=10.400" in graph
    assert graph.endswith("[out]")


# --- photos stage --------------------------------------------------------------------

class FakeModels:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def generate_content(self, model, contents, config):
        self.calls.append(contents)
        if self.fail_on and self.fail_on in contents[-1]:
            raise RuntimeError("quota")
        part = SimpleNamespace(inline_data=SimpleNamespace(data=PNG))
        return SimpleNamespace(candidates=[SimpleNamespace(
            content=SimpleNamespace(parts=[part]))])


def photos_client(**kw):
    return SimpleNamespace(models=FakeModels(**kw))


def test_photos_stage_generates_all_with_references(tmp_path):
    client = photos_client()
    assert ht.stage_photos(tmp_path, client, set(), None) == 0
    assert len(client.models.calls) == len(ht.SHOTS)
    # The first shot has no references; later shots send theirs first.
    assert len(client.models.calls[0]) == 1
    assert len(client.models.calls[2]) == 1 + len(ht.SHOTS[2].refs)
    assert (tmp_path / "photos" / "01_exterior.png").read_bytes() == PNG


def test_photos_stage_reuses_existing_and_redoes_on_request(tmp_path):
    ht.stage_photos(tmp_path, photos_client(), set(), None)
    client = photos_client()
    assert ht.stage_photos(tmp_path, client, {"kitchen"}, None) == 0
    assert len(client.models.calls) == 1  # only the kitchen


def test_photos_stage_stops_on_failure(tmp_path, capsys):
    client = photos_client(fail_on="kitchen with")
    assert ht.stage_photos(tmp_path, client, set(), None) == 2
    assert "kitchen failed" in capsys.readouterr().err


def test_photos_from_dir_copies_real_photos(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    for shot in ht.SHOTS:
        (real / f"{shot.key}.jpg").write_bytes(JPEG)
    tour = tmp_path / "tour"
    assert ht.stage_photos(tour, None, set(), real) == 0
    assert (tour / "photos" / "02_living.jpg").read_bytes() == JPEG


def test_photos_from_dir_reports_missing_room(tmp_path):
    (tmp_path / "real").mkdir()
    assert ht.stage_photos(tmp_path / "t", None, set(), tmp_path / "real") == 1


# --- clips stage -----------------------------------------------------------------------

class FakeInteractions:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_on and self.fail_on in kwargs["input"][1]["text"]:
            raise RuntimeError("boom")
        data = base64.b64encode(MP4).decode()
        return SimpleNamespace(status="completed", output_video=SimpleNamespace(data=data))


def clips_client(**kw):
    return SimpleNamespace(interactions=FakeInteractions(**kw))


def with_photos(tmp_path):
    ht.stage_photos(tmp_path, photos_client(), set(), None)
    return tmp_path


def test_clips_stage_sends_vertical_1080p_3s(tmp_path):
    tour = with_photos(tmp_path)
    client = clips_client()
    assert ht.stage_clips(tour, client, set()) == 0
    assert len(client.interactions.calls) == len(ht.SHOTS)
    assert client.interactions.calls[0]["response_format"] == {
        "type": "video", "duration": "3s", "resolution": "1080p", "aspect_ratio": "9:16"
    }
    assert (tour / "clips" / "05_terrace.mp4").read_bytes() == MP4


def test_clips_stage_requires_photos(tmp_path):
    assert ht.stage_clips(tmp_path, clips_client(), set()) == 1


def test_one_failed_clip_keeps_the_others(tmp_path):
    tour = with_photos(tmp_path)
    assert ht.stage_clips(tour, clips_client(fail_on="pendant"), set()) == 2
    assert not (tour / "clips" / "03_kitchen.mp4").exists()
    assert (tour / "clips" / "04_bedroom.mp4").exists()
    # Re-running only generates the missing clip.
    client = clips_client()
    assert ht.stage_clips(tour, client, set()) == 0
    assert len(client.interactions.calls) == 1


def test_assemble_requires_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(ht.shutil, "which", lambda tool: "/usr/bin/" + tool)
    assert ht.stage_assemble(tmp_path, 1, False) == 1
