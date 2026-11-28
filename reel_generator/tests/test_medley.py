"""Medley lists one category in time order and the score climbs with it."""

from reel_generator.highlight import Highlight
from reel_generator.reels_medley import (
    events_for_medley,
    highlights_for_category,
    moments_for_category,
    parse_picks,
    split_moments,
)
from reel_generator.scoreboard import board_for_highlight, collect_score_events


def _report() -> dict:
    return {
        "verdict": {"scoreboard": [{"speaker": "Anna"}, {"speaker": "Boris"}]},
        "behavioral_analysis": {
            "speakers": [
                {
                    "speaker": "Anna",
                    "civility": {
                        "incivility": [
                            "Anna [00:20]: second attack from anna now",
                            "Anna [00:05]: first attack from anna now",
                        ]
                    },
                },
                {
                    "speaker": "Boris",
                    "civility": {
                        "incivility": [
                            "Boris [00:12]: middle attack from boris now | Boris [00:40]: the real insult lands here",
                        ]
                    },
                },
            ]
        },
    }


def test_incivility_medley_is_chronological_and_the_score_climbs():
    report = _report()
    items = highlights_for_category(report, "x", [], "incivility")
    assert [item.timestamp_label for item in items] == ["00:05", "00:12", "00:20"]
    assert [item.speaker for item in items] == ["Anna", "Boris", "Anna"]

    events = collect_score_events(report, [], "x")
    boards = [board_for_highlight(events, item, report) for item in items]
    assert [(b.left_before, b.left_after) for b in boards] == [(0, 1), (1, 1), (1, 2)]
    assert [(b.right_before, b.right_after) for b in boards] == [(0, 0), (0, 1), (1, 1)]
    assert [b.scoring_side for b in boards] == ["left", "right", "left"]


def test_a_bundled_attack_splits_into_separate_moments():
    report = _report()
    moments = moments_for_category(report, "x", [], "incivility")
    assert [item.timestamp_label for item in moments] == ["00:05", "00:12", "00:20", "00:40"]
    bundled = [item for item in moments if item.timestamp_label == "00:40"][0]
    assert bundled.quote == "the real insult lands here"
    assert "#m" in bundled.source_path
    assert "middle attack" not in bundled.quote


def test_stage_direction_is_not_part_of_the_spoken_quote():
    item = Highlight(
        discussion_id="x",
        speaker="Anna",
        kind="incivility",
        index=0,
        source_path="path",
        timestamp_s=1.0,
        timestamp_label="00:01",
        quote="Anna [00:01]: (cez seba) first line here | Anna [00:09]: second line here",
        detail="Anna [00:01]: (cez seba) first line here | Anna [00:09]: second line here",
        outcome="",
        stamp_text="ÚTOK",
        stamp_key="incivility",
    )
    first, second = split_moments(item)
    assert first.quote == "first line here"
    assert second.quote == "second line here"


def test_a_single_line_drops_the_speaker_stamp():
    item = Highlight(
        discussion_id="x",
        speaker="Michal",
        kind="incivility",
        index=0,
        source_path="path",
        timestamp_s=1.0,
        timestamp_label="01:15:16",
        quote="Michal Šimečka [01:15:16]: Neskáčte mi do reči, ste drzý jak opica.",
        detail="Michal Šimečka [01:15:16]: Neskáčte mi do reči, ste drzý jak opica.",
        outcome="",
        stamp_text="ÚTOK",
        stamp_key="incivility",
    )
    (only,) = split_moments(item)
    assert only.quote == "Neskáčte mi do reči, ste drzý jak opica."
    assert only.source_path == "path"


def test_parse_picks_accepts_numbers_and_all():
    assert parse_picks("1, 4", 5) == [0, 3]
    assert parse_picks("all", 3) == [0, 1, 2]
    assert parse_picks("2 2", 3) == [1]


def test_model_keeps_every_attack_and_only_trims_the_quote():
    from reel_generator.reels_medley import choices_from_model, clip_for_every_entry

    moments = moments_for_category(_report(), "x", [], "incivility")
    boris = [index for index, item in enumerate(moments) if item.speaker == "Boris"]
    assert len(boris) == 2
    chosen = clip_for_every_entry(
        moments,
        choices_from_model(
            {"parts": [{"n": boris[1] + 1, "quote": "the real insult"}]},
            len(moments),
        ),
    )
    assert len(chosen) == 3
    assert [item.speaker for item in chosen].count("Anna") == 2
    insult = next(item for item in chosen if item.speaker == "Boris")
    assert insult.quote == "the real insult"
    assert insult.timestamp_label == "00:40"


def test_skipped_line_does_not_move_the_score():
    report = _report()
    moments = moments_for_category(report, "x", [], "incivility")
    anna = [item for item in moments if item.speaker == "Anna"]
    events = events_for_medley(anna)
    boards = [board_for_highlight(events, item, report) for item in anna]
    assert [(b.left_before, b.left_after) for b in boards] == [(0, 1), (1, 2)]
    assert [(b.right_before, b.right_after) for b in boards] == [(0, 0), (0, 0)]


def test_best_keeps_only_the_lines_the_model_picked():
    from reel_generator.reels_medley import narrow_choices

    moments = moments_for_category(_report(), "x", [], "incivility")
    chosen = narrow_choices(moments, [(0, None), (3, "the real insult"), (0, None)])
    assert [item.timestamp_label for item in chosen] == ["00:05", "00:40"]
    assert chosen[1].quote == "the real insult"


def test_fair_conduct_medley_counts_on_its_own_line():
    report = _report()
    report["behavioral_analysis"]["speakers"][0]["civility"]["fair_conduct"] = [
        'Anna [00:30]: suhlasim ze odmeny boli prilis vysoke'
    ]
    items = highlights_for_category(report, "x", [], "fair_conduct")
    assert [item.stamp_text for item in items] == ["FÉR"]
    board = board_for_highlight(collect_score_events(report, [], "x"), items[0], report)
    assert board.label == "FÉR"
    assert (board.left_before, board.left_after) == (0, 1)
    assert (board.right_before, board.right_after) == (0, 0)


def test_best_pool_mixes_hits_and_drops_a_near_repeat():
    report = _report()
    report["behavioral_analysis"]["speakers"][0]["civility"]["fair_conduct"] = [
        'Anna [00:06]: suhlasim ze odmeny boli prilis vysoke'
    ]
    items = highlights_for_category(report, "x", [], "best")
    assert {item.kind for item in items} == {"incivility"}
    report["behavioral_analysis"]["speakers"][0]["civility"]["fair_conduct"] = [
        'Anna [01:10]: suhlasim ze odmeny boli prilis vysoke'
    ]
    items = highlights_for_category(report, "x", [], "best")
    assert {item.kind for item in items} == {"incivility", "fair_conduct"}


def test_facts_medley_refuses_a_mixed_verdict():
    try:
        highlights_for_category({"facts": []}, "x", [], "facts")
    except ValueError as exc:
        assert "verdict" in str(exc)
    else:
        raise AssertionError("mixed facts should not share one score line")


def test_dodge_medley_keeps_the_end_of_the_question():
    from reel_generator.align import Word
    from reel_generator.config import ReelStyle
    from reel_generator.timeline import plan_window
    from reel_generator.transcript import TranscriptLine

    item = Highlight(
        discussion_id="x",
        speaker="Minister",
        kind="question_dodging",
        index=0,
        source_path="p",
        timestamp_s=10.0,
        timestamp_label="00:10",
        quote="kolko pravicovych extremistov eviduje policia na slovensku",
        detail="",
        outcome="dodged",
        stamp_text="UHNUTIE",
        stamp_key="dodge",
    )
    words = []
    question = "kolko pravicovych extremistov eviduje policia na slovensku teraz hned".split()
    for index, token in enumerate(question):
        words.append(Word(token, 10.0 + index * 0.8, 10.4 + index * 0.8, "Moderátor"))
    for index in range(12):
        words.append(Word("odpoved", 20.0 + index * 0.5, 20.4 + index * 0.5, "Minister"))
    lines = [
        TranscriptLine("Moderátor", 10.0, 19.5, "otazka", "00:10"),
        TranscriptLine("Minister", 20.0, 40.0, "odpoved", "00:20"),
    ]
    window = plan_window(
        item,
        lines,
        words,
        ReelStyle(),
        answer_seconds=9.0,
        lead_seconds=0.25,
        tail_seconds=0.35,
        question_keep_s=3.0,
    )
    assert window.stamp_at == 20.0
    assert 16.5 <= window.start <= 17.2
    assert window.end >= window.stamp_at + 8.0


def test_sped_answer_raises_the_pitch():
    from reel_generator.scoreboard import _retimed_audio, pitch_follows_speed

    assert pitch_follows_speed(2.5, False) is True
    assert pitch_follows_speed(1.0, False) is False
    tape = _retimed_audio(3.0, 3.0, 12.0, 0.0, True)
    assert "asetrate=144000" in tape
    assert "atempo" not in tape
    kept = _retimed_audio(3.0, 2.0, 12.0, 0.0, False)
    assert "atempo=2.000" in kept
    assert "asetrate" not in kept
