"""Tests for slm4ie.evaluation.backends.base."""

import pytest

from slm4ie.evaluation.backends.base import ChatBackend, ChatResult, fold_system_turn, strip_think


# ===============================
# Test Data
# ===============================


class FakeBackend(ChatBackend):
    """A backend that returns a fixed reply."""

    def _complete(self, messages, schema):
        return ChatResult("<think>hmm</think>\n{}", 7, 3, 0.0)


# ===============================
# strip_think
# ===============================


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>a\nb</think>\n\n{}", "{}"),
        ("reasoning only</think>{}", "{}"),
        ('  {"mentions": []} ', '{"mentions": []}'),
        ("<think>never closed", ""),
        ("<think>a</think>x<think>b</think>{}", "{}"),
    ],
)
def test_strip_think_keeps_only_the_answer(raw, expected):
    """Strip think keeps only the answer."""
    assert strip_think(raw) == expected


# ===============================
# ChatBackend
# ===============================


def test_chat_strips_reasoning_and_reports_counts():
    """Chat strips reasoning and reports counts."""
    result = FakeBackend("m").chat([{"role": "user", "content": "x"}], {})

    assert result.text == "{}"
    assert (result.input_tokens, result.output_tokens) == (7, 3)
    assert result.seconds >= 0
    assert (result.cache_write_tokens, result.cache_read_tokens, result.cost_usd) == (0, 0, None)


# ===============================
# fold_system_turn
# ===============================

SYSTEM_AND_USER = [{"role": "system", "content": "Answer in JSON."}, {"role": "user", "content": "Text: Ana."}]


class RecordingBackend(ChatBackend):
    """A backend that keeps the turns it was given."""

    def _complete(self, messages, schema):
        self.seen = messages
        return ChatResult("{}", 1, 1, 0.0)


def test_fold_system_turn_opens_the_user_turn_with_the_system_text():
    """The system text and a blank line open the single user turn, as Gemma 3's template folds it."""
    assert fold_system_turn(SYSTEM_AND_USER) == [{"role": "user", "content": "Answer in JSON.\n\nText: Ana."}]


def test_fold_system_turn_leaves_a_chat_without_system_turn_unchanged():
    """A chat that opens with a user turn passes through."""
    assert fold_system_turn(SYSTEM_AND_USER[1:]) == SYSTEM_AND_USER[1:]


def test_chat_folds_the_system_turn_only_when_asked():
    """A backend built with fold_system sends one user turn; by default it sends both."""
    folded, plain = RecordingBackend("m", fold_system=True), RecordingBackend("m")
    folded.chat(SYSTEM_AND_USER, {})
    plain.chat(SYSTEM_AND_USER, {})

    assert [m["role"] for m in folded.seen] == ["user"]
    assert plain.seen == SYSTEM_AND_USER
