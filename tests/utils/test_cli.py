"""Tests for slm4ie.utils.cli helpers."""

import argparse

import pytest

from slm4ie.utils.cli import add_keys, add_tags, parse_tags, resolve_collection, validate_keys

pytestmark = pytest.mark.dependency_groups()

# ===============================
# --tag
# ===============================


def test_tags_parse_to_a_dict_and_a_pair_without_equals_sign_is_refused():
    """Repeated --tag KEY=VALUE becomes a dict split at the first `=`; a bare word raises naming it."""
    parser = argparse.ArgumentParser()
    add_tags(parser)

    args = parser.parse_args(["--tag", "tier=scratch", "--tag", "note=a=b"])

    assert parse_tags(args.tag) == {"tier": "scratch", "note": "a=b"}
    with pytest.raises(ValueError, match="'scratch'"):
        parse_tags(["scratch"])


# ===============================
# Selection: keys, --all, --collection
# ===============================

_COLLECTIONS = {"showcase": ["pos/a", "ner/a"]}


def _parse_selection(argv: list[str]) -> argparse.Namespace:
    """Parse *argv* with the shared selection arguments, collection included, and validate it."""
    parser = argparse.ArgumentParser()
    add_keys(parser, "entries", "entry keys", "every entry", collection_help="a named collection")
    args = parser.parse_args(argv)
    validate_keys(parser, args, "entries")
    return args


def test_collection_selects_its_answered_entries_and_logs_each_skipped_one(caplog):
    """`--collection` yields the listed keys the script answers, and one info line per skipped entry."""
    args = _parse_selection(["--collection", "showcase"])

    with caplog.at_level("INFO", logger="slm4ie.utils.cli"):
        keys = resolve_collection(args.collection, _COLLECTIONS, answers=lambda key: key.startswith("ner/"))

    assert keys == ["ner/a"]
    assert [r.getMessage() for r in caplog.records] == ["skipped entry=pos/a family=pos: this script cannot answer it"]


def test_positional_keys_are_selected_in_the_order_given():
    """A mix of positional keys parses in the order given, with no collection named."""
    args = _parse_selection(["pos/a", "ner/b"])

    assert (args.entries, args.collection) == (["pos/a", "ner/b"], None)


def test_unknown_collection_is_refused_naming_it_and_the_known_ones():
    """A collection the registry does not declare raises, naming it and the declared collections."""
    args = _parse_selection(["--collection", "missing"])

    with pytest.raises(ValueError, match=r"'missing'.*\['showcase'\]"):
        resolve_collection(args.collection, _COLLECTIONS)
