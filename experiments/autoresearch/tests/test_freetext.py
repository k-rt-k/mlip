"""Free-text split builder: reply parsing, verbatim check, caching and example rewriting."""
import json

from experiments.autoresearch import compare, freetext as F


def test_build_messages_carries_only_the_title():
    m = F.build_messages("beach vibes")
    assert m[0]["role"] == "system" and '"beach vibes"' in m[1]["content"]


def test_parse_reply():
    assert F.parse_reply('"Give me sunny songs for the beach."\n') == "Give me sunny songs for the beach."
    assert F.parse_reply("\n  Calm tracks for sleeping\nextra line") == "Calm tracks for sleeping"
    assert F.parse_reply("SKIP") is None and F.parse_reply("skip.") is None
    assert F.parse_reply("SKIP - just a name") is None and F.parse_reply("SKIP: no intent") is None
    assert F.parse_reply("Skipping songs") == "Skipping songs"
    assert F.parse_reply("") is None and F.parse_reply(None) is None
    assert F.parse_reply("word " * 41) is None


def test_verbatim_whole_words():
    assert F.verbatim("Beach Vibes!", "some beach vibes please")
    assert not F.verbatim("rap", "trap music please")
    assert not F.verbatim("chill", "mellow tracks")


def test_rewrite_titles_caches(tmp_path):
    calls = []

    def complete(messages):
        calls.append(messages[1]["content"])
        return "SKIP" if "asdf" in messages[1]["content"] else "Mellow songs to relax to"
    path = tmp_path / "c.jsonl"
    assert F.rewrite_titles(["chill", "asdf"], complete, path) == {"chill": "Mellow songs to relax to", "asdf": None}
    assert F.rewrite_titles(["chill", "asdf"], complete, path)["chill"] == "Mellow songs to relax to"
    assert len(calls) == 2                                    # second call fully cached
    assert len(path.read_text().splitlines()) == 2


def test_make_examples_rewrites_and_drops_skipped():
    rows = [{"example_id": "mpd-dev:1:5", "split": "mpd-dev", "prompt": "chill", "seed_ids": [1],
             "seed_keys": ["k"], "hidden_keys": ["h"], "meta": {"n_seeds": 5, "title": "chill"}},
            {"example_id": "mpd-dev:2:5", "split": "mpd-dev", "prompt": "asdf", "seed_ids": [], "seed_keys": [],
             "hidden_keys": ["h"], "meta": {"n_seeds": 5, "title": "asdf"}}]
    out = F.make_examples(rows, {"chill": "Mellow songs", "asdf": None}, "mpd-dev-freetext")
    assert len(out) == 1
    r = out[0]
    assert r["prompt"] == "Mellow songs" and r["split"] == "mpd-dev-freetext"
    assert r["meta"]["title"] == "chill" and r["hidden_keys"] == ["h"] and r["example_id"] == "mpd-dev:1:5"
    assert rows[0]["prompt"] == "chill"                       # input untouched


def test_split_titles_prefers_meta_title(tmp_path, monkeypatch):
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"example_id": "a", "prompt": "Mellow songs", "meta": {"title": "chill"}},
        {"example_id": "b", "prompt": "rock", "meta": {}},
        {"example_id": "c", "prompt": None, "meta": {}}]))
    monkeypatch.setattr(compare, "_split_path", lambda split: p)
    assert compare.split_titles("x") == {"a": "chill", "b": "rock"}


def test_load_cache_skips_truncated_line(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"title": "chill", "request": "Mellow songs"}\n{"title": "ro', encoding="utf-8")
    assert list(F.load_cache(p)) == ["chill"]


def test_main_refuses_held_out_and_in_place():
    import pytest
    for argv in (["--source", "mpd-test"], ["--out", "ytm-test"], ["--source", "mpd-dev", "--out", "mpd-dev"]):
        with pytest.raises(SystemExit):
            F.main(argv)
