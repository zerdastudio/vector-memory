"""The cases left open by 2.0.6: replies whose indexes do not say everything, an embedder that changes model while it
answers, names that SQLite may read as URIs, a reembed among texts that are mostly refused, and two stores on one file."""
import asyncio
import os
import random
import sqlite3
import threading
from types import SimpleNamespace as NS

import pytest

import test_review_cases
from test_review_cases import Switch
from test_review_cases_2 import by_distance, sql
from test_review_cases_3 import Refuses, filled
from test_store import Fixed, run

from vector_memory import (ADD, Calibration, EmbedderChain, EmbeddingError, HashingEmbedder, MemoryStore,
                           OpenAIEmbedder, calibrate)
from vector_memory import store as store_module
from vector_memory.calibrate import main as calibrate_main

cli = test_review_cases.cli   # the fixture


# ---- which text a vector is for ------------------------------------------------------------------------------

def answered(indexes, texts):
    """What OpenAIEmbedder gives when the reply has these indexes, and the vector of row n is [n, 1]."""
    async def create(**kw):
        return NS(data=[NS(index=i, embedding=[float(n), 1.0]) for n, i in enumerate(indexes)])
    client = NS(embeddings=NS(create=create))
    return [int(v[0]) for v in run(OpenAIEmbedder("m", client=client).embed(texts, "document"))]


@pytest.mark.parametrize("indexes, rows", [
    ([3, 2, 1], [2, 1, 0]), (["1", "0"], [1, 0]), ([1.0, 0.0], [1, 0]),
    ([None, 1, 2], [0, 1, 2]), ([0, 1, None], [0, 1, 2]), ([5], [0]), ([-1, -1], [0, 1]), ([True, False], [0, 1]),
    ([2 ** 53 + 3, 2 ** 53 + 1], [1, 0])])
def test_indexes_that_give_an_order_are_followed(indexes, rows):
    assert answered(indexes, ["t"] * len(indexes)) == rows


@pytest.mark.parametrize("indexes", [[0, 0, 1], [1, 1, 0], [2, None, None], [None, 0, None], [7, None], [1, None],
                                     [1, 2, None], [None, None, 2], [0, None, None], [float("nan"), 0],
                                     [float("inf"), 0], [-1, 0], [-0.5, 0]])
def test_indexes_that_contradict_the_order_and_give_no_other_are_refused(indexes):
    with pytest.raises(EmbeddingError, match="do not say which text"):
        answered(indexes, ["t"] * len(indexes))


# ---- an embedder that changes model while it answers ---------------------------------------------------------

class Routed:
    """Two models whose spaces are swapped. The model of a request is the one in use when it leaves."""
    tables = {"A": {"due date": [1.0, 0.0], "test run": [0.0, 1.0]}, "B": {"due date": [0.0, 1.0], "test run": [1.0, 0.0]}}

    def __init__(self, *changes):
        self.model_id, self.changes, self.asked = "A", list(changes), 0

    async def embed(self, texts, kind):
        table, self.asked = self.tables[self.model_id], self.asked + 1
        if self.changes:
            self.model_id = self.changes.pop(0)
        return [table[t] for t in texts]


async def named(embedder, texts):
    embedder.model_id = "A"
    return [embedder.tables["A"][t] for t in texts]


def test_a_vector_never_has_the_stamp_of_a_model_that_came_after_it():
    async def go():
        async with MemoryStore(":memory:", Routed("B")) as s:
            first, second = await s.remember("due date"), await s.remember("test run")
            assert [first.op, second.op] == [ADD, ADD] and first.model_id == "B"
            assert [h.text for h in await s.recall("due date", k=1)] == ["due date"]
    run(go())


def test_an_embedder_that_keeps_changing_model_has_failed():
    changing = Routed("B", "A")
    with pytest.raises(EmbeddingError, match="its model_id changed twice .* from B to A"):
        run(EmbedderChain([changing]).embed(["due date"]))
    assert changing.asked == 2
    assert run(EmbedderChain([Routed("B", "A"), HashingEmbedder()]).embed(["due date"]))[1] == "hashing-bow@256"
    late = Routed()
    del late.model_id                       # it knows its model only from its first reply, as in 2.0.6
    late.embed = lambda texts, kind: named(late, texts)
    assert run(EmbedderChain([late]).embed(["due date"])) == ([[1.0, 0.0]], "A")


def test_the_first_reply_of_an_embedder_that_learns_its_name_from_it_is_kept():
    class Late:
        asked = 0

        async def embed(self, texts, kind):
            self.asked += 1
            if self.asked > 1:
                raise TimeoutError()
            self.model_id = "A"
            return [[1.0, 0.0] for _ in texts]
    backup = Switch("A", 2)                                                 # under the same name, another vector
    assert run(EmbedderChain([Late(), backup]).embed(["odd"])) == ([[1.0, 0.0]], "A")


def test_an_embedder_whose_model_id_raises_until_it_has_answered():
    class Late(Routed):
        model_id = property(lambda self: self.served[-1], lambda self, name: None)     # IndexError before a reply
        served = ()

        async def embed(self, texts, kind):
            self.served = ("A",)
            return await super().embed(texts, kind)
    assert run(EmbedderChain([Late()]).embed(["due date"])) == ([[1.0, 0.0]], "A")


# ---- calibrate -----------------------------------------------------------------------------------------------

def test_a_duplicate_as_far_as_a_paraphrase_is_not_a_model_that_separates_them(cli, tmp_path, capsys):
    cli["table"] = {"a": [1.0, 0.0], "a.": [0.96, 0.28], "A": [0.96, 0.28], "b": [0.0, 1.0]}
    path = tmp_path / "pairs.toml"
    path.write_text('duplicates = [["a", "a."]]\nparaphrases = [["a", "A"]]\nunrelated = [["a", "b"]]\n')
    assert calibrate_main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "PROBLEM: duplicates reach 0.040 but paraphrases start at 0.040" in out
    assert "One of 0.040 or less loses no words" in out
    for given, code in (("0.04", 0), ("0.02", 0), ("0.041", 1), ("-0.01", 1), ("nan", 1)):   # what it says, it takes
        assert calibrate_main([str(path), f"--update-distance={given}"]) == code
        assert capsys.readouterr().out.count("PROBLEM") == code
    embedder, groups = by_distance(duplicates=[0.2], paraphrases=[0.0996, 0.3], unrelated=[0.8])   # 0.100 would not fit
    [problem] = run(calibrate(embedder, **groups)).problems
    said = float(problem.split("One of ")[1].split()[0])
    assert run(calibrate(embedder, **groups, update_distance=said)).problems == []
    assert calibrate_main([str(path), "--update-distance", "0"]) == 0       # no updates, and on purpose


def test_no_updates_at_all_does_not_excuse_a_duplicate_farther_than_another_fact():
    embedder, groups = by_distance(duplicates=[0.9], paraphrases=[0.1], unrelated=[0.8])
    assert run(calibrate(embedder, **groups, update_distance=0)).problems
    embedder, groups = by_distance(paraphrases=[0.1], unrelated=[0.8])
    assert run(calibrate(embedder, **groups, update_distance=0)).problems == []
    assert run(calibrate(embedder, **groups, update_distance=0.05)).problems      # this one cannot be checked


def test_no_threshold_is_advised_when_none_can_merge():
    embedder, groups = by_distance(duplicates=[0.2], paraphrases=[0.1, 0.8], unrelated=[0.3])
    problems = run(calibrate(embedder, **groups)).problems
    assert len(problems) == 2 and not any("or less" in p for p in problems)


def test_a_calibration_without_duplicates_is_still_good():
    embedder, groups = by_distance(paraphrases=[0.2], unrelated=[0.8])
    assert run(calibrate(embedder, **groups)).problems == []


def test_a_calibration_made_by_hand_without_paraphrases_has_a_report():
    assert "suggested merge_distance:  0.300" in Calibration("m", {}, None, 0.3).report()


# ---- a relative name that begins with "file:" ----------------------------------------------------------------

def test_a_relative_file_name_is_fixed_whatever_sqlite_makes_of_it(tmp_path, monkeypatch):
    for name in ("a b%", "c"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / "a b%")
    s = MemoryStore("file:m.db?mode=rwc", HashingEmbedder())
    monkeypatch.chdir(tmp_path)                                             # before it is ever opened, too

    async def go():
        async with s:
            await s.remember("one fact")
        monkeypatch.chdir(tmp_path / "c")
        async with s:
            assert (await s.stats())["active"] == 1
    run(go())
    assert len(os.listdir(tmp_path)) == 2 and not os.listdir(tmp_path / "c") and len(os.listdir(tmp_path / "a b%")) == 1


def test_a_name_that_needs_no_folder_is_taken_when_the_working_directory_is_gone(tmp_path, monkeypatch):
    (tmp_path / "gone").mkdir()
    monkeypatch.chdir(tmp_path / "gone")
    (tmp_path / "gone").rmdir()
    for name in (f"file:{tmp_path}/m.db", "file::memory:"):
        assert MemoryStore(name, HashingEmbedder()).path == name


def test_a_name_that_needs_the_folder_that_is_gone_does_not_open_a_file_elsewhere(tmp_path, monkeypatch):
    for name in ("gone", "other"):
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / "gone")
    (tmp_path / "gone").rmdir()
    s = MemoryStore("file:m.db?mode=rwc", HashingEmbedder())
    monkeypatch.chdir(tmp_path / "other")
    for _ in range(2):
        with pytest.raises(FileNotFoundError, match="was gone when the store was made"):
            run(s.remember("one fact"))
    assert not os.listdir(tmp_path / "other")


def test_only_the_database_thread_asks_sqlite_and_it_makes_no_file(tmp_path, monkeypatch):
    threads, connect = [], sqlite3.connect

    def seen(*args, **kw):
        threads.append(threading.current_thread().name)
        return connect(*args, **kw)
    monkeypatch.setattr(sqlite3, "connect", seen)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "file:no-such-folder").mkdir()
    store_module._reads_uris.cache_clear()
    s = MemoryStore("file:m.db", HashingEmbedder())
    assert threads == [] and len(list(tmp_path.rglob("*"))) == 1

    async def go():
        async with s:
            await s.remember("one fact")
    run(go())
    assert len(threads) == 2 and all(name.startswith("vector-memory") for name in threads)
    assert len(list(tmp_path.rglob("*"))) == 2                              # the folder, and the store's own file


def test_a_uri_is_fixed_only_when_it_names_a_relative_file(tmp_path, monkeypatch):
    folder = tmp_path / "a b%?#"
    folder.mkdir()
    monkeypatch.setattr(store_module, "_reads_uris", lambda: True)
    for name in ("file:/x/m.db", "file:///x/m.db?mode=ro", "file:%2Fx/m.db", "file::memory:?cache=shared", "file:",
                 "file:?mode=rwc", "file:shared?mode=memory&cache=shared", "file:m?vfs=memdb",
                 "file:m?mode=rwc&mode=memory", "file:%00", "file:%00x?mode=rwc"):
        assert store_module._fixed_file(name, str(folder)) == name
    assert store_module._fixed_file("file:m?mode=memory&mode=rwc", str(folder)).startswith("file:///")   # the last counts
    fixed = store_module._fixed_file("file:my%20m.db?mode=rwc#x", str(folder))
    assert fixed.endswith("/my%20m.db?mode=rwc#x")
    monkeypatch.chdir(tmp_path)
    sqlite3.connect(fixed, uri=True).close()
    assert os.listdir(folder) == ["my m.db"]


# ---- a reembed among texts that are mostly refused -----------------------------------------------------------

class Short(Fixed):
    """Refuses a text longer than 32 letters."""

    async def embed(self, texts, kind):
        if any(len(t) > 32 for t in texts):
            raise ValueError("too long")
        return [[1.0, 0.0] for _ in texts]


@pytest.mark.parametrize("batch", [1, 5, 64])
def test_a_short_text_among_long_ones_is_moved_whatever_is_drawn(tmp_path, batch):
    s = filled(tmp_path, 60)
    sql(s.path, "UPDATE memories SET text = text || ' ' || hex(zeroblob(30)) WHERE id != 41")
    random.seed(33)

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match="^59 of 60 memories were not moved to new: ids 1-40, 42-60. The last"):
                await s.reembed(Short({}, "new"), batch=batch)
            assert (await s.get(41))["model_id"] == "new"
    run(go())


def test_texts_under_the_stamp_already_that_were_not_tried_are_counted_too(tmp_path):
    s = filled(tmp_path, 20, model_id="new@3")

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match=r"^20 of 20 .* not known .* 12 of these texts were not tried"):
                await s.reembed(Refuses(up=0))
    run(go())


def test_the_same_text_is_not_tried_twice(tmp_path):
    s, new = filled(tmp_path, 20, model_id="new@3"), Refuses(up=0)
    sql(s.path, "UPDATE memories SET text = 'x' WHERE id < 15")

    async def go():
        async with s:
            with pytest.raises(EmbeddingError):
                await s.reembed(new)
    run(go())
    assert sorted(t for [t] in new.asked) == ["t15", "t16", "t17", "t18", "t19", "t20", "x"]


def test_a_reembed_that_stops_early_says_how_many_texts_it_did_not_try(tmp_path):
    s = filled(tmp_path, 40)

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match=r"none of the last 11 questions: 29 of these texts were not tried"):
                await s.reembed(Refuses(up=0), batch=1)
            with pytest.raises(EmbeddingError) as refused:                  # here every text left was tried
                await s.reembed(Refuses("t3"), batch=1)
            assert "not tried" not in str(refused.value)
    run(go())


# ---- two stores on one file ----------------------------------------------------------------------------------

@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_the_sizes_do_not_change_between_the_check_and_the_search(tmp_path, monkeypatch, journal):
    path, search = str(tmp_path / "m.db"), MemoryStore._other_spaces

    def moved_meanwhile(self, conn, *args):
        other = sqlite3.connect(path, timeout=0)
        try:
            other.execute("UPDATE memories SET dims = 4, vector = zeroblob(16)")
            other.commit()
        except sqlite3.OperationalError:   # it has to wait for the search
            pass
        other.close()
        return search(self, conn, *args)

    async def go():
        async with MemoryStore(path, Switch("m", 3)) as s:
            await s.remember("one fact")
            sql(path, f"PRAGMA journal_mode = {journal}")
            monkeypatch.setattr(MemoryStore, "_other_spaces", moved_meanwhile)
            assert [h.text for h in await s.recall("one fact")] == ["one fact"]
            assert (await s.get(1))["hits"] == 1
    run(go())


class PutsBack(Fixed):
    """While it is asked for "t2", another store writes "t1" back with the old model."""
    times = 1

    async def embed(self, texts, kind):
        if self.times and "t2" in texts:
            self.times -= 1
            sql(self.path, "UPDATE memories SET text = 'merged', model_id = 'old@2' WHERE id = 1")
        return [[1.0, 0.0] for _ in texts]


def test_a_memory_put_back_in_the_old_space_during_a_reembed_is_moved_again(tmp_path):
    s, new = filled(tmp_path, 3), PutsBack({}, "new")
    new.path = s.path

    async def go():
        async with s:
            assert await s.reembed(new, batch=1) == 3
            assert (await s.stats())["by_model"] == {"new": 3}
    run(go())


def test_a_reembed_does_not_run_after_another_store_for_ever(tmp_path, monkeypatch):
    s, write = filled(tmp_path, 2), MemoryStore._active

    def put_back(conn):
        conn.execute("UPDATE memories SET model_id = 'old@2' WHERE id = 1")
        conn.commit()
        return write(conn)
    monkeypatch.setattr(MemoryStore, "_active", staticmethod(put_back))

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match="1 of 2 memories were not moved to new@3: ids 1. .*another store"):
                await asyncio.wait_for(s.reembed(Refuses()), 5)
    run(go())
