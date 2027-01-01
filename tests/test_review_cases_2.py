"""The cases of the second review: opening, closing and cancelling at any moment, what the store knows after an
error, and a calibration that measures what the store will measure."""
import asyncio
import contextlib
import gc
import io
import logging
import random
import sqlite3
import sys
import threading
import time
from types import MappingProxyType

import numpy as np
import pytest

import test_review_cases
from test_review_cases import PAIRS, PAIRS_TABLE, Switch
from test_store import TABLE, Fixed, merger, run, store

from vector_memory import (ADD, MERGE, UPDATE, EmbedderChain, EmbeddingError, HashingEmbedder, MemoryStore,
                           StoreClosed, calibrate)
from vector_memory.calibrate import Calibration
from vector_memory.calibrate import main as calibrate_main
from vector_memory.embedders import DOCUMENT

cli = test_review_cases.cli   # the fixture


class Gate:
    """Stops the database thread at a chosen point, until the test lets it go on."""

    def __init__(self):
        self.reached, self.go = threading.Event(), threading.Event()

    def wait(self):
        self.reached.set()
        assert self.go.wait(10)

    async def is_reached(self):
        assert await asyncio.to_thread(self.reached.wait, 10)


@pytest.fixture
def threads():
    """The database threads alive now, among those born in this test."""
    before = set(threading.enumerate())
    return lambda: [t for t in threading.enumerate() if t.name.startswith("vector-memory") and t not in before]


@pytest.fixture
def connections(monkeypatch):
    """Every connection a store opens, and whether it was closed."""
    opened, connect = [], sqlite3.connect

    class Tracked(sqlite3.Connection):
        closed = False

        def close(self):
            super().close()
            self.closed = True

    def tracked(path):
        opened.append(connect(path, factory=Tracked))
        return opened[-1]
    monkeypatch.setattr(sqlite3, "connect", tracked)
    return opened


def sql(path, *statements):
    conn = sqlite3.connect(path)
    for statement in statements:
        conn.execute(*statement) if isinstance(statement, tuple) else conn.execute(statement)
    conn.commit()
    conn.close()


def add_by_hand(path, text, model_id, vector):
    sql(path, ("INSERT INTO memories (text, model_id, dims, vector, confidence, created, updated) "
               "VALUES (?, ?, ?, ?, 0.5, 0, 0)",
               (text, model_id, len(vector), np.array(vector, dtype=np.float32).tobytes())))


# ---- open and closed, never in between ------------------------------------------------------------------------

def test_an_open_that_crosses_a_close_leaves_a_working_store(tmp_path):
    release = threading.Event()
    others = [threading.Thread(target=release.wait) for _ in range(4)]   # they take the old thread's identity

    async def go():
        s = store(tmp_path)
        await s.remember("base")
        shutdown = s._pool.shutdown

        def shutdown_and_replace(wait=True):
            shutdown(wait=wait)
            if wait:
                time.sleep(0.02)   # the old thread is really gone
                for t in others:
                    t.start()
        s._pool.shutdown = shutdown_and_replace
        closing, opening = asyncio.create_task(s.close()), asyncio.create_task(s.open())   # both start in one turn
        await asyncio.gather(closing, opening)
        assert (await s.stats())["active"] == 1
        assert (await s.remember("other")).op == ADD
        await s.close()
    try:
        run(go())
    finally:
        release.set()
        for t in others:
            t.join()


def test_a_close_during_the_first_open_closes_the_store(tmp_path, threads):
    s, gate = store(tmp_path), Gate()
    original = s._connect

    def slow():
        gate.wait()
        return original()
    s._connect = slow

    async def go():
        opening = asyncio.create_task(s.open())
        await gate.is_reached()
        closing = asyncio.create_task(s.close())
        await asyncio.sleep(0)
        threading.Timer(0.05, gate.go.set).start()
        await asyncio.gather(opening, closing)
        assert threads() == []
        assert (await s.stats())["active"] == 0         # and it opens again
        await s.close()
    run(go())


def test_reads_that_cross_a_close_finish_or_get_store_closed(tmp_path):
    async def go():
        s = store(tmp_path)
        await s.remember("base")
        for turns in range(12):
            await s.open()
            reads = [asyncio.create_task(c) for c in (s.recall("base"), s.get(1), s.stats(), s.history(1))]
            for _ in range(turns):
                await asyncio.sleep(0)
            await s.close()
            for result in await asyncio.gather(*reads, return_exceptions=True):
                assert not isinstance(result, Exception) or isinstance(result, StoreClosed), repr(result)
        await s.close()
    run(go())


def test_a_cancelled_write_that_had_started_survives_a_close(tmp_path):
    gate = Gate()

    def clock():   # the store asks the time in the middle of its write
        gate.wait()
        return 0.0

    async def go():
        s = store(tmp_path, clock=clock)
        writing = asyncio.create_task(s.remember("base"))
        await gate.is_reached()
        writing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writing
        closing = asyncio.create_task(s.close())
        await asyncio.sleep(0.01)
        gate.go.set()
        await closing
        assert (await s.stats())["active"] == 1
        await s.close()
    run(go())


def test_a_cancelled_close_leaves_the_store_closed_and_the_next_call_opens_it(tmp_path, threads):
    gate = Gate()

    def clock():
        gate.wait()
        return 0.0

    async def go():
        s = store(tmp_path, clock=clock)
        writing = asyncio.create_task(s.remember("base"))
        await gate.is_reached()
        writing.cancel()
        await asyncio.gather(writing, return_exceptions=True)
        closing = asyncio.create_task(s.close())       # the lock is free: it waits for the thread
        await asyncio.sleep(0.01)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        stats = asyncio.create_task(s.stats())         # opens again, after the old connection is done
        await asyncio.sleep(0.01)
        gate.go.set()
        assert (await stats)["active"] == 1
        await s.close()
        assert threads() == []
    run(go())


def test_a_cancelled_open_does_not_forget_the_sizes(tmp_path):
    path = str(tmp_path / "m.db")

    async def go():
        async with MemoryStore(path, Switch("small@native", 4)) as s:
            await s.remember("first fact")
        s, gate = MemoryStore(path, Switch("small@native", 3)), Gate()
        original = s._load_dims

        def slow(*args, **kw):
            gate.wait()
            return original(*args, **kw)
        s._load_dims = slow
        opening = asyncio.create_task(s.open())
        await gate.is_reached()
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
        gate.go.set()
        with pytest.raises(EmbeddingError, match="whose vectors here have 4"):
            await s.remember("second fact")
        await s.close()
    run(go())


def test_a_failed_open_can_be_tried_again(tmp_path, threads):
    async def go():
        s = MemoryStore(str(tmp_path / "later" / "m.db"), Fixed(TABLE))
        for _ in range(2):
            with pytest.raises(sqlite3.OperationalError):
                await s.open()
        (tmp_path / "later").mkdir()
        assert (await s.remember("base")).op == ADD
        await s.close()
        assert threads() == []
    run(go())


def test_a_cancelled_open_that_fails_later_is_silent(tmp_path):
    s, gate, logged = MemoryStore(str(tmp_path / "missing" / "m.db"), Fixed(TABLE)), Gate(), []
    original = s._connect

    def slow():
        gate.wait()
        return original()
    s._connect = slow

    async def go():
        asyncio.get_running_loop().set_exception_handler(lambda loop, context: logged.append(context["message"]))
        opening = asyncio.create_task(s.open())
        await gate.is_reached()
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
        gate.go.set()
        await s.close()           # waits for the thread
        await asyncio.sleep(0)
        gc.collect()
    run(go())
    gc.collect()
    assert logged == []


def test_opens_cancelled_one_after_the_other_use_one_thread_and_leave_nothing(tmp_path, threads, connections):
    s, gate = store(tmp_path), Gate()
    original = s._connect

    def slow():
        gate.wait()
        return original()
    s._connect = slow

    async def go():
        try:
            for _ in range(20):
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(s.stats(), 0.002)
            assert len(threads()) == 1
            closing = asyncio.create_task(s.close())
            await asyncio.sleep(0.02)
            assert not closing.done()                   # it waits for the connection that nobody wants any more
        finally:
            gate.go.set()
            await s.close()
        await closing
        assert threads() == [] and [c.closed for c in connections] == [True]
        assert (await s.stats())["active"] == 0
        await s.close()
    run(go())


def test_an_open_that_fails_closes_its_connection(tmp_path, connections):
    (tmp_path / "m.db").write_bytes(b"not a database, whatever its name says" * 40)
    s = store(tmp_path)
    with pytest.raises(sqlite3.DatabaseError):
        run(s.open())
    run(s.close())
    assert [c.closed for c in connections] == [True]


def test_an_error_while_closing_is_raised(tmp_path):
    class Failing:
        def __init__(self, conn):
            self.conn = conn

        def close(self):
            self.conn.close()
            raise sqlite3.OperationalError("cannot close")

    async def go():
        s = await store(tmp_path).open()
        s._conn = Failing(s._conn)
        with pytest.raises(sqlite3.OperationalError, match="cannot close"):
            await s.close()
        assert (await s.stats())["active"] == 0         # closed all the same, and it opens again
        await s.close()
    run(go())


def test_two_closes_at_once_in_a_second_event_loop(tmp_path):
    s = store(tmp_path)

    async def together(*calls):
        await asyncio.gather(*(call() for call in calls))
    run(together(lambda: s.remember("base"), lambda: s.remember("other")))      # the lock belongs to this loop now
    run(together(s.close, s.close))


def test_the_same_store_works_in_a_second_event_loop(tmp_path):
    s = store(tmp_path, update_distance=0.01, merge_distance=0.02)

    async def together(*texts):
        return await asyncio.gather(*(s.remember(t) for t in texts))
    assert [d.op for d in run(together("base", "near"))] == [ADD, ADD]          # they wait for each other
    assert [d.op for d in run(together("similar", "other", "base"))] == [ADD, ADD, UPDATE]
    run(s.close())
    assert run(s.stats())["active"] == 4
    run(s.close())


def test_calls_cancelled_and_closed_at_random_only_ever_see_store_closed(tmp_path, threads):
    rng = random.Random(204)

    async def go():
        s = MemoryStore(str(tmp_path / "m.db"), HashingEmbedder(), merger=merger)
        calls = [lambda: s.remember(f"fact {rng.randrange(50)}"), lambda: s.recall("fact 1"), s.stats, s.open, s.close,
                 lambda: s.reembed(HashingEmbedder())]
        for _ in range(60):
            tasks = [asyncio.create_task(rng.choice(calls)()) for _ in range(6)]
            for t in tasks:
                for _ in range(rng.randrange(4)):
                    await asyncio.sleep(0)
                if rng.random() < 0.3:
                    t.cancel()
            for result in await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 20):
                assert not isinstance(result, BaseException) or isinstance(
                    result, (StoreClosed, asyncio.CancelledError)), repr(result)
        await s.close()
        assert threads() == []
    run(go())


class Slow(Fixed):
    """An embedder, or a reranker, that stops once where the test tells it to."""

    def __init__(self, stop=False):
        super().__init__(TABLE)
        self.stop, self.reached, self.go = stop, asyncio.Event(), asyncio.Event()

    async def _wait(self):
        if self.stop:
            self.stop = False       # the next call goes through
            self.reached.set()
            await self.go.wait()

    async def embed(self, texts, kind):
        await self._wait()
        return await super().embed(texts, kind)

    async def rerank(self, query, documents):
        await self._wait()
        return [1.0] * len(documents)


@pytest.mark.parametrize("reopened", [True, False])
@pytest.mark.parametrize("call", ["remember", "recall", "rerank"])
def test_a_call_that_began_before_a_close_does_not_go_on_in_the_store_opened_after_it(tmp_path, call, reopened):
    async def go():
        slow, reranker = Slow(), Slow(stop=True)
        s = store(tmp_path, slow)
        first = await s.remember("base")
        slow.stop = call != "rerank"
        old = asyncio.create_task(s.remember("other") if call == "remember" else
                                  s.recall("base", reranker=reranker if call == "rerank" else None))
        waiting = reranker if call == "rerank" else slow
        await waiting.reached.wait()
        await s.close()
        if reopened:
            await s.open()
        waiting.go.set()
        with pytest.raises(StoreClosed):
            await old
        assert ((await s.get(first.memory_id))["hits"], (await s.stats())["active"]) == (0, 1)
        await s.close()
    run(go())


@pytest.mark.parametrize("call", ["forget", "reembed"])
def test_a_write_that_waits_for_the_lock_behind_a_close_and_an_open_does_not_go_on(tmp_path, call):
    """The close and the open are in the queue before the write: they came while the store was still opening."""
    async def go():
        s = store(tmp_path)
        async with s:
            await s.remember("base")
        gate, connect = Gate(), s._connect

        def slowly():
            if not gate.reached.is_set():
                gate.wait()
            return connect()
        s._connect = slowly
        seen = []

        async def open_and_write():
            await s.open()
            seen.append(s._conn)
            await (s.forget(1) if call == "forget" else s.reembed(Fixed({"base": [1.0, 0.0]}, model_id="new@2")))
        write = asyncio.create_task(open_and_write())
        await gate.is_reached()
        queue = [asyncio.create_task(s.close()), asyncio.create_task(s.open())]
        await asyncio.sleep(0)
        gate.go.set()
        with pytest.raises(StoreClosed, match="while this call was waiting"):
            await write
        await asyncio.gather(*queue)
        assert None not in (seen[0], s._conn) and s._conn is not seen[0]
        row = await s.get(1)
        assert (row["status"], row["model_id"]) == ("active", "fixed@3")
        await s.close()
    run(go())


class OwnChain(EmbedderChain):
    """A chain of the user's own (a cache, a router) that does not look at `known`."""
    asked = 0

    async def embed_from(self, texts, kind=DOCUMENT, known=None):
        self.asked += 1
        return await self.embedders[0].embed(texts, kind), self.primary, 0


@pytest.mark.parametrize("call", ["remember", "merge"])
def test_the_store_refuses_a_size_that_a_chain_of_the_users_own_lets_through(tmp_path, call):
    async def merger(old, new):
        return "small"

    async def go():
        chain = OwnChain([Fixed({**TABLE, "small": [1.0, 0.0]})])
        async with MemoryStore(str(tmp_path / "m.db"), chain, update_distance=0.0, merge_distance=1.5,
                               merger=merger) as s:
            await s.remember("base")
            with pytest.raises(EmbeddingError, match="numbers under the stamp fixed@3, whose vectors here have 3"):
                await s.remember("small" if call == "remember" else "other")
            row = await s.get(1)
            assert (row["text"], await s.history(1), (await s.stats())["by_model"]) == ("base", [], {"fixed@3": 1})
    run(go())


def test_a_memory_costs_one_question_to_the_embedders(tmp_path):
    async def go():
        chain = OwnChain([Fixed(TABLE)])
        async with MemoryStore(str(tmp_path / "m.db"), chain) as s:
            await s.remember("base")
            await s.remember("other")
        return chain.asked
    assert run(go()) == 2


def test_a_score_too_long_for_a_float_is_a_value_error(tmp_path):
    class Long:
        async def rerank(self, query, documents):
            return [10**1000] * len(documents)

    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            with pytest.raises(ValueError, match="not finite"):
                await s.recall("base", reranker=Long())
            assert (await s.get(1))["hits"] == 0
    run(go())


# ---- after an error, the store knows what the file says -------------------------------------------------------

def test_a_failed_merge_leaves_nothing_for_the_next_write_to_commit(tmp_path):
    async def go():
        async with store(tmp_path, merger=merger) as s:
            await s.remember("base")
            sql(s.path, "CREATE TRIGGER full BEFORE UPDATE OF text ON memories BEGIN SELECT RAISE(ABORT, 'full'); END")
            with pytest.raises(sqlite3.Error, match="full"):
                await s.remember("similar")
            sql(s.path, "DROP TRIGGER full")
            await s.remember("other")
            assert await s.history(1) == [] and (await s.get(1))["text"] == "base"
    run(go())


def test_a_failed_forget_leaves_nothing_for_the_next_write_to_commit(tmp_path):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            sql(s.path, "CREATE TRIGGER full BEFORE UPDATE OF status ON memories "
                        "BEGIN SELECT RAISE(ABORT, 'full'); END")
            with pytest.raises(sqlite3.Error, match="full"):
                await s.forget(1)
            sql(s.path, "DROP TRIGGER full")
            await s.remember("other")
            assert await s.history(1) == [] and (await s.get(1))["status"] == "active"
    run(go())


def test_an_error_that_is_not_sqlites_halfway_through_a_write_is_rolled_back_too(tmp_path):
    times = iter([0.0, 0.0, OSError("no clock"), 0.0])   # one for the first text, two for the forget

    def clock():
        now = next(times)
        if isinstance(now, Exception):
            raise now
        return now

    async def go():
        async with store(tmp_path, clock=clock) as s:
            await s.remember("base")
            with pytest.raises(OSError, match="no clock"):
                await s.forget(1)
            await s.remember("other")
            assert await s.history(1) == []
    run(go())


def test_a_failed_write_does_not_bind_its_stamp_to_a_size(tmp_path):
    times = iter([OSError("no clock"), 0.0])

    def clock():   # asked before the first statement: the write fails with nothing begun
        now = next(times)
        if isinstance(now, Exception):
            raise now
        return now

    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("small@native", 3), clock=clock) as s:
            with pytest.raises(OSError, match="no clock"):
                await s.remember("first fact")
            s.chain = EmbedderChain([Switch("small@native", 4)])
            assert (await s.remember("first fact")).op == ADD
    run(go())


def test_a_stamp_whose_memories_are_all_forgotten_may_take_another_size(tmp_path):
    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("small@native", 3)) as s:
            await s.remember("first fact")
            await s.forget(1)
            s.chain = EmbedderChain([Switch("small@native", 4)])
            assert (await s.remember("first fact")).op == ADD
    run(go())


def test_a_stamp_emptied_by_a_merge_may_take_another_size(tmp_path):
    primary = Fixed(TABLE, model_id="small@native")

    async def merge_while_the_primary_goes_down(old, new):
        primary.table = {}
        return "merged"

    async def go():
        chain = EmbedderChain([primary, HashingEmbedder(8)])
        async with store(tmp_path, chain, merger=merge_while_the_primary_goes_down) as s:
            await s.remember("base")
            assert (await s.remember("similar")).model_id == "hashing-bow@8"   # the only small@native memory moved
            s.chain = EmbedderChain([Switch("small@native", 4)])
            assert (await s.remember("a new fact")).model_id == "small@native"
    run(go())


def test_a_merged_text_of_another_size_is_refused(tmp_path):
    embedder = Switch("small@native", 3)

    async def merge_while_the_size_changes(old, new):
        embedder.dims = 4
        return "merged"

    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), embedder, update_distance=0.0, merge_distance=0.5,
                               merger=merge_while_the_size_changes) as s:
            await s.remember("first fact")
            with pytest.raises(EmbeddingError, match="whose vectors here have 3"):
                await s.remember("other fact")
            assert (await s.get(1))["text"] == "first fact" and (await s.stats())["by_model"] == {"small@native": 1}
    run(go())


@pytest.mark.parametrize("backup", [True, False])
def test_two_first_memories_of_two_sizes_at_once_the_second_goes_to_the_next_embedder(tmp_path, backup):
    class Changing:
        """Its size depends on the text, and the first answer waits for the second call."""
        model_id, calls = "changing", 0

        async def embed(self, texts, kind):
            self.calls += 1
            while self.calls < 2:
                await asyncio.sleep(0)
            return [[1.0, 0.0] if t == "late" else [1.0, 0.0, 0.0] for t in texts]

    async def go():
        chain = EmbedderChain([Changing()] + ([Switch("backup", 4)] if backup else []))
        async with MemoryStore(str(tmp_path / "m.db"), chain) as s:
            results = await asyncio.gather(s.remember("late"), s.remember("early"), return_exceptions=True)
            read = "SELECT model_id, dims FROM memories"
            return results, dict(await s._db(lambda conn: conn.execute(read).fetchall()))
    (late, early), spaces = run(go())
    assert (early.op, early.model_id) == (ADD, "changing")
    if backup:
        assert (late.op, late.model_id) == (ADD, "backup") and spaces == {"changing": 3, "backup": 4}
    else:
        assert isinstance(late, EmbeddingError) and "whose vectors here have 3" in str(late)
        assert spaces == {"changing": 3}


def test_after_a_reembed_its_stamp_is_free_again(tmp_path):
    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("old@1", 4)) as s:
            await s.remember("first fact")
            await s.reembed(Switch("new@1", 3))
            await s.forget(1)
            s.chain = EmbedderChain([Switch("new@1", 5)])
            assert (await s.remember("first fact")).op == ADD
    run(go())


def test_two_sizes_under_one_stamp_are_reported_once_when_the_file_is_opened(tmp_path, caplog):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
        for size in (3, 4):
            add_by_hand(s.path, str(size), "old@native", [1.0] + [0.0] * (size - 1))
        async with s:
            for _ in range(3):
                await s.recall("base")
    with caplog.at_level(logging.WARNING, logger="vector_memory"):
        run(go())
    assert len([r for r in caplog.records if "only the most common is used" in r.getMessage()]) == 1


def test_after_a_reembed_that_failed_halfway_the_sizes_in_the_file_count(tmp_path):
    class Fails(Switch):
        async def embed(self, texts, kind):
            vectors = await super().embed(texts, kind)
            self.up = False                               # one batch, then down
            return vectors

    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("old@1", 4)) as s:
            await s.remember("one fact")
            await s.remember("other fact")
            with pytest.raises(EmbeddingError):
                await s.reembed(Fails("new@1", 3), batch=1)
            s.chain = EmbedderChain([Switch("new@1", 5)])
            with pytest.raises(EmbeddingError, match="whose vectors here have 3"):
                await s.remember("a third fact")
    run(go())


def test_recall_works_during_a_reembed_that_changes_a_stamps_size(tmp_path):
    gate = {}

    class Slow(Switch):
        batches = 0

        async def embed(self, texts, kind):
            self.batches += 1
            if self.batches == 3:                         # the first asks the size, the second moves one memory
                gate["reached"].set()
                await gate["go on"].wait()
            return await super().embed(texts, kind)

    async def go():
        reached, go_on = gate["reached"], gate["go on"] = asyncio.Event(), asyncio.Event()
        async with MemoryStore(str(tmp_path / "m.db"), Switch("small@native", 3)) as s:
            for text in ("one fact", "other fact", "a third"):
                await s.remember(text)
            before = (await s.stats())["active"]
            moving = asyncio.create_task(s.reembed(Slow("small@native", 4), batch=1))
            await reached.wait()
            try:
                # the embedder of before still finds the ones to move, and is not passed over for the fallback
                s.chain = EmbedderChain([Switch("small@native", 3), HashingEmbedder(8)])
                assert len(await s.recall("one fact")) == before - 1
                s.chain = EmbedderChain([Switch("small@native", 5)])
                with pytest.raises(EmbeddingError, match="have 4 or 3"):
                    await s.recall("one fact")
                s.chain = EmbedderChain([Switch("small@native", 4)])
                assert len(await s.recall("one fact")) == 1   # the one already moved
            finally:
                go_on.set()
            await moving
            assert len(await s.recall("one fact")) == before
    run(go())


class Stops(Switch):
    """Its call number `at` waits until the test lets it go on."""

    def __init__(self, model_id, dims, at):
        super().__init__(model_id, dims)
        self.at, self.reached, self.go_on = at, asyncio.Event(), asyncio.Event()

    async def embed(self, texts, kind):
        self.at -= 1
        if self.at == 0:
            self.reached.set()
            await self.go_on.wait()
        return await super().embed(texts, kind)


@contextlib.asynccontextmanager
async def during_a_reembed(s, embedder):
    """The body runs while the reembed is stopped; then, even after a failure, the reembed ends."""
    moving = asyncio.create_task(s.reembed(embedder, batch=1))
    await embedder.reached.wait()
    try:
        yield
    finally:
        embedder.go_on.set()
        await moving


@pytest.mark.parametrize("stamp, at", [("small@native", 1), ("small@native", 2), ("old@1", 1)])
def test_recall_with_the_new_embedder_works_before_the_first_memory_moves(tmp_path, stamp, at):
    async def go():   # the first call asks the size or is the first batch, the second is the first batch
        async with MemoryStore(str(tmp_path / "m.db"), Switch(stamp, 3)) as s:
            await s.remember("one fact")
            add_by_hand(s.path, "by hand", "small@native", [0.0, 0.0, 1.0])
            new = Stops("small@native", 4, at)
            async with during_a_reembed(s, new):
                s.chain = EmbedderChain([Switch("small@native", 4)])
                assert await s.recall("one fact") == []
                s.chain = EmbedderChain([Switch("small@native", 3)])
                assert len(await s.recall("one fact")) == (2 if stamp == "small@native" else 1)
            s.chain = EmbedderChain([Switch("small@native", 4)])
            assert len(await s.recall("one fact")) == 2
    run(go())


def test_recall_with_the_old_embedder_works_during_a_reembed_run_again(tmp_path):
    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("small@native", 3)) as s:
            for text in ("one fact", "other fact"):
                await s.remember(text)
            for n in range(3):                         # what a reembed that failed halfway left: most are done
                add_by_hand(s.path, f"moved {n}", "small@native", [1.0, 0.0, 0.0, 0.0])
            new = Stops("small@native", 4, 3)          # the size, one memory, and there it stops
            async with during_a_reembed(s, new):
                assert len(await s.recall("one fact")) == 1
            assert (await s.stats())["by_model"] == {"small@native": 5}
    run(go())


def test_during_a_reembed_every_size_the_stamp_had_finds_its_memories(tmp_path):
    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("small@native", 3)) as s:
            for text in ("one fact", "other fact"):
                await s.remember(text)
            add_by_hand(s.path, "by hand", "small@native", [1.0, 0.0, 0.0, 0.0, 0.0])
            async with during_a_reembed(s, Stops("small@native", 4, 3)):     # the size, one memory, and there it stops
                for size, found in ((3, ["other fact"]), (5, ["by hand"]), (4, ["one fact"])):
                    s.chain = EmbedderChain([Switch("small@native", size)])
                    assert [h.text for h in await s.recall("one fact")] == found
    run(go())


def test_during_a_reembed_a_new_memory_has_to_have_the_new_size(tmp_path):
    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("small@native", 3)) as s:
            for text in ("one fact", "other fact"):
                await s.remember(text)
            new = Stops("small@native", 4, 3)
            async with during_a_reembed(s, new):
                s.chain = EmbedderChain([Switch("small@native", 3), HashingEmbedder(8)])
                writing = asyncio.create_task(s.remember("a third fact"))
                await asyncio.sleep(0.05)              # it has its vector, and waits for the reembed
            assert (await writing).model_id == "hashing-bow@8"
    run(go())


def test_until_the_new_size_is_known_a_write_that_has_it_is_refused_at_once(tmp_path):
    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("small@native", 3)) as s:
            for text in ("one fact", "other fact"):
                await s.remember(text)
            async with during_a_reembed(s, Stops("small@native", 4, 1)):
                s.chain = EmbedderChain([Switch("small@native", 4)])
                with pytest.raises(EmbeddingError, match="whose vectors here have 3"):
                    await asyncio.wait_for(s.remember("one fact"), 1)      # it does not wait for the reembed
            assert (await s.stats())["by_model"] == {"small@native": 2}
    run(go())


def test_during_a_reembed_that_keeps_the_size_there_is_one_size(tmp_path):
    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("old@1", 3)) as s:
            await s.remember("one fact")
            await s.remember("other fact")
            add_by_hand(s.path, "by hand", "new@1", [1.0, 0.0, 0.0])
            new = Stops("new@1", 3, 2)
            async with during_a_reembed(s, new):
                assert (await s._known_dims(reading=True))["new@1"] == 3
    run(go())


def test_the_sizes_are_read_from_an_index_that_an_older_file_gets_when_it_is_opened(tmp_path):
    from vector_memory.store import _SIZES

    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
        sql(s.path, "DROP INDEX memories_sizes")         # a file as 2.0.3 left it
        await s.open()
        [[*_, plan]] = await s._db(lambda conn: conn.execute("EXPLAIN QUERY PLAN " + _SIZES).fetchall())
        assert "COVERING INDEX memories_sizes" in plan
        await s.close()
    run(go())


def test_a_file_that_cannot_be_written_still_opens(tmp_path, monkeypatch):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
        sql(s.path, "DROP INDEX memories_sizes")
        connect = sqlite3.connect
        monkeypatch.setattr(sqlite3, "connect", lambda path: connect(f"file:{path}?mode=ro", uri=True))
        assert (await s.stats())["active"] == 1 and (await s.get(1))["text"] == "base"
        assert await s.history(1) == []
        await s.close()
    run(go())


def test_a_file_another_program_is_writing_opens_at_once(tmp_path):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
        sql(s.path, "DROP INDEX memories_sizes")
        other = sqlite3.connect(s.path)
        other.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        assert (await s.stats())["active"] == 1
        assert time.monotonic() - started < 2            # it does not wait five seconds for the index
        other.rollback()
        other.close()
        assert (await s.remember("other")).op == ADD
        await s.close()
    run(go())


def test_a_write_waits_for_another_program_that_is_writing(tmp_path):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            other = sqlite3.connect(s.path)
            other.execute("BEGIN IMMEDIATE")
            writing = asyncio.create_task(s.remember("other"))
            await asyncio.sleep(0.1)
            other.rollback()
            other.close()
            assert (await writing).op == ADD
    run(go())


# ---- reading --------------------------------------------------------------------------------------------------

class During:
    """A reranker that keeps the order, and lets something happen while it works."""

    def __init__(self, action):
        self.action = action

    async def rerank(self, query, documents):
        await self.action()
        return [-float(i) for i in range(len(documents))]


def test_a_memory_forgotten_during_the_rerank_is_left_out(tmp_path):
    async def go():
        async with store(tmp_path, update_distance=0.01, merge_distance=0.02) as s:
            for text in ("base", "near", "other"):
                await s.remember(text)
            hits = await s.recall("base", k=2, reranker=During(lambda: s.forget(1)))
            assert [h.text for h in hits] == ["near", "other"]     # the next one takes its place
            assert (await s.get(1))["hits"] == 0
    run(go())


def test_a_memory_merged_during_the_rerank_comes_back_as_it_is_now(tmp_path):
    async def go():
        async with store(tmp_path, merger=merger) as s:
            await s.remember("base")
            [hit] = await s.recall("base", reranker=During(lambda: s.remember("similar")))
            assert (hit.id, hit.text) == (1, "merged") and hit.distance == pytest.approx(0.05, abs=1e-3)
    run(go())


def test_a_memory_reinforced_and_merged_during_the_rerank_comes_back_with_its_confidence(tmp_path):
    async def go():
        async with store(tmp_path, merger=merger) as s:
            await s.remember("base")

            async def both():
                await s.remember("base again")
                await s.remember("similar")
            [hit] = await s.recall("base", reranker=During(both))
            assert hit.text == "merged" and hit.confidence == (await s.get(1))["confidence"] > 0.5
    run(go())


def test_a_memory_merged_into_another_space_during_the_rerank_is_left_out(tmp_path):
    primary, backup = Fixed(TABLE), Fixed(TABLE, model_id="backup@3")      # same size, another model

    async def merge_while_the_primary_goes_down(old, new):
        primary.table = {}
        return "merged"

    async def go():
        async with store(tmp_path, EmbedderChain([primary, backup]), merger=merge_while_the_primary_goes_down) as s:
            await s.remember("base")
            assert await s.recall("base", reranker=During(lambda: s.remember("similar"))) == []
            assert (await s.get(1))["model_id"] == "backup@3"
    run(go())


def test_a_memory_moved_by_a_reembed_during_the_rerank_still_comes_back(tmp_path):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            [hit] = await s.recall("base", reranker=During(lambda: s.reembed(HashingEmbedder(8))))
            assert hit.text == "base"
    run(go())


def test_a_reranker_with_a_length_of_zero_is_used(tmp_path):
    class Empty:
        def __len__(self):
            return 0

        async def rerank(self, query, documents):
            return [float(i) for i in range(len(documents))]

    async def go():
        async with store(tmp_path, update_distance=0.01, merge_distance=0.02) as s:
            for text in ("base", "near", "other"):
                await s.remember(text)
            [hit] = await s.recall("base", k=1, reranker=Empty())
            assert hit.text == "other" and hit.score == 2.0      # it saw three candidates, and chose the last
    run(go())


def test_a_false_reranker_is_no_reranker(tmp_path):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            [hit] = await s.recall("base", reranker=False)       # what `flag and Reranker()` gives
            assert hit.text == "base" and hit.score is None and (await s.get(1))["hits"] == 1
    run(go())


def test_candidates_below_k_are_raised_to_k_as_the_docstring_says(tmp_path):
    async def go():
        async with store(tmp_path, update_distance=0.01, merge_distance=0.02) as s:
            for text in ("base", "near", "other"):
                await s.remember(text)
            assert len(await s.recall("base", k=3, reranker=During(s.stats), candidates=1)) == 3
    run(go())
    assert "never fewer than `k`" in " ".join(MemoryStore.recall.__doc__.split())


@pytest.mark.parametrize("huge", [2 ** 63, -2 ** 63 - 1, 10 ** 30])
def test_an_id_beyond_64_bits_is_an_unknown_id(tmp_path, huge):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            with pytest.raises(KeyError):
                await s.get(huge)
            with pytest.raises(KeyError):
                await s.forget(huge)
            assert await s.history(huge) == []
    run(go())


def test_the_warning_about_other_spaces_counts_both_sizes_of_a_stamp(tmp_path, caplog):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            add_by_hand(s.path, "three", "old@native", [1.0, 0.0, 0.0])
            add_by_hand(s.path, "four", "old@native", [1.0, 0.0, 0.0, 0.0])
            with caplog.at_level(logging.WARNING, logger="vector_memory"):
                await s.recall("base")
    run(go())
    [record] = [r for r in caplog.records if "are in other spaces" in r.getMessage()]
    assert record.args[1] == {"old@native (3 numbers)": 1, "old@native (4 numbers)": 1}


def test_two_spaces_never_have_the_same_name(tmp_path, caplog):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            add_by_hand(s.path, "three", "old", [1.0, 0.0, 0.0])
            add_by_hand(s.path, "four", "old", [1.0, 0.0, 0.0, 0.0])
            add_by_hand(s.path, "a stamp like a name", "old (3 numbers)", [1.0, 0.0])
            add_by_hand(s.path, "another size of our own stamp", "fixed@3", [1.0, 0.0])
            with caplog.at_level(logging.WARNING, logger="vector_memory"):
                await s.recall("base")
            return await s.stats()
    stats = run(go())
    others = {"old (3 numbers)": 1, "old (3 numbers)'": 1, "old (4 numbers)": 1, "fixed@3 (2 numbers)": 1}
    assert stats["active"] == 5 and stats["by_model"] == {**others, "fixed@3 (3 numbers)": 1}
    [record] = [r for r in caplog.records if "are in other spaces" in r.getMessage()]
    assert record.args[1] == others


def test_the_warning_names_the_other_size_of_a_stamp_that_has_no_memory_of_ours_yet(tmp_path):
    async def go():
        async with store(tmp_path) as s:
            add_by_hand(s.path, "two", "fixed@3", [1.0, 0.0])
            add_by_hand(s.path, "a stamp like a name", "fixed@3 (2 numbers)", [1.0, 0.0])
            return await s._db(s._other_spaces, "fixed@3", 3)
    assert run(go()) == {"fixed@3 (2 numbers)": 1, "fixed@3 (2 numbers)'": 1}


@pytest.mark.parametrize("bad", [10**1000, -10**1000, float("nan"), float("inf"), float("-inf"), True, "1", None],
                         ids=lambda v: repr(v)[:8])
def test_a_confidence_that_is_not_a_number_from_0_to_1_is_a_value_error(tmp_path, bad):
    async def go():
        async with store(tmp_path) as s:
            with pytest.raises(ValueError):
                await s.remember("base", confidence=bad)
            return (await s.stats())["active"]
    assert run(go()) == 0


# ---- vectors and words ----------------------------------------------------------------------------------------

def test_very_small_vectors_are_stored_with_length_one(tmp_path):
    table = {"tiny": [3e-23, 4e-23], "plain": [0.6, 0.8]}

    async def go():
        async with store(tmp_path, Fixed(table, model_id="t@2")) as s:
            await s.remember("tiny")
            again = await s.remember("plain")
            assert again.op == UPDATE and again.distance == pytest.approx(0.0, abs=1e-6)
    run(go())


def test_distances_stay_between_0_and_2_when_the_product_does_not():
    from vector_memory.store import _distances

    long = np.array([[1.0000001], [-1.0000001]], dtype=np.float32)
    assert _distances(long, long[0]).tolist() == [0.0, 2.0]


@pytest.mark.parametrize("bad", [{0: 0.5, 7: 0.5}, MappingProxyType({1: 0.5}), "12", b"12", bytearray(b"12"),
                                 {1.0, 2.0}, frozenset({1.0, 2.0}), ["1.5", "2"], [b"1", b"2"], [bytearray(b"1")],
                                 [True, False], [np.True_, np.False_]])
def test_the_chain_falls_back_on_what_is_not_a_list_of_numbers(bad):
    class Bad:
        model_id = "bad@2"

        async def embed(self, texts, kind):
            return [bad for _ in texts]

    assert run(EmbedderChain([Bad(), HashingEmbedder(8)]).embed(["hello"]))[1] == "hashing-bow@8"


@pytest.mark.parametrize("bad", [{(1.0, 0.0), (0.0, 1.0)}, frozenset({(1.0, 0.0), (0.0, 1.0)}),
                                 {(1.0, 0.0): "a", (0.0, 1.0): "b"}, MappingProxyType({(1.0,): 0, (2.0,): 0})])
def test_the_chain_falls_back_on_a_reply_that_is_not_a_list_of_vectors(bad):
    class Bad:
        model_id = "bad@2"

        async def embed(self, texts, kind):
            return bad

    assert run(EmbedderChain([Bad(), HashingEmbedder(8)]).embed(["one", "two"]))[1] == "hashing-bow@8"


def test_vectors_that_can_be_read_only_once_are_accepted():
    class Once:
        model_id = "once@2"

        async def embed(self, texts, kind):
            return (iter([1.0, 2.0]) for _ in texts)

    assert run(EmbedderChain([Once()]).embed(["one", "two"])) == ([[1.0, 2.0], [1.0, 2.0]], "once@2")


def test_the_toy_embedder_sees_words_in_any_alphabet():
    e = HashingEmbedder(64)
    [a, b, c] = run(e.embed(["Клиент платит", "клиент платит", "сервер упал"], "document"))
    assert any(a) and a == b and a != c
    [cafe, caf] = run(e.embed(["café", "caf"], "document"))
    assert cafe != caf


def test_the_toy_embedder_keeps_the_vowel_signs():
    # they differ in one sign only: one that takes its own room in the line, then one that goes under the letter
    for a, b in (("दिन", "दान"), ("सुन", "सून")):
        [first, second] = run(HashingEmbedder(64).embed([a, b], "document"))
        assert first != second


def test_the_toy_embedder_does_not_take_an_emoji_for_a_word():
    [plain, heart] = run(HashingEmbedder(64).embed(["good job", "good job \u2764\ufe0f"], "document"))
    assert plain == heart


# ---- calibrate: what it measures, what it says ----------------------------------------------------------------

def line(distance):
    """A unit vector at this cosine distance from [1, 0]."""
    c = 1.0 - distance
    return [c, (1.0 - c * c) ** 0.5]


def by_distance(**distances):
    """Pairs ("0", name) at the distances given, as a table and its groups."""
    table, groups = {"0": [1.0, 0.0]}, {}
    for group, values in distances.items():
        groups[group] = [("0", f"{group} {d}") for d in values]
        table.update({f"{group} {d}": line(d) for d in values})
    return Fixed(table, model_id="t@2"), groups


def test_an_update_distance_is_not_approved_without_duplicates(cli, capsys):
    result = run(calibrate(Fixed(PAIRS_TABLE, model_id="t@2"), **PAIRS, update_distance=0.1))
    assert any("update_distance 0.1 cannot be checked" in p for p in result.problems)
    assert calibrate_main([cli["good"], "--update-distance", "0.1"]) == 1
    assert "PROBLEM: update_distance 0.1 cannot be checked" in capsys.readouterr().out


@pytest.mark.parametrize("pairs", ['[["p a"]]', '[["p a", "p b", "u a"]]', '["ab"]', '[["p a", 3]]', '[["p a", " "]]',
                                   '"ab"', "5"])
def test_a_malformed_pair_is_a_setup_error(cli, tmp_path, capsys, pairs):
    path = tmp_path / "bad.toml"
    path.write_text(f'paraphrases = {pairs}\nunrelated = [["u a", "u b"]]\n')
    assert calibrate_main([str(path)]) == 2
    assert "cannot use" in capsys.readouterr().err


def test_a_group_that_is_not_a_list_is_a_setup_error_even_when_it_is_empty(cli, tmp_path, capsys):
    path = tmp_path / "bad.toml"
    path.write_text('duplicates = ""\nparaphrases = [["p a", "p b"]]\nunrelated = [["u a", "u b"]]\n')
    assert calibrate_main([str(path)]) == 2
    assert "duplicates must be a list" in capsys.readouterr().err


def test_a_report_goes_to_an_output_without_an_encoding(cli, monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert out.encoding is None and calibrate_main([cli["good"]]) == 0
    assert "the model separates them" in out.getvalue()


def test_a_report_the_output_cannot_write_does_not_change_the_exit_code(cli, tmp_path, monkeypatch):
    cli["table"] = dict(PAIRS_TABLE, 顧客=[1.0, 0.0])
    path = tmp_path / "pairs.toml"
    path.write_text('paraphrases = [["顧客", "p b"]]\nunrelated = [["u a", "u b"]]\n', encoding="utf-8")
    out = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(out, encoding="cp1252", write_through=True))
    assert calibrate_main([str(path)]) == 0
    assert b"\\u9867\\u5ba2" in out.getvalue()


def test_the_suggested_update_distance_stays_below_the_unrelated_pairs():
    embedder, groups = by_distance(duplicates=[0.01], paraphrases=[0.5], unrelated=[0.1])
    assert run(calibrate(embedder, **groups)).suggested_update < 0.1


def test_a_duplicate_farther_than_a_paraphrase_is_a_problem_and_so_is_one_farther_than_another_fact():
    embedder, groups = by_distance(duplicates=[0.2], paraphrases=[0.1, 0.3], unrelated=[0.8])
    result = run(calibrate(embedder, **groups))
    [problem] = result.problems
    assert "duplicates reach 0.200 but paraphrases start at 0.100: no update threshold" in problem
    assert result.suggested_update is None
    assert "no update_distance to suggest" in result.report() and "do not trust these" in result.report()
    embedder, groups = by_distance(duplicates=[0.9], paraphrases=[0.1, 0.3], unrelated=[0.8])
    result = run(calibrate(embedder, **groups, merge_distance=0.5))
    assert len(result.problems) == 1 and "no update threshold" in result.problems[0]   # and not one more for the merge
    assert result.suggested_merge < 0.8


def test_the_merge_threshold_leaves_every_duplicate_below_it(tmp_path):
    embedder, groups = by_distance(duplicates=[0.7], paraphrases=[0.1], unrelated=[0.8])
    result = run(calibrate(embedder, **groups))
    assert "no update threshold" in result.problems[0] and 0.7 < result.suggested_merge < 0.8

    async def go(merge_distance):
        async with store(tmp_path, embedder, update_distance=0.05, merge_distance=merge_distance, merger=merger) as s:
            embedder.table["merged"] = [1.0, 0.0]
            await s.remember("0")
            return (await s.remember("duplicates 0.7")).op
    assert run(go(result.suggested_merge)) == MERGE
    problem = run(calibrate(embedder, **groups, merge_distance=0.45)).problems[-1]
    assert problem == "merge_distance 0.45 is outside (0.700, 0.800]"


def test_equal_distances_are_not_separated():
    embedder, groups = by_distance(duplicates=[0.2], paraphrases=[0.2], unrelated=[0.8])
    assert run(calibrate(embedder, **groups)).suggested_update is None
    embedder, groups = by_distance(duplicates=[0.8], paraphrases=[0.2], unrelated=[0.8])
    result = run(calibrate(embedder, **groups))
    assert any("no update threshold" in p for p in result.problems)
    assert result.suggested_merge < result.worst("unrelated", min)


def test_a_threshold_has_to_be_above_the_low_edge_and_may_be_the_high_one():
    embedder, groups = by_distance(duplicates=[0.1], paraphrases=[0.3, 0.4], unrelated=[0.8])
    measured = run(calibrate(embedder, **groups))
    duplicate, near, far = (measured.worst(*w) for w in (("duplicates", max), ("paraphrases", min),
                                                         ("paraphrases", max)))
    assert run(calibrate(embedder, **groups, update_distance=near)).problems == []
    assert "is outside" in run(calibrate(embedder, **groups, update_distance=duplicate)).problems[0]
    assert "is outside" in run(calibrate(embedder, **groups, merge_distance=far)).problems[0]


def test_a_threshold_is_printed_with_the_digits_it_needs():
    from vector_memory.calibrate import _digits

    assert _digits(0.25, 0.1, 0.4) == "0.250"
    assert _digits(0.1002, 0.1, 0.2) == "0.1002"               # 0.100 is the low edge, and that is outside
    assert _digits(0.1996, 0.1, 0.1997) == "0.1996"            # 0.200 is above the high edge
    assert _digits(0.30000005, 0.3, 0.3000001) == "0.30000005"


@pytest.mark.parametrize("paraphrase, unrelated", [(0.1997, 0.9), (0.9, 0.1997)])
def test_the_update_threshold_is_printed_below_both_other_groups(paraphrase, unrelated):
    by_hand = Calibration("t@2", {"duplicates": [("a", "b", 0.1)], "paraphrases": [("a", "c", paraphrase)],
                                  "unrelated": [("a", "d", unrelated)]}, 0.1996, None)
    assert "suggested update_distance: 0.1996" in by_hand.report()


@pytest.mark.parametrize("missing", ["duplicates", "paraphrases", "unrelated"])
def test_a_calibration_made_by_hand_without_a_group_can_be_printed(missing):
    distances = {"duplicates": [("a", "b", 0.1)], "paraphrases": [("a", "c", 0.3)], "unrelated": [("a", "d", 0.8)]}
    del distances[missing]
    report = Calibration("t@2", distances, 0.2, 0.5).report()
    assert "suggested update_distance: 0.200" in report and "suggested merge_distance:  0.500" in report


def test_the_thresholds_printed_are_accepted_when_given_back():
    embedder, groups = by_distance(duplicates=[0.1001], paraphrases=[0.1003, 0.3001], unrelated=[0.3003])
    report = run(calibrate(embedder, **groups)).report().splitlines()
    [update] = [float(row.split()[-1]) for row in report if row.startswith("suggested update_distance")]
    [merge] = [float(row.split()[-1]) for row in report if row.startswith("suggested merge_distance")]
    assert run(calibrate(embedder, **groups, update_distance=update, merge_distance=merge)).problems == []


def test_calibrate_measures_the_distance_the_store_will_see(tmp_path):
    rng = np.random.default_rng(204)
    table = {str(i): rng.normal(size=64).tolist() for i in range(40)}
    pairs = [(str(i), str(i + 1)) for i in range(0, 40, 2)]
    measured = run(calibrate(Fixed(table, model_id="t@64"), paraphrases=pairs, unrelated=pairs)).distances["unrelated"]

    async def in_a_store(a, b):
        async with MemoryStore(str(tmp_path / f"{a}.db"), Fixed(table, model_id="t@64")) as s:
            await s.remember(a)
            return (await s.remember(b)).distance
    assert [d for _, _, d in measured] == [run(in_a_store(a, b)) for a, b in pairs]


def test_calibrate_strips_the_texts_as_the_store_does():
    embedder = Fixed(PAIRS_TABLE, model_id="t@2")
    result = run(calibrate(embedder, paraphrases=[(" p a", "p b\n")], unrelated=[("u a", "u b ")]))
    assert embedder.calls[0][0] == ["p a", "p b", "u a", "u b"]
    assert result.distances["paraphrases"][0][:2] == (" p a", "p b\n")      # reported as they were given
