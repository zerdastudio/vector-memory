"""The cases of the third review: a reembed that meets a text it cannot move, sizes that change while a call waits
for its vector, distances that do not depend on the other memories, and what an embedder may answer or raise."""
import asyncio
import contextvars
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import test_review_cases
from test_review_cases import PAIRS, PAIRS_TABLE, Switch
from test_review_cases_2 import During, Stops, add_by_hand, by_distance, sql
from test_store import TABLE, Fixed, merger, run, store

from vector_memory import (EmbedderChain, EmbeddingError, HashingEmbedder, MemoryStore, OpenAIEmbedder, calibrate)
from vector_memory.calibrate import main as calibrate_main
from vector_memory.store import _distances, _unit

cli = test_review_cases.cli   # the fixture
SRC = str(Path(__file__).parents[1] / "src")


# ---- reembed -------------------------------------------------------------------------------------------------

class Refuses(Fixed):
    """Gives [1, 0, 0] to every text but the refused ones, and keeps what it was asked."""

    def __init__(self, *refused, model_id="new@3", up=10 ** 9):
        super().__init__({}, model_id)
        self.refused, self.up, self.asked = refused, up, []

    async def embed(self, texts, kind):
        self.asked.append(list(texts))
        self.up -= 1
        if self.up < 0 or any(t in self.refused for t in texts):
            raise RuntimeError("refused")
        return [[1.0, 0.0, 0.0] for _ in texts]


def filled(tmp_path, n, model_id="old@2"):
    """A store with the memories "t1" to "tn", whose ids are 1 to n."""
    s = MemoryStore(str(tmp_path / "m.db"), Fixed(TABLE, model_id))
    run(s.open())
    run(s.close())
    for i in range(1, n + 1):
        add_by_hand(s.path, f"t{i}", model_id, [1.0, 0.0])
    return s


@pytest.mark.parametrize("batch", [1, 4, 64])
def test_a_refused_text_does_not_stop_a_reembed(tmp_path, batch):
    s = filled(tmp_path, 20)

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match=r"3 of 20 memories were not moved to new@3: ids 3, 8-9\."):
                await s.reembed(Refuses("t3", "t8", "t9"), batch=batch)
            assert (await s.stats())["by_model"] == {"new@3": 17, "old@2": 3}
            assert await s.reembed(Refuses(), batch=batch) == 3      # run again, it does the rest
    run(go())


def test_the_first_texts_refused_do_not_stop_a_reembed(tmp_path):
    s = filled(tmp_path, 20)

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match="ids 1-6"):
                await s.reembed(Refuses(*(f"t{i}" for i in range(1, 7))), batch=1)
            assert (await s.stats())["by_model"] == {"new@3": 14, "old@2": 6}
    run(go())


@pytest.mark.parametrize("batch", [1, 64])
@pytest.mark.parametrize("up", [0, 2])
def test_a_provider_that_is_down_is_not_asked_once_per_memory(tmp_path, batch, up):
    s = filled(tmp_path, 300)
    new = Refuses(up=up)

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match=f"{300 - up * batch} of 300 memories were not moved"):
                await s.reembed(new, batch=batch)
            assert (await s.stats())["by_model"]["old@2"] == 300 - up * batch
    run(go())
    assert len(new.asked) <= up + 12


def test_a_memory_already_moved_that_is_refused_later_does_not_stop_the_rest(tmp_path):
    s = filled(tmp_path, 2, model_id="same")

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match="ids 2"):
                await s.reembed(Refuses("t2", model_id="same"), batch=1)
            assert await s.reembed(Refuses("t1", model_id="same"), batch=1) == 1
            assert (await s.stats())["by_model"] == {"same": 2}
    run(go())


def test_a_reembed_whose_embedder_changes_stamp_halfway_is_an_error(tmp_path):
    class Rolling(Refuses):
        async def embed(self, texts, kind):
            vectors = await super().embed(texts, kind)
            if len(self.asked) == 2:
                self.model_id = "newer@3"
            return vectors
    s = filled(tmp_path, 3)

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match="was new@3 and is now newer@3"):
                await s.reembed(Rolling(), batch=1)
            assert (await s.stats())["by_model"] == {"new@3": 1, "old@2": 2}      # nothing under the second stamp
    run(go())


@pytest.mark.parametrize("sizes, down, said", [
    (["same", "same", "old@2", "old@2"], True, r"^2 of 4 .* not moved .* ids 3-4\. 2 of 4 .* not known .* ids 1-2\."),
    (["same", "old@2"], False, r"^1 of 2 .* not moved .* ids 2\. 1 of 2 .* not known .* ids 1\."),
    (["same"], False, r"^1 of 1 memories are under same already.* not known .* ids 1\. The last failure")])
def test_a_reembed_that_got_no_answer_says_what_it_does_not_know(tmp_path, sizes, down, said):
    s = filled(tmp_path, 0)
    for i, stamp in enumerate(sizes, 1):
        add_by_hand(s.path, f"t{i}", stamp, [1.0, 0.0])

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match=said):
                await s.reembed(Refuses("t1", "t2", model_id="same", up=0 if down else 99))
    run(go())


def test_the_texts_that_check_the_embedder_are_not_always_the_same(tmp_path):
    s = filled(tmp_path, 100, model_id="same")

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match="4 of 100 memories .* ids 1, 34, 67, 100"):
                await s.reembed(Refuses("t1", "t34", "t67", "t100", model_id="same"))
            assert (await s.stats())["by_model"] == {"same (2 numbers)": 4, "same (3 numbers)": 96}
    run(go())


def test_reembed_says_that_it_does_not_take_a_chain(tmp_path):
    with pytest.raises(ValueError, match="one embedder, not a chain"):
        run(store(tmp_path).reembed(EmbedderChain([HashingEmbedder(8)])))


# ---- sizes that change while a call waits for its vector -----------------------------------------------------

@pytest.mark.parametrize("backup", [False, True])
@pytest.mark.parametrize("call", ["remember", "recall"])
def test_an_answer_refused_for_a_size_that_has_changed_is_asked_again(tmp_path, call, backup):
    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("main", 3)) as s:
            await s.remember("one fact")
            slow = Stops("main", 4, 1)
            s.chain = EmbedderChain([slow, HashingEmbedder(8)] if backup else [slow])
            waiting = asyncio.create_task(getattr(s, call)("one fact"))
            await slow.reached.wait()
            await s.reembed(Switch("main", 4))
            slow.go_on.set()
            got = await waiting
            if call == "remember":
                assert (got.op, got.memory_id, got.model_id) == ("update", 1, "main")
            else:
                assert [(h.id, h.model_id) for h in got] == [(1, "main")]
    run(go())


@pytest.mark.parametrize("call", ["remember", "recall"])
def test_an_answer_already_given_is_not_lost_when_the_second_question_fails(tmp_path, call):
    class Once(Stops):
        async def embed(self, texts, kind):
            if self.at <= 0:
                raise RuntimeError("too many requests")
            return await super().embed(texts, kind)

    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("main", 3)) as s:
            await s.remember("one fact")
            add_by_hand(s.path, "one fact", "backup", [1.0, 0.0, 0.0, 0.0, 0.0])
            down, backup = Switch("main", 4), Once("backup", 5, 1)
            down.up = False
            s.chain = EmbedderChain([down, backup])
            waiting = asyncio.create_task(getattr(s, call)("one fact"))
            await backup.reached.wait()
            sql(s.path, "UPDATE memories SET dims = 4 WHERE model_id = 'main'")
            backup.go_on.set()
            got = await waiting
            assert (got if call == "remember" else got[0]).model_id == "backup"
    run(go())


def test_a_query_of_a_size_that_is_no_longer_there_goes_to_the_next_embedder(tmp_path):
    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("main", 3)) as s:
            slow = Stops("main", 4, 1)
            s.chain = EmbedderChain([slow, Switch("main", 3)])
            waiting = asyncio.create_task(s.recall("one fact"))
            await slow.reached.wait()                                 # no memory yet: any size is good
            add_by_hand(s.path, "one fact", "main", [1.0, 0.0, 0.0])
            slow.go_on.set()
            assert [h.text for h in await waiting] == ["one fact"]
    run(go())


@pytest.mark.parametrize("call", ["remember", "recall"])
def test_sizes_that_never_stop_changing_do_not_hold_a_call(tmp_path, call):
    class Chases(Switch):
        asked = 0

        async def embed(self, texts, kind):
            self.asked += 1
            assert self.asked < 50
            sql(self.path, f"UPDATE memories SET dims = {10 + self.asked}")
            return await super().embed(texts, kind)

    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Switch("main", 3)) as s:
            await s.remember("one fact")
            chases = Chases("main", 4)
            chases.path = s.path
            s.chain = EmbedderChain([chases])
            with pytest.raises(EmbeddingError):
                await getattr(s, call)("one fact")
            assert 1 < chases.asked <= 6
    run(go())


def test_recall_refuses_a_size_that_a_chain_of_the_users_own_lets_through(tmp_path):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")

            async def embed_from(texts, kind="document", known=None):
                return [[1.0, 0.0, 0.0, 0.0] for _ in texts], s.chain.primary, 0
            s.chain.embed_from = embed_from
            with pytest.raises(EmbeddingError, match="a query of 4 numbers under the stamp .* have 3"):
                await s.recall("base")
    run(go())


# ---- distances -----------------------------------------------------------------------------------------------

def test_a_distance_does_not_depend_on_the_other_memories():
    rng = np.random.default_rng(5)
    for dims in (3, 9, 129, 1536):
        matrix = np.vstack([_unit(rng.standard_normal(dims)) for _ in range(300)])
        vector = _unit(rng.standard_normal(dims))
        together = _distances(matrix, vector)
        assert [float(_distances(row[None, :], vector)[0]) for row in matrix] == together.tolist()
        assert [float(_distances(vector[None, :], row)[0]) for row in matrix] == together.tolist()
        assert np.allclose(together, 1.0 - matrix.astype(float) @ vector.astype(float), atol=1e-6)


def test_a_vector_is_at_zero_from_itself():
    rng = np.random.default_rng(6)
    for dims in (2, 3, 100, 1536):
        for _ in range(50):
            v = _unit(rng.standard_normal(dims))
            assert _distances(v[None, :], v)[0] == 0.0


def test_pairs_at_the_same_distance_stay_equal():
    rng = np.random.default_rng(7)
    for _ in range(200):
        a, b, order = _unit(rng.standard_normal(256)), _unit(rng.standard_normal(256)), rng.permutation(256)
        assert _distances(a[None, :], b)[0] == _distances(a[order][None, :], b[order])[0]


# ---- the file ------------------------------------------------------------------------------------------------

def test_a_relative_path_is_fixed_when_the_store_is_made(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    monkeypatch.chdir(tmp_path / "a")
    s = MemoryStore("m.db", Fixed(TABLE))

    async def go():
        await s.remember("base")
        await s.close()
        os.chdir(tmp_path / "b")
        assert (await s.stats())["active"] == 1
        await s.close()
    run(go())
    assert (tmp_path / "a" / "m.db").exists() and not list((tmp_path / "b").iterdir())


def test_a_store_in_memory_makes_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def go():
        async with MemoryStore(":memory:", Fixed(TABLE)) as s:
            await s.remember("base")
            assert s.path == ":memory:" and len(await s.recall("base")) == 1
    run(go())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("reranker", [None, During(lambda: asyncio.sleep(0))])
def test_a_recall_that_cannot_count_the_use_still_answers(tmp_path, reranker):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            await s._db(lambda conn: conn.execute("PRAGMA query_only = 1"))
            assert [h.text for h in await s.recall("base", reranker=reranker)] == ["base"]
            await s._db(lambda conn: conn.execute("PRAGMA query_only = 0"))
            assert (await s.get(1))["hits"] == 0
            await s.recall("base")
            assert (await s.get(1))["hits"] == 1
    run(go())


# ---- what an embedder answers, and what it raises ------------------------------------------------------------

class Gives(Fixed):
    def __init__(self, vector):
        super().__init__({}, "gives@2")
        self.vector = vector

    async def embed(self, texts, kind):
        return [self.vector for _ in texts]


@pytest.mark.parametrize("bad", [
    [np.complex128(1 + 2j), np.complex128(1)], np.array([1 + 2j, 1]), [np.array("1.5"), np.array("2.5")],
    [np.array(True), np.array(False)], np.array(["1", "2"]), [np.datetime64(1, "s"), np.datetime64(2, "s")],
    memoryview(b"ab")], ids=repr)
def test_what_is_not_a_vector_of_real_numbers_goes_to_the_next_embedder(bad):
    _, model_id = run(EmbedderChain([Gives(bad), HashingEmbedder(8)]).embed(["hello"]))
    assert model_id == "hashing-bow@8"


def test_a_chain_of_the_users_own_cannot_store_a_matrix(tmp_path):
    async def go():
        async with store(tmp_path) as s:
            async def embed_from(texts, kind="document", known=None):
                return [[[1.0, 0.0], [0.0, 1.0]] for _ in texts], s.chain.primary, 0
            s.chain.embed_from = embed_from
            with pytest.raises(EmbeddingError, match="instead of one vector"):
                await s.remember("base")
            assert (await s.stats())["active"] == 0
    run(go())


def test_an_embedder_that_empties_its_list_does_not_change_what_the_next_one_gets():
    class Drains(Fixed):
        async def embed(self, texts, kind):
            texts.clear()
            return []
    texts = ["hello", "world"]
    vectors, model_id = run(EmbedderChain([Drains({}, "drains@2"), HashingEmbedder(8)]).embed(texts))
    assert (len(vectors), model_id, texts) == (2, "hashing-bow@8", ["hello", "world"])


def test_an_error_that_cannot_be_printed_is_a_failure_of_its_embedder():
    class Odd(Exception):
        def __str__(self):
            raise RuntimeError("no text")

    class Fails(Fixed):
        async def embed(self, texts, kind):
            raise Odd()
    assert run(EmbedderChain([Fails({}, "odd@2"), HashingEmbedder(8)]).embed(["hello"]))[1] == "hashing-bow@8"


def test_a_request_cancelled_inside_the_provider_goes_to_the_next_embedder():
    class Inside(Fixed):
        async def embed(self, texts, kind):
            request = asyncio.ensure_future(asyncio.sleep(60))
            asyncio.get_running_loop().call_soon(request.cancel)
            return await request
    chain = EmbedderChain([Inside({}, "inside@2"), HashingEmbedder(8)])
    assert run(chain.embed(["hello"]))[1] == "hashing-bow@8"
    with pytest.raises(EmbeddingError, match="a request of its own was cancelled"):
        run(EmbedderChain([Inside({}, "inside@2")]).embed(["hello"]))


@pytest.mark.parametrize("then", ["raises", "answers", "goes on"])
def test_a_cancellation_by_the_caller_always_gets_out(then):
    """Whatever the embedder makes of it."""
    reached = []

    class Swallows(Fixed):
        async def embed(self, texts, kind):
            reached.append(1)
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                if then == "raises":
                    raise RuntimeError("connection closed") from None
                if then == "goes on":
                    raise
            return [[1.0, 0.0] for _ in texts]
    asked = []

    class Backup(HashingEmbedder):
        async def embed(self, texts, kind):
            asked.append(1)
            return await super().embed(texts, kind)

    async def go():
        call = asyncio.create_task(EmbedderChain([Swallows({}, "s@2"), Backup(8)]).embed(["hello"]))
        while not reached:
            await asyncio.sleep(0)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        assert call.cancelled() and not asked
    run(go())


@pytest.mark.parametrize("call", ["remember", "recall"])
def test_a_task_group_that_fails_inside_an_embedder_goes_to_the_next_one(tmp_path, call):
    """Up to Python 3.12 the group leaves `cancelling()` at 1 on the task it ran in."""
    class Parallel(Fixed):
        async def one(self):
            await asyncio.sleep(0.001)
            raise ConnectionError("503")

        async def embed(self, texts, kind):
            async with asyncio.TaskGroup() as group:
                for _ in texts:
                    group.create_task(self.one())

    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), HashingEmbedder(8)) as s:
            await s.remember("one fact")
            s.chain = EmbedderChain([Parallel({}, "parallel@2"), HashingEmbedder(8)])
            got = await getattr(s, call)("one fact")
            assert (got if call == "remember" else got[0]).model_id == "hashing-bow@8"
            assert asyncio.current_task().cancelling() == 0
    run(go())


class Closes(Fixed):
    """Closes its connection when it is cancelled, and that takes a moment."""

    def __init__(self, seconds=0.02):
        super().__init__({}, "closes@2")
        self.seconds, self.log = seconds, []

    async def embed(self, texts, kind):
        try:
            await asyncio.sleep(60)
        finally:
            await self.close()

    async def close(self):
        await asyncio.sleep(self.seconds)
        self.log.append("closed")


@pytest.mark.parametrize("by_hand", [False, True])
def test_a_program_that_ends_does_not_cut_the_cleanup_of_an_embedder(by_hand):
    """Every task is cancelled at once. In which order changes from run to run."""
    for _ in range(12):
        embedder = Closes(0.005)

        async def go():
            asyncio.create_task(EmbedderChain([embedder]).embed(["hello"]))
            await asyncio.sleep(0.002)
            if by_hand:
                others = asyncio.all_tasks() - {asyncio.current_task()}
                for task in others:
                    task.cancel()
                await asyncio.wait(others)
        run(go())
        assert embedder.log == ["closed"]


def test_a_second_cancellation_stops_a_cleanup_that_hangs():
    async def go():
        call = asyncio.create_task(EmbedderChain([Closes(60)]).embed(["hello"]))
        for _ in range(2):
            await asyncio.sleep(0.01)
            call.cancel()
        done, _ = await asyncio.wait({call}, timeout=2)
        assert done and call.cancelled() and len(asyncio.all_tasks()) == 1
    run(go())


def test_a_scope_of_anyio_does_not_cut_a_shielded_cleanup():
    """It cancels at every turn of the loop, until the call has ended."""
    anyio = pytest.importorskip("anyio")

    class Shielded(Closes):
        async def close(self):
            with anyio.CancelScope(shield=True):
                await super().close()

    async def go():
        embedder = Shielded()
        with anyio.move_on_after(0.01) as scope:
            await EmbedderChain([embedder, HashingEmbedder(8)]).embed(["hello"])
        assert scope.cancelled_caught and embedder.log == ["closed"]
        assert asyncio.current_task().cancelling() == 0
    run(go())


def test_a_scope_of_anyio_ends_a_cleanup_that_hangs():
    """One without a shield. The scope cancels again at every turn, until the call has ended."""
    anyio = pytest.importorskip("anyio")

    async def go():
        async def in_a_scope():
            with anyio.move_on_after(0.01) as scope:
                await EmbedderChain([Closes(60)]).embed(["hello"])
            return scope.cancelled_caught
        call = asyncio.create_task(in_a_scope())
        done, _ = await asyncio.wait({call}, timeout=2)
        assert done and call.result() and len(asyncio.all_tasks()) == 1
    run(go())


@pytest.mark.parametrize("answers", [False, True])
@pytest.mark.parametrize("around", ["anyio", "asyncio"])
def test_a_timeout_around_a_call_catches_a_cancellation_that_the_embedder_took(around, answers):
    """The embedder makes it an error of its own, or answers all the same. A scope of anyio catches only its own
    CancelledError, not a new one."""
    anyio = pytest.importorskip("anyio") if around == "anyio" else None

    class Takes(Fixed):
        async def embed(self, texts, kind):
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                if not answers:
                    raise ConnectionError("closed") from None
            return [[1.0, 0.0] for _ in texts]

    async def go():
        chain = EmbedderChain([Takes({}, "takes@2"), HashingEmbedder(8)])

        async def call():
            if anyio:
                with anyio.move_on_after(0.01) as scope:
                    await chain.embed(["hello"])
                return scope.cancelled_caught
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.01):
                    await chain.embed(["hello"])
            return True
        task = asyncio.create_task(call())
        await asyncio.wait({task}, timeout=2)
        assert not task.cancelled() and task.result() and task.cancelling() == 0
    run(go())


def test_a_request_cancelled_after_a_failed_task_group_goes_to_the_next_embedder():
    class Both(Fixed):
        async def embed(self, texts, kind):
            async def one():
                raise ConnectionError("503")
            try:
                async with asyncio.TaskGroup() as group:
                    group.create_task(one())
            except* ConnectionError:
                pass
            request = asyncio.ensure_future(asyncio.sleep(60))
            asyncio.get_running_loop().call_soon(request.cancel)
            await request
    assert run(EmbedderChain([Both({}, "both@2"), HashingEmbedder(8)]).embed(["hello"]))[1] == "hashing-bow@8"


def test_an_answer_after_a_failed_task_group_is_the_answer():
    class Deals(Fixed):
        async def embed(self, texts, kind):
            async def one():
                raise ConnectionError("503")
            try:
                async with asyncio.TaskGroup() as group:
                    group.create_task(one())
            except* ConnectionError:
                pass
            return [[1.0, 0.0] for _ in texts]
    assert run(EmbedderChain([Deals({}, "deals@2"), HashingEmbedder(8)]).embed(["hello"]))[1] == "deals@2"


def test_an_embedder_that_cancels_its_own_task_cancels_the_call():
    class Stops(Fixed):
        async def embed(self, texts, kind):
            asyncio.current_task().cancel()
            await asyncio.sleep(1)

    async def go():
        call = asyncio.create_task(EmbedderChain([Stops({}, "stops@2"), HashingEmbedder(8)]).embed(["hello"]))
        await asyncio.wait({call})
        assert call.cancelled()
    run(go())


def test_what_an_embedder_writes_in_a_context_variable_is_there_for_the_caller():
    usage = contextvars.ContextVar("usage", default=0)

    class Counts(Fixed):
        async def embed(self, texts, kind):
            usage.set(usage.get() + len(texts))
            return [[1.0, 0.0] for _ in texts]

    async def go():
        usage.set(5)
        await EmbedderChain([Counts({}, "counts@2")]).embed(["hello", "world"])
        assert usage.get() == 7
    run(go())


def test_a_cancellation_survived_earlier_does_not_hide_one_inside_the_provider():
    class Inside(Fixed):
        async def embed(self, texts, kind):
            raise asyncio.CancelledError()

    async def go():
        async def survivor():
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                pass
            return await EmbedderChain([Inside({}, "inside@2"), HashingEmbedder(8)]).embed(["hello"])
        task = asyncio.create_task(survivor())
        await asyncio.sleep(0)
        task.cancel()
        assert (await task)[1] == "hashing-bow@8"
    run(go())


# ---- the OpenAI client ---------------------------------------------------------------------------------------

def openai(replies, **kw):
    """An embedder whose client gives these replies: (model, vector)."""
    replies = iter(replies)

    async def create(**asked):
        model, vector = next(replies)
        return SimpleNamespace(model=model, data=[SimpleNamespace(index=0, embedding=vector)])
    return OpenAIEmbedder("m", client=SimpleNamespace(embeddings=SimpleNamespace(create=create)), **kw)


@pytest.mark.parametrize("bad", ["12", {1.0: "a", 2.0: "b"}, {1.0, 2.0}, b"ab"], ids=repr)
def test_an_openai_vector_that_is_not_a_list_goes_to_the_next_embedder(bad):
    assert run(EmbedderChain([openai([("m", bad)]), HashingEmbedder(8)]).embed(["hello"]))[1] == "hashing-bow@8"


def test_a_change_of_the_model_in_the_reply_is_a_warning(caplog):
    e = openai([(name, [1.0, 0.0]) for name in ("m-1", "m-1", None, "m-2", "m-2")])
    stamp = e.model_id
    with caplog.at_level(logging.WARNING, "vector_memory"):
        for n, warnings in enumerate((0, 0, 0, 1, 1)):
            assert run(EmbedderChain([e]).embed(["hello"]))[1] == stamp
            assert len(caplog.records) == warnings, n
    assert "answered by m-2, and before by m-1" in caplog.text


def test_dimensions_that_the_endpoint_ignores_are_a_warning_and_the_vector_is_used(caplog):
    e = openai([("m", [1.0, 0.0]), ("m", [1.0, 0.0, 0.0]), ("m", [1.0, 0.0, 0.0])], dimensions=2)
    with caplog.at_level(logging.WARNING, "vector_memory"):
        for size, warnings in ((2, 0), (3, 1), (3, 1)):
            [vector], model_id = run(EmbedderChain([e]).embed(["hello"]))
            assert (len(vector), model_id, len(caplog.records)) == (size, "m@2", warnings)
    assert "asked for 2 dimensions and got 3" in caplog.text


# ---- numpy's numbers, and recall -----------------------------------------------------------------------------

@pytest.mark.parametrize("kind", [np.int64, np.int32, np.uint8])
def test_an_id_from_numpy_is_an_id(tmp_path, kind):
    async def go():
        async with store(tmp_path, merger=merger) as s:
            await s.remember("base")
            await s.remember("similar")
            assert (await s.get(kind(1)))["id"] == 1
            assert await s.history(kind(1)) == await s.history(1) != []
            await s.forget(kind(1))
            assert (await s.stats())["forgotten"] == 1
    run(go())


@pytest.mark.parametrize("value", [np.float32(0.5), np.float64(0.5), np.int64(1), np.float16(0.5)], ids=repr)
def test_a_confidence_from_numpy_is_a_number(tmp_path, value):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base", confidence=value)
            assert (await s.get(1))["confidence"] == float(value)
    run(go())


@pytest.mark.parametrize("value", [np.float32("nan"), np.float64(1.5), np.int64(-1), np.bool_(True)], ids=repr)
def test_a_confidence_from_numpy_is_checked_like_any_other(tmp_path, value):
    with pytest.raises(ValueError, match="confidence"):
        run(store(tmp_path).remember("base", confidence=value))


def test_a_hit_has_the_confidence_and_the_stamp_of_now(tmp_path):
    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")

            async def meanwhile():
                await s.remember("base")
                await s.reembed(HashingEmbedder(8))
            [hit] = await s.recall("base", reranker=During(meanwhile))
            now = await s.get(1)
            assert (hit.confidence, hit.model_id) == (now["confidence"], "hashing-bow@8")
            assert now["confidence"] > 0.5
    run(go())


def test_zero_candidates_are_raised_to_k(tmp_path):
    seen = []

    class Counts:
        async def rerank(self, query, documents):
            seen.append(len(documents))
            return [0.0] * len(documents)

    async def go():
        async with store(tmp_path, update_distance=0.01, merge_distance=0.02) as s:
            for text in ("base", "near", "other"):
                await s.remember(text)
            await s.recall("base", k=1, reranker=Counts(), candidates=0)
            await s.recall("base", k=1, reranker=Counts())
    run(go())
    assert seen == [1, 3]


# ---- calibrate -----------------------------------------------------------------------------------------------

def test_a_pairs_file_nested_too_deep_is_a_setup_error(cli, tmp_path, capsys):
    path = tmp_path / "deep.toml"
    path.write_text("paraphrases = " + "[" * 20_000 + "]" * 20_000)
    assert calibrate_main([str(path)]) == 2
    assert "cannot use" in capsys.readouterr().err


def test_a_client_that_cannot_be_made_is_a_setup_error(cli, capsys, monkeypatch):
    def refuses(*args, **kw):
        raise ValueError("invalid port in the URL")
    monkeypatch.setattr(sys.modules["vector_memory.embedders"], "OpenAIEmbedder", refuses)
    assert calibrate_main([cli["good"], "--base-url", "http://h:port"]) == 2
    assert "cannot set up the openai client: ValueError: invalid port" in capsys.readouterr().err


def command(tmp_path, *python, **kw):
    """`python -m vector_memory.calibrate` on pairs it separates, with a stand-in for the SDK."""
    (tmp_path / "openai.py").write_text(
        "from types import SimpleNamespace as N\n"
        f"T = {PAIRS_TABLE!r}\n"
        "class E:\n"
        "    async def create(self, model, input, **kw):\n"
        "        return N(data=[N(index=i, embedding=T[t]) for i, t in enumerate(input)])\n"
        "class AsyncOpenAI:\n"
        "    def __init__(self, **kw): self.embeddings = E()\n")
    (tmp_path / "p.toml").write_text("\n".join(
        f"{group} = {[list(p) for p in pairs]!r}".replace("'", '"') for group, pairs in PAIRS.items()))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([SRC, str(tmp_path)]), OPENAI_API_KEY="x")
    return subprocess.run([sys.executable, "-B", *python, "-m", "vector_memory.calibrate", str(tmp_path / "p.toml")],
                          env=env, cwd=tmp_path, stderr=subprocess.PIPE, text=True, timeout=60, **kw)


def test_the_command_does_not_warn_and_starts_when_warnings_are_errors(tmp_path):
    done = command(tmp_path, "-W", "error::RuntimeWarning", stdout=subprocess.PIPE)
    assert (done.returncode, done.stderr) == (0, "")
    assert callable(calibrate)      # the name in the package is still the function


@pytest.mark.skipif(os.name == "nt", reason="a closed pipe is another error there")
def test_a_reader_that_closes_the_pipe_does_not_change_the_exit_code(tmp_path):
    read, write = os.pipe()
    os.close(read)
    try:
        done = command(tmp_path, stdout=write)
    finally:
        os.close(write)
    assert (done.returncode, done.stderr) == (0, "")


def test_an_update_threshold_with_no_possible_value_does_not_show_an_interval():
    embedder, groups = by_distance(duplicates=[0.2], paraphrases=[0.1], unrelated=[0.6])
    [problem] = run(calibrate(embedder, **groups, update_distance=0.3)).problems
    assert "no value fits" in problem and "0.200" in problem and "0.100" in problem and "(" not in problem


@pytest.mark.parametrize("merge, said", [(0.10, True), (0.25, False)])
def test_a_merge_threshold_below_the_default_update_says_to_pass_that_too(tmp_path, merge, said):
    embedder, groups = by_distance(paraphrases=[merge - 0.05], unrelated=[merge + 0.05])
    result = run(calibrate(embedder, **groups))
    assert ("update_distance below it" in result.report()) == said
    if said:
        with pytest.raises(ValueError):
            MemoryStore(str(tmp_path / "m.db"), embedder, merge_distance=result.suggested_merge)
    else:
        MemoryStore(str(tmp_path / "m.db"), embedder, merge_distance=result.suggested_merge)
