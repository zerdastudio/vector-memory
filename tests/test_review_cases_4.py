"""The cases left open by 2.0.5: a query while one stamp has two sizes in the file, an embedder or a reranker that fails
after the store was closed, vectors of very small or very large numbers, and the words that the toy embedder reads."""
import asyncio
import re
import unicodedata
from types import SimpleNamespace

import numpy as np
import pytest

from test_review_cases import Switch
from test_review_cases_2 import Stops, add_by_hand, by_distance, during_a_reembed, sql
from test_store import TABLE, Fixed, run, store

from vector_memory import (ADD, MERGE, QUERY, UPDATE, CohereReranker, EmbedderChain, EmbeddingError, HashingEmbedder,
                           MemoryStore, OverlapReranker, StoreClosed, calibrate)
from vector_memory.embedders import _checked, _tokens
from vector_memory.store import _unit

STAMP = "small@native"


# ---- one stamp, two sizes: what a query may have -------------------------------------------------------------

async def found(path, *embedders):
    """How many memories a store of its own finds with these embedders."""
    async with MemoryStore(path, EmbedderChain(list(embedders))) as s:
        return len(await s.recall("one fact", k=9))


def filled(tmp_path, n, size=3):
    """A file with `n` memories of this size."""
    s = MemoryStore(str(tmp_path / "m.db"), Switch(STAMP, size))
    run(s.open())
    run(s.close())
    for i in range(n):
        add_by_hand(s.path, f"t{i}", STAMP, [1.0] + [0.0] * (size - 1))
    return s


class Falls(Switch):
    """Answers `calls` times, then it is down."""

    def __init__(self, model_id, dims, calls):
        super().__init__(model_id, dims)
        self.calls = calls

    async def embed(self, texts, kind):
        self.calls -= 1
        self.up = self.calls >= 0
        return await super().embed(texts, kind)


@pytest.mark.parametrize("n", [3, 4, 5])
def test_another_store_finds_the_memories_of_its_size_during_a_reembed(tmp_path, n):
    async def go():
        for moved in range(1, n):
            async with MemoryStore(str(tmp_path / f"{moved}.db"), Switch(STAMP, 3)) as s:
                for i in range(n):
                    add_by_hand(s.path, f"t{i}", STAMP, [1.0, 0.0, 0.0])
                async with during_a_reembed(s, Stops(STAMP, 4, moved + 2)):   # the first call asks the size
                    assert await found(s.path, Switch(STAMP, 4)) == moved
                    assert await found(s.path, Switch(STAMP, 3)) == n - moved
                    with pytest.raises(EmbeddingError, match="whose vectors here have 4 or 3"):
                        await found(s.path, Switch(STAMP, 5))
                assert await found(s.path, Switch(STAMP, 4)) == n
                with pytest.raises(EmbeddingError, match="whose vectors here have 4"):
                    await found(s.path, Switch(STAMP, 3))
    run(go())


@pytest.mark.parametrize("n", [3, 4, 5])
def test_after_a_reembed_that_stopped_halfway_a_query_may_have_either_size(tmp_path, n):
    s = filled(tmp_path, n)

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match="were not moved"):
                await s.reembed(Falls(STAMP, 4, 2), batch=1)
            for size, count in ((4, 1), (3, n - 1)):
                s.chain = EmbedderChain([Switch(STAMP, size)])
                assert len(await s.recall("one fact", k=9)) == count        # the store that did it
                assert await found(s.path, Switch(STAMP, size)) == count    # and another one
            s.chain = EmbedderChain([Switch(STAMP, 4)])
            with pytest.raises(EmbeddingError, match="whose vectors here have 3"):
                await s.remember("one fact")                                # a new memory: only the most common
            assert await s.reembed(Switch(STAMP, 4)) == n - 1
            assert (await s.remember("one fact")).op == ADD
    run(go())


def test_a_query_in_the_size_of_a_backup_that_wrote_under_the_primarys_stamp(tmp_path):
    s = filled(tmp_path, 4)

    async def go():
        primary, backup = Switch(STAMP, 4), Switch(STAMP, 3)
        async with s:                                # the backup wrote them
            assert await found(s.path, primary, backup) == 4                # the primary's size is not there
            with pytest.raises(EmbeddingError, match="were not moved"):
                await s.reembed(Falls(STAMP, 4, 2), batch=1)
            assert await found(s.path, primary, backup) == 3                # most are still in the backup's size
            assert await found(s.path, primary) == 1                        # without the backup, the primary answers
            assert await found(s.path, primary, Switch(STAMP, 3, up=False)) == 1       # or with the backup down
            assert await found(s.path, primary, HashingEmbedder(8)) == 0    # a new memory would go to the other stamp
            alone = Stops(STAMP, 4, 0)                                      # only counts its calls, down from 0
            assert await found(s.path, alone) == 1 and alone.at == -1       # without a fallback, asked once
            assert await found(s.path, Switch(STAMP, 4, up=False), backup) == 3
    run(go())


def test_a_first_memory_moved_while_a_query_waits_does_not_send_it_to_the_primary(tmp_path):
    s = filled(tmp_path, 4)

    async def go():
        query = Stops(STAMP, 3, 1)
        async with MemoryStore(s.path, EmbedderChain([Switch(STAMP, 4), query])) as asks:
            asking = asyncio.create_task(asks.recall("one fact", k=9))
            await query.reached.wait()
            async with s:
                with pytest.raises(EmbeddingError, match="were not moved"):
                    await s.reembed(Falls(STAMP, 4, 2), batch=1)            # one has the primary's size now
            query.go_on.set()
            assert len(await asking) == 3
    run(go())


@pytest.mark.parametrize("backup", [Switch(STAMP, 3), HashingEmbedder(8)], ids=["same stamp", "another stamp"])
def test_what_the_backup_has_just_saved_is_found_after_a_reembed_that_stopped(tmp_path, backup):
    s = filled(tmp_path, 4)

    async def go():
        async with s:
            with pytest.raises(EmbeddingError, match="were not moved"):
                await s.reembed(Falls(STAMP, 4, 2), batch=1)
            s.chain = EmbedderChain([Switch(STAMP, 4), backup])
            saved = await s.remember("other fact")
            assert saved.memory_id in [h.id for h in await s.recall("other fact", k=9)]
            s.chain = EmbedderChain([Switch(STAMP, 4), Switch(backup.model_id, 3, up=False)])     # the backup is down
            assert len(await s.recall("other fact", k=9)) == 1              # the one already moved
    run(go())


def test_a_memory_that_moves_while_a_query_waits_does_not_make_it_ask_again(tmp_path):
    s = filled(tmp_path, 4)

    async def go():
        async with s:
            add_by_hand(s.path, "moved", STAMP, [1.0, 0.0, 0.0, 0.0])
            query = Stops(STAMP, 3, 1)
            down = Switch(STAMP, 4, up=False)
            async with MemoryStore(s.path, EmbedderChain([down, query])) as other:
                asking = asyncio.create_task(other.recall("one fact", k=9))
                await query.reached.wait()
                for i in range(4):                                          # the most common size is another now
                    add_by_hand(s.path, f"new {i}", STAMP, [1.0, 0.0, 0.0, 0.0])
                query.go_on.set()
                assert len(await asking) == 4 and query.at == 0             # asked once
    run(go())


def test_during_a_reembed_a_size_that_another_program_writes_is_found_too(tmp_path):
    s = filled(tmp_path, 3)

    async def go():
        async with s:
            async with during_a_reembed(s, Stops(STAMP, 4, 3)):
                s.chain = EmbedderChain([Switch(STAMP, 3), Switch(STAMP, 4)])
                assert len(await s.recall("one fact")) == 2     # the first of the chain answers
                add_by_hand(s.path, "from outside", STAMP, [1.0, 0.0, 0.0, 0.0, 0.0])
                s.chain = EmbedderChain([Switch(STAMP, 5)])
                assert [h.text for h in await s.recall("one fact")] == ["from outside"]
    run(go())


def test_during_a_reembed_a_new_memory_with_the_new_size_is_asked_for_once(tmp_path):
    s = filled(tmp_path, 4)

    async def go():
        async with s:
            new = Stops(STAMP, 4, 0)                                        # only counts its calls, down from 0
            async with during_a_reembed(s, Stops(STAMP, 4, 3)):
                s.chain = EmbedderChain([new, HashingEmbedder(8)])
                writing = asyncio.create_task(s.remember("a third fact"))
                await asyncio.sleep(0.05)                                   # it has its vector, and waits
            assert (await writing).model_id == STAMP and new.at == -1
    run(go())


# ---- a failure after the store was closed --------------------------------------------------------------------

class Late(Fixed):
    """An embedder, or a reranker, that waits when `armed`, and then fails."""

    def __init__(self, error):
        super().__init__(TABLE)
        self.error, self.armed, self.reached, self.go = error, None, asyncio.Event(), asyncio.Event()

    async def _work(self, name):
        if self.armed == name:
            self.reached.set()
            await self.go.wait()
            raise self.error

    async def embed(self, texts, kind):
        await self._work(kind)
        return await super().embed(texts, kind)

    async def rerank(self, query, documents):
        await self._work("rerank")
        return [1.0] * len(documents)


@pytest.mark.parametrize("closed", ["closed", "opened again", "open"])
@pytest.mark.parametrize("own_chain", [False, True])
@pytest.mark.parametrize("call, armed", [("remember", "document"), ("recall", QUERY), ("recall", "rerank")])
def test_a_failure_after_a_close_is_a_store_closed_with_the_failure_attached(tmp_path, call, armed, own_chain, closed):
    async def go():
        late = Late(ConnectionError("down"))

        class Raises:                                     # a chain of the user's own may raise anything
            embedders = [late]

            async def embed_from(self, texts, kind, known=None):
                return await late.embed(texts, kind), late.model_id, 0

        s = store(tmp_path, late)
        await s.remember("base")
        if own_chain:
            s.chain = Raises()
        late.armed = armed
        call_it = s.remember("other") if call == "remember" else s.recall("base", reranker=late)
        waiting = asyncio.create_task(call_it)
        await late.reached.wait()
        if closed != "open":
            await s.close()
        if closed == "opened again":
            await s.open()
        late.go.set()
        failure = ConnectionError if own_chain or armed == "rerank" else EmbeddingError
        if closed == "open":
            with pytest.raises(failure):
                await waiting
        else:
            with pytest.raises(StoreClosed) as e:
                await waiting
            assert type(e.value.__cause__) is failure and "down" in str(e.value.__cause__)
        stats, hits = await s.stats(), (await s.get(1))["hits"]
        await s.close()
        assert (stats["active"], hits) == (1, 0)
    run(go())


@pytest.mark.parametrize("call", ["remember", "recall"])
def test_a_store_closed_while_a_failed_call_reads_the_sizes_is_a_store_closed(tmp_path, call):
    async def go():
        down = Switch(STAMP, 3)
        s = MemoryStore(str(tmp_path / "m.db"), down)
        await s.remember("one fact")
        down.up, original, jobs = False, s._db, []

        async def db(fn, *args):
            result = await original(fn, *args)
            jobs.append(fn)
            if len(jobs) == 2:                            # the sizes, read again after the failure
                await s.close()
            return result
        s._db = db
        with pytest.raises(StoreClosed) as e:
            await getattr(s, call)("one fact")
        assert isinstance(e.value.__cause__, EmbeddingError)
    run(go())


def test_a_cancelled_call_stays_cancelled_when_the_store_is_closed(tmp_path):
    async def go():
        late = Late(ConnectionError("down"))
        s = store(tmp_path, late)
        await s.remember("base")
        late.armed = QUERY
        waiting = asyncio.create_task(s.recall("base"))
        await late.reached.wait()
        await s.close()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
    run(go())


# ---- scores and vectors --------------------------------------------------------------------------------------

def test_a_cohere_score_too_long_for_a_float_is_a_value_error(tmp_path):
    async def rerank(**asked):
        return SimpleNamespace(results=[SimpleNamespace(index=0, relevance_score=10 ** 1000)])

    async def go():
        async with store(tmp_path) as s:
            await s.remember("base")
            with pytest.raises(ValueError, match="not finite numbers"):
                await s.recall("base", reranker=CohereReranker(client=SimpleNamespace(rerank=rerank)))
            assert (await s.get(1))["hits"] == 0
    run(go())


@pytest.mark.parametrize("scale", [5e-324, 1e-320, 1e-200, 1e-101, 1e-100, 1e-46, 1e-25, 1e20, 1e39, 1e101, 1e200,
                                   4e307])
def test_only_the_direction_of_a_vector_counts(tmp_path, scale):
    class Scaled:
        model_id = "scaled@2"

        async def embed(self, texts, kind):
            return [[3 * scale, 4 * scale] if kind != QUERY else [3.0, 4.0] for _ in texts]

    expected = _unit([3 * scale / scale, 4 * scale / scale])
    assert np.allclose(_unit([3 * scale, 4 * scale]), expected, rtol=1e-6, atol=0)

    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), EmbedderChain([Scaled(), HashingEmbedder(8)])) as s:
            assert (await s.remember("base")).model_id == "scaled@2"
            assert (await s.recall("base"))[0].distance < 1e-6
    run(go())


def test_the_chain_and_the_store_refuse_the_same_vectors():
    edge = [0.0, -0.0, 5e-324, 1e-300, 1e-160, 1e-46, 1.0, 1e39, 1e160, 1.7e308, float("inf"),
            float("-inf"), float("nan")]
    for vector in [[], *([a] for a in edge), *([a, b] for a in edge for b in edge)]:
        def refused(check):
            try:
                check(vector)
            except (ValueError, EmbeddingError):
                return True
            return False
        assert refused(_checked) == refused(_unit) == (not (np.isfinite(vector).all() and np.any(vector))), vector


def test_an_empty_vector_is_refused_with_a_word():
    with pytest.raises(ValueError, match="cannot store a zero"):
        _unit([])


def test_ordinary_vectors_are_kept_bit_for_bit():
    rng = np.random.default_rng(6)
    for scale in (1e-90, 1e-20, 1.0, 1e18, 1e90):
        v = rng.standard_normal(300) * scale
        assert _unit(v.tolist()).tobytes() == (v / float(np.linalg.norm(v))).astype(np.float32).tobytes()


# ---- the words of the toy embedder ---------------------------------------------------------------------------

@pytest.mark.parametrize("sign", ["\u00ad", "\u200c", "\u200d", "\u200e", "\u200f", "\u2060", "\ufeff", "\u202b",
                                  "\u2069"])
def test_an_invisible_sign_does_not_cut_a_word(sign):
    assert _tokens(f"note{sign}book {sign}one two{sign}") == ["notebook", "one", "two"]


def test_a_mark_after_a_joiner_still_belongs_to_its_word():
    assert _tokens("cafe\u200d\u0301") == ["caf\u00e9"]
    assert _tokens("\u0cb0\u200d\u0ccd\u0caf") == ["\u0cb0\u0ccd\u0caf"]


@pytest.mark.parametrize("sign", ["\u200b", " ", "-", "\u00a0", "\u2028"])
def test_a_space_and_punctuation_still_cut_a_word(sign):
    assert _tokens(f"note{sign}book") == ["note", "book"]


def test_a_sign_after_an_emoji_is_still_not_a_word():
    assert _tokens("ok \U0001f469\u200d\U0001f4bb \u2764\ufe0f done") == ["ok", "done"]


@pytest.mark.parametrize("word", ["caf\u00e9", "\u0130stanbul", "\u1e69", "\ud55c\uad6d", "\u0958"])
def test_the_two_spellings_of_a_letter_are_one_word(word):
    composed, apart = unicodedata.normalize("NFC", word), unicodedata.normalize("NFD", word)
    assert _tokens(word) == _tokens(composed) == _tokens(apart) and len(_tokens(word)) == 1
    assert run(OverlapReranker().rerank(composed, [apart])) == [1.0]


def test_a_text_without_such_signs_keeps_its_toy_vector():
    [v] = run(HashingEmbedder(8).embed(["The client's invoices: caf\u00e9, 30 days!"], "document"))
    assert v == [-0.5, 0.0, -0.5, -0.5, 0.0, 0.0, 0.5, 0.0]                 # what 2.0.5 gives


# ---- what the README says ------------------------------------------------------------------------------------

def test_calibrate_sends_its_texts_together_and_the_store_one_at_a_time(tmp_path):
    asked = []

    class Counts(HashingEmbedder):
        async def embed(self, texts, kind):
            asked.append(len(texts))
            return await super().embed(texts, kind)

    run(calibrate(Counts(), paraphrases=[("a b", "a c")], unrelated=[("d", "e")]))
    assert asked == [4]
    asked.clear()

    async def go():
        async with MemoryStore(str(tmp_path / "m.db"), Counts()) as s:
            assert [(await s.remember(t)).op for t in ("alpha", "beta", "alpha")] == [ADD, ADD, UPDATE]
    run(go())
    assert asked == [1, 1, 1]


# ---- what the cold reading of 2.0.5 found --------------------------------------------------------------------

@pytest.mark.parametrize("closest, duplicates, said", [(0.04, [], True), (0.0407, [], True), (0.149, [], True),
                                                       (0.04, [0.05], True), (0.16, [], False), (0.04, [0.01], False)])
def test_calibrate_says_when_the_default_update_would_drop_a_paraphrase(tmp_path, closest, duplicates, said):
    embedder, groups = by_distance(duplicates=duplicates, paraphrases=[closest, 0.2], unrelated=[0.8])
    result = run(calibrate(embedder, **groups))
    found = re.search(r"update_distance below it too, of (\S+) or less: with the default", result.report())
    assert bool(found) == said and len(result.problems) == (duplicates == [0.05])   # farther than the paraphrase

    async def keep(old, new):
        return new

    async def go():
        update = float(found[1]) if said else (result.suggested_update or 0.15)
        a, b = groups["paraphrases"][0]
        async with MemoryStore(str(tmp_path / "m.db"), embedder, update_distance=update,
                               merge_distance=result.suggested_merge, merger=keep) as s:
            await s.remember(a)
            assert (await s.remember(b)).op == MERGE         # what it says is safe: the new words stay
    run(go())


@pytest.mark.parametrize("then", ["merged", "merged and forgotten", "merged and refused", "merged and moved"])
def test_a_text_that_another_store_rewrites_during_a_reembed_gets_its_own_vector(tmp_path, then):
    vectors = {"base": [1.0, 0.0], "detail": [0.8, 0.6], "both": [0.0, 1.0], "far": [-1.0, 0.0]}

    async def merge(old, new):
        if then == "merged and moved":                       # the other store has the new embedder already
            agent.chain = EmbedderChain([Fixed(vectors, "new")])
        return "both"

    class Moves(Fixed):
        asked = 0

        async def embed(self, texts, kind):
            self.asked += 1
            answer = await super().embed(texts, kind) if texts != ["both"] or then != "merged and refused" else None
            if self.asked == 1:                              # the vectors are ready: now the other store writes
                await agent.remember("detail")
                if then == "merged and forgotten":
                    await agent.forget(1)
            return answer

    path = str(tmp_path / "m.db")
    agent = MemoryStore(path, Fixed(vectors, "old"), merger=merge)

    async def go():
        async with agent, MemoryStore(path, Fixed(vectors, "old")) as s:
            await agent.remember("base")
            await agent.remember("far")
            new = Moves(vectors, "new")
            if then == "merged and refused":
                with pytest.raises(EmbeddingError, match="1 of 2 memories were not moved to new: ids 1"):
                    await s.reembed(new)
            else:
                assert await s.reembed(new) == (2 if then == "merged" else 1)
                assert new.asked == (2 if then == "merged" else 1)
            s.chain = EmbedderChain([Fixed(vectors, "new")])
            hits = [(h.text, h.distance) for h in await s.recall("both")]
            assert hits == ([("both", 0.0), ("far", 1.0)] if then in ("merged", "merged and moved")
                            else [("far", 1.0)])
    run(go())


@pytest.mark.parametrize("refused", [False, True])
def test_a_memory_that_another_store_forgets_during_a_reembed_is_left_alone(tmp_path, refused):
    s = filled(tmp_path, 2)

    class Forgets(Switch):
        async def embed(self, texts, kind):
            if "t0" in texts:
                async with MemoryStore(s.path, Switch(STAMP, 3)) as other:
                    await other.forget(1)
                if refused:
                    raise ConnectionError("refused")
            return await super().embed(texts, kind)

    async def go():
        async with s:
            assert await s.reembed(Forgets("new@4", 4), batch=1) == 1       # and no error: nothing was left behind
            assert (await s.get(1))["model_id"] == STAMP
            assert (await s.stats())["by_model"] == {"new@4": 1}
    run(go())


def test_a_reembed_ends_when_the_file_itself_skips_a_write(tmp_path):
    s = filled(tmp_path, 2)
    sql(s.path, "CREATE TRIGGER skip BEFORE UPDATE ON memories WHEN OLD.id = 1 BEGIN SELECT RAISE(IGNORE); END")
    new = Stops("new@4", 4, 0)                                              # only counts its calls

    async def go():
        async with s:
            await asyncio.wait_for(s.reembed(new), 5)
    run(go())
    assert new.at == -1


@pytest.mark.parametrize("scale", [1e-310, 1e-200, 1e-160, 1.0, 1e200])
def test_a_vector_the_chain_accepts_is_stored_when_numpy_raises(tmp_path, scale):
    async def go():
        with np.errstate(all="raise"):
            async with MemoryStore(str(tmp_path / "m.db"), Fixed({"base": [3 * scale, 4 * scale]})) as s:
                assert (await s.remember("base")).op == ADD
                assert (await s.recall("base"))[0].distance == 0
    run(go())
