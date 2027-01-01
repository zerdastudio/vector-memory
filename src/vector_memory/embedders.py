"""Embedders, and the chain that falls back from one to the next.

Vectors from two different models live in two different spaces: comparing them gives numbers that look fine and
mean nothing. So every vector this library produces carries the id of the model that actually made it (a
"stamp"), and the store only ever compares vectors with the same stamp.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import logging
import math
import sys
import unicodedata
from collections.abc import Mapping, Set
from typing import Any, Protocol

import numpy as np

log = logging.getLogger("vector_memory")

DOCUMENT = "document"   # text being stored
QUERY = "query"         # text being searched for (some models embed the two differently)


class EmbeddingError(Exception):
    """Every embedder in the chain failed."""


class Embedder(Protocol):
    # Names the vector space: model and dimensions. If it changes while `embed` is working, nobody can say which of the
    # two made the vectors: the chain asks again, once, and then counts the embedder as failed.
    model_id: str

    async def embed(self, texts: list[str], kind: str) -> list[list[float]]: ...


def _in_order(data: list) -> list:
    """The rows of a reply in the order of the texts. A vector next to the wrong text is an error that nothing shows
    later, so indexes that contradict the order of the reply, and do not give a whole one, are refused. An empty place
    is never guessed: 1, 2 and an empty one are "b, c, a" for who counts from 0, and "a, b, c" for who counts from 1."""
    indexes = [_index(d) for d in data]
    given = [i for i in indexes if i is not None]
    if len(set(given)) == len(data):
        return [d for _, d in sorted(zip(indexes, data), key=lambda pair: pair[0])]
    if len(set(given)) < 2 and len(given) in (0, len(data)):
        return data   # no index, or the same one everywhere: they say nothing, and the order of the reply is all there is
    if len(given) == len(data) - 1 and all(i in (None, n) for n, i in enumerate(indexes)):
        # one is empty, and the others agree with the order of the reply: counting
        # from 0 there is one order only. Two empty ones could have changed places
        return data
    raise EmbeddingError(f"the indexes of the reply do not say which text each vector is for: {indexes!r:.80}")


def _index(row) -> int | None:
    index = getattr(row, "index", None)
    try:
        whole = int(index)   # exact: a long integer would lose its last digits as a float
        fits = whole >= 0 and not isinstance(index, bool) and (isinstance(index, str) or whole == index)
        return whole if fits else None
    except (TypeError, ValueError, OverflowError):   # empty, or not a number
        return None


class OpenAIEmbedder:
    """OpenAI's embeddings API, or any compatible endpoint (`base_url`), with optional shortened `dimensions`."""

    def __init__(self, model: str = "text-embedding-3-small", *, api_key: str | None = None,
                 base_url: str | None = None, dimensions: int | None = None, client: Any = None):
        self.model = model
        self.dimensions = dimensions
        self.model_id = f"{model}@{dimensions or 'native'}"
        if client is None:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=1)
        self._client = client
        self._served: str | None = None     # the model named in the last reply that named one
        self._odd_sizes: set[int] = set()   # sizes other than `dimensions` already warned about

    async def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        extra = {"dimensions": self.dimensions} if self.dimensions else {}
        reply = await self._client.embeddings.create(model=self.model, input=texts, **extra)
        data = _in_order(list(reply.data))
        self._warn(getattr(reply, "model", None), [d.embedding for d in data])
        return [d.embedding for d in data]    # as they came: the chain refuses what is not a list of numbers

    def _warn(self, served, vectors) -> None:
        """The stamp says what was asked for. When the reply says something else, the log does."""
        if isinstance(served, str) and served:
            if self._served not in (None, served):
                log.warning("%s was answered by %s, and before by %s: if they are two models, their vectors cannot be "
                            "compared, and they have the same stamp", self.model_id, served, self._served)
            self._served = served
        if self.dimensions:
            for size in {len(v) for v in vectors if isinstance(v, (list, tuple))} - {self.dimensions} - self._odd_sizes:
                self._odd_sizes.add(size)
                log.warning("%s asked for %d dimensions and got %d: the endpoint ignores them, and the stamp does not "
                            "say the real size", self.model_id, self.dimensions, size)


_STOP = frozenset(
    "a an the is are was were be been to of and or in on at for with by it its this that as from i you he she we "
    "they my your our their me us them do does did not no so if then than but into about".split())


# They shape a word, or say which way it runs or where it may be broken: they are written inside words, and are neither
# a space nor punctuation. The zero-width space (U+200B) is not here: it does separate words.
_INVISIBLE = dict.fromkeys([0x00AD, 0x061C, 0x180E, *range(0x200C, 0x2010), *range(0x202A, 0x202F), 0x2060,
                            *range(0x2066, 0x206A), 0xFEFF])


def _tokens(text: str) -> list[str]:
    out, chars = [], [" "]
    text = unicodedata.normalize("NFC", text.translate(_INVISIBLE).lower())   # an accented letter has two spellings
    # letters, digits and the marks on them, which some alphabets write vowels with; everything else separates words,
    # and so does a mark on something else (the invisible one after an emoji)
    for c in text:
        chars.append(c if c.isalnum() or (unicodedata.category(c)[0] == "M" and chars[-1] != " ") else " ")
    for word in "".join(chars).split():
        if word in _STOP:
            continue
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        out.append(word)
    return out


class HashingEmbedder:
    """A bag-of-words embedder: offline, deterministic, free. For tests and demos only.

    Texts that share words usually come out close, and that is all it knows: "car" and "automobile" are as far apart
    as "car" and "banana". Not always: every word adds or takes 1 in one of `dims` places, and two words that fall in
    the same place can cancel out, more often with few `dims`. A real model is what puts paraphrases close together,
    and `calibrate` is how you check it.
    """

    def __init__(self, dims: int = 256, *, name: str = "hashing-bow"):
        self.dims = dims
        self.model_id = f"{name}@{dims}"

    def _one(self, text: str) -> list[float]:
        v = [0.0] * self.dims
        for tok in _tokens(text):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
            v[h % self.dims] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        return [self._one(t) for t in texts]


# They can be iterated too, but they are not lists: a set has no order, and a mapping gives its keys.
_NOT_LISTS = (str, bytes, bytearray, memoryview, Mapping, Set)


def _is_number(x) -> bool:
    # float() takes "1.5" and True too, and drops the imaginary half of numpy's complex numbers
    if isinstance(x, (np.generic, np.ndarray)):
        return x.dtype.kind in "iuf"
    return not isinstance(x, (str, bytes, bytearray, bool))


def _said(e: BaseException) -> str:
    try:
        return str(e)
    except Exception:   # an exception that cannot be printed is still only a failure of its embedder
        return "(an error that cannot be printed)"


def _unit(vector) -> np.ndarray:
    """The vector as the store keeps it: one of length 1, in float32."""
    v = np.asarray(vector, dtype=np.float64)   # in float32 the squares of very small numbers lose their digits
    if v.ndim != 1:   # a chain of the user's own may give anything
        raise EmbeddingError(f"an array of {v.ndim} dimensions instead of one vector")
    with np.errstate(all="ignore"):   # whatever numpy is told to raise: the chain has accepted this vector
        norm = float(np.linalg.norm(v))
    if v.size and not 1e-100 < norm < 1e100:   # here the squares are lost in float64 too: measure it by its largest
        with np.errstate(all="ignore"):        # zeros, and what is not finite, become NaN
            v = v / np.abs(v).max()
            norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("cannot store a zero or non-finite vector")
    return (v / norm).astype(np.float32)


def _checked(vector) -> list[float]:
    if isinstance(vector, _NOT_LISTS):
        raise EmbeddingError(f"a {type(vector).__name__} instead of a list of numbers")
    vector = list(vector)
    if not all(_is_number(x) for x in vector):
        raise EmbeddingError("a vector with values that are not numbers")
    values = [float(x) for x in vector]
    if not all(math.isfinite(x) for x in values):
        raise EmbeddingError("a vector with values that are not finite")
    try:
        with np.errstate(all="ignore"):
            _unit(values)   # as the store will keep it: only its direction counts, not how small or large it is
    except ValueError:
        raise EmbeddingError("an empty vector, or one of zeros") from None
    return values


# Up to Python 3.12 an `asyncio.TaskGroup` with a failed child leaves `cancelling()` one too high on the task it ran in
_COUNT_IS_WRONG = sys.version_info < (3, 13)

# What cancels a task as a part of its own work, and is no request to stop it
_MACHINERY = ("asyncio.taskgroups", "asyncio.timeouts", "anyio.")


class _Calling(asyncio.Task):
    """The task of an embedder, that knows who cancels it. `stopped`: someone who wants it to end, not a TaskGroup or a
    timeout at work inside it. `just_now`: in this turn of the loop, or in the one before."""
    stopped = just_now = False

    def cancel(self, msg=None):
        if not sys._getframe(1).f_globals.get("__name__", "").startswith(_MACHINERY):
            self.stopped = self.just_now = True
            loop = self.get_loop()
            loop.call_soon(loop.call_soon, self._later)
        return super().cancel(msg)

    def _later(self):
        self.just_now = False

    def pass_on(self):
        """A cancellation of the caller's. At the end of `asyncio.run`, or when a service stops, every task is
        cancelled at once, this one too: a second time would cut its cleanup."""
        if not self.just_now:
            super().cancel()


def _from_anyio(e: asyncio.CancelledError) -> bool:
    return bool(e.args) and str(e.args[0]).startswith(("Cancelled by cancel scope", "Cancelled via cancel scope"))


async def _end_cancelled(cause: BaseException | None = None):
    """Raise the caller's cancellation again, after someone took it. A scope of anyio knows its own by the message, and
    sends it again at the next turn of the loop: it comes out here, or a new one does."""
    await asyncio.sleep(0)
    raise asyncio.CancelledError() from cause


async def _in_scope(scope, work):
    with scope:
        return await work()   # if the scope is cancelled, nothing: the caller has its own CancelledError


async def _reply_apart(embedder: Embedder, texts: list[str], kind: str):
    """`_reply` where a TaskGroup inside the embedder can pass for a cancellation by the caller. The embedder runs in a
    task apart, so a cancellation that arrives here is the caller's. It is passed on, if the task has not had it
    already. A scope of anyio repeats its own until the task ends, and spares a shielded cleanup, as that of an HTTP
    client: it cannot see a shield in another task, so the embedder has a scope of its own, and that one is cancelled.
    What the embedder writes in context variables is there for the caller."""
    async def ask():
        return await embedder.embed(list(texts), kind)
    before = asyncio.current_task().cancelling()
    context = contextvars.copy_context()
    anyio = sys.modules.get("anyio")   # never imported here: without it, no scope of its can be around the call
    scope = anyio.CancelScope() if anyio else None
    asking = _Calling(_in_scope(scope, ask) if scope else ask(), context=context)
    cancelled = None
    while not asking.done():
        try:
            await asyncio.wait({asking})
        except asyncio.CancelledError as e:
            if scope and _from_anyio(e):
                scope.cancel()
            else:
                asking.pass_on()
            cancelled = cancelled or e
    for var, value in context.items():
        if var.get(asking) is not value:   # `asking`: a default that no variable holds
            var.set(value)
    failure = None if asking.cancelled() else asking.exception()   # read, or asyncio reports it as never retrieved
    if cancelled is not None:
        raise cancelled from failure
    if asyncio.current_task().cancelling() > before:   # asked, and not delivered yet
        await _end_cancelled(failure)
    if asking.cancelled():
        if asking.stopped and asking.cancelling():   # the embedder cancelled its own task: that is the caller's
            raise asyncio.CancelledError()
        raise EmbeddingError("a request of its own was cancelled")
    if failure is not None:
        raise failure
    return asking.result()


async def _reply(embedder: Embedder, texts: list[str], kind: str):
    """What one embedder answers. It gets a list of its own: one that changes it does not change what the next
    embedder is asked, nor how many vectors are expected.

    `cancelling()` counts the cancellations of this task. A new one is the caller's, and it goes on whatever the
    embedder made of it. A CancelledError with none new is a request of the embedder's own: a failure like another.
    Up to Python 3.12 that count cannot be trusted: see `_reply_apart`."""
    if _COUNT_IS_WRONG:
        return await _reply_apart(embedder, texts, kind)
    task = asyncio.current_task()
    if task.cancelling():   # one asked and not delivered yet is the caller's: it arrives here
        await asyncio.sleep(0)
    before = task.cancelling()
    reply = failure = None
    try:
        reply = await embedder.embed(list(texts), kind)
    except asyncio.CancelledError as e:
        if task.cancelling() > before:
            raise
        failure = EmbeddingError("a request of its own was cancelled")
        failure.__cause__ = e
    except Exception as e:
        failure = e
    if task.cancelling() > before:
        await _end_cancelled(failure)
    if failure is not None:
        raise failure
    return reply


class EmbedderChain:
    """Tries each embedder in order and returns the vectors with the stamp of the one that answered.

    A reply that is not a list, or with the wrong number of vectors, vectors of uneven length, or a vector that is
    not a list of finite numbers with some length to it counts as a failure, and the next embedder is tried: a
    broken answer would end up stored next to text it does not describe. So does a reply whose size differs from the
    size `known` for its stamp (a store passes the sizes it already holds): two sizes under one stamp cannot be
    compared. A tuple in `known` allows more than one size. An embedder whose `model_id` changed while it was answering
    is asked once more, and if it changes again it has failed: the stamp would not say which model made the vectors.
    """

    def __init__(self, embedders: list[Embedder]):
        if not embedders:
            raise ValueError("the chain needs at least one embedder")
        self.embedders = list(embedders)

    @property
    def primary(self) -> str:
        return self.embedders[0].model_id

    async def embed(self, texts: list[str], kind: str = DOCUMENT) -> tuple[list[list[float]], str]:
        vectors, model_id, _ = await self.embed_from(texts, kind)
        return vectors, model_id

    async def embed_from(self, texts: list[str], kind: str = DOCUMENT,
                         known: dict[str, int | tuple[int, ...]] | None = None
                         ) -> tuple[list[list[float]], str, int]:
        """Like `embed`, plus the position in the chain of the embedder that answered (0: the primary)."""
        errors = []
        for position, embedder in enumerate(self.embedders):
            try:
                try:
                    stamp = embedder.model_id
                except Exception:   # some know it only when they have answered
                    stamp = None
                reply = await _reply(embedder, texts, kind)
                if stamp is not None and embedder.model_id != stamp:   # a first name is not a change
                    stamp = embedder.model_id
                    reply = await _reply(embedder, texts, kind)
                    if embedder.model_id != stamp:
                        raise EmbeddingError(f"its model_id changed twice while it was answering, the last time from "
                                             f"{stamp} to {embedder.model_id}")
                if isinstance(reply, _NOT_LISTS):
                    raise EmbeddingError(f"a {type(reply).__name__} instead of a list of vectors")
                vectors = [_checked(v) for v in reply]
                if len(vectors) != len(texts):
                    raise EmbeddingError(f"{len(vectors)} vectors for {len(texts)} texts")
                if len({len(v) for v in vectors}) > 1:
                    raise EmbeddingError("vectors of uneven length")
                expected = (known or {}).get(embedder.model_id)
                allowed = expected if isinstance(expected, tuple) else (expected,)
                if vectors and expected is not None and len(vectors[0]) not in allowed:
                    raise EmbeddingError(f"vectors of {len(vectors[0])} numbers under the stamp {embedder.model_id}, "
                                         f"whose vectors here have {' or '.join(map(str, allowed))}")
                if position and embedder.model_id == self.primary:
                    log.warning("embedded with fallback #%d under the primary's own stamp %s: its vectors are "
                                "compared with the primary's as if the same model made them", position,
                                embedder.model_id)
                elif position:
                    log.warning("embedded with fallback %s: its vectors are only compared with its own",
                                embedder.model_id)
                return vectors, embedder.model_id, position
            except Exception as e:
                errors.append(f"{embedder.model_id}: {type(e).__name__}: {_said(e)}")
                log.warning("embedder %s failed: %s", embedder.model_id, _said(e))
        raise EmbeddingError("every embedder failed: " + "; ".join(errors))
