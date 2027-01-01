"""The memory store: SQLite rows, unit vectors, and a decision for every new memory."""
from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import logging
import math
import os
import random
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Protocol
from urllib.parse import parse_qs, unquote

import numpy as np

from .embedders import DOCUMENT, QUERY, Embedder, EmbedderChain, EmbeddingError, _unit

log = logging.getLogger("vector_memory")

ADD, UPDATE, MERGE = "add", "update", "merge"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY,
    text        TEXT    NOT NULL,
    model_id    TEXT    NOT NULL,   -- the stamp: which model made the vector
    dims        INTEGER NOT NULL,
    vector      BLOB    NOT NULL,   -- float32, unit length
    confidence  REAL    NOT NULL,
    hits        INTEGER NOT NULL DEFAULT 0,
    status      TEXT    NOT NULL DEFAULT 'active',   -- active | forgotten
    created     REAL    NOT NULL,
    updated     REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS memories_space ON memories (model_id, status);
CREATE TABLE IF NOT EXISTS history (
    id          INTEGER PRIMARY KEY,
    memory_id   INTEGER NOT NULL,
    text        TEXT    NOT NULL,   -- the text as it was before the change
    reason      TEXT    NOT NULL,
    ts          REAL    NOT NULL
);
"""

# Every call asks this, and the index answers it without reading a memory.
_SIZES = "SELECT model_id, dims, COUNT(*) FROM memories WHERE status = 'active' GROUP BY model_id, dims"
_SIZES_INDEX = "CREATE INDEX IF NOT EXISTS memories_sizes ON memories (status, model_id, dims)"

Merger = Callable[[str, str], Awaitable[str]]

_UPDATE = 0.15   # the default update_distance; `calibrate` says when a threshold it suggests does not go with it
_ASKS = 4       # how many times a call asks for its vector, at most, if the sizes in the file change while it waits
_PATIENCE = 3   # calls in a row that a reembed sees fail before it checks that the embedder answers at all
_SAMPLES = 8    # texts it checks that with, when none has been answered yet: the shortest ones, and some at random
_AGAIN = 3      # how many times a reembed moves a memory that another store has put back in an old space, at most


class StoreClosed(RuntimeError):
    """The store was closed while a call was waiting for it. Open it again to go on."""


def _fraction(name: str, value) -> float:
    # NaN and the infinities fail the comparison too, and an integer of any length can be compared
    if not (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
            and 0 <= value <= 1):
        raise ValueError(f"{name} must be a number from 0 to 1, not {value!r}")
    return float(value)


@functools.cache
def _reads_uris() -> bool:
    """Whether SQLite is built to read a name that begins with "file:" as a URI (Debian's is), or as the name of a file
    like any other. The question opens nothing and makes nothing: the name is too long for a file, and there is no
    such vfs."""
    try:
        sqlite3.connect(f"file:{'x' * 9999}?vfs=no-such-vfs").close()
    except sqlite3.Error as e:
        return "vfs" in str(e)
    return False


def _fixed(path) -> str:
    """The path of the file, whatever the working directory is later. Memory and a temporary file have no path. A name
    that begins with "file:" has to wait for `_fixed_file`."""
    name = os.fsdecode(path)
    if name.startswith("file:") or name in ("", ":memory:") or os.path.isabs(name):
        return name
    return os.path.join(os.getcwd(), name)


def _there(folder: str, name: str) -> str:
    if not folder:   # the directory of today would be another one, and may have a file with this name
        raise FileNotFoundError(f"the working directory was gone when the store was made, and {name!r} depends on it")
    return folder


def _fixed_file(name: str, folder: str) -> str:
    """The same for a name that begins with "file:", in the working directory that there was. It asks SQLite, so it runs
    on the database thread."""
    if not _reads_uris():
        return os.path.join(_there(folder, name), name)
    end = min((i for i in (name.find("?"), name.find("#")) if i >= 0), default=len(name))
    file, rest = name[len("file:"):end], name[end:]
    asked = parse_qs(rest.partition("#")[0][1:])
    plain = unquote(file).partition("\0")[0]   # where the name ends for SQLite
    if (plain in ("", ":memory:") or plain.startswith("/") or os.path.splitdrive(plain)[0]
            or asked.get("mode", [""])[-1] == "memory" or asked.get("vfs", [""])[-1] == "memdb"):   # the last one counts
        return name
    return f"{Path(_there(folder, name)).as_uri().rstrip('/')}/{file}{rest}"


def _plain_id(memory_id):
    # sqlite3 takes a numpy integer for a blob
    return int(memory_id) if isinstance(memory_id, np.integer) else memory_id


def _fits(known: dict, model_id: str, size: int) -> bool:
    allowed = known.get(model_id)
    return allowed is None or size in (allowed if isinstance(allowed, tuple) else (allowed,))


def _ranges_of(ids: list[int], among: list[int]) -> str:
    """The ids, with a dash where none of `among` is left out: 3, 7-12."""
    wanted, runs, last = set(ids), [], None
    for i in among:
        if i in wanted:
            if last is None:
                runs.append([i, i])
            runs[-1][1] = i
        last = i if i in wanted else None
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


class Reranker(Protocol):
    async def rerank(self, query: str, documents: list[str]) -> list[float]: ...


@dataclass
class Decision:
    op: str                      # add | update | merge
    memory_id: int
    text: str                    # the memory's text after the decision
    model_id: str
    distance: float | None       # to the nearest memory in the same space; None when there was none
    neighbor_id: int | None


@dataclass
class Hit:
    id: int
    text: str
    distance: float              # cosine distance: 0 same direction, 1 unrelated, 2 opposite
    confidence: float
    model_id: str
    score: float | None = None   # the reranker's score, when one was used


def _distances(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Cosine distances between unit vectors: half the square of what separates them. `calibrate` measures with this
    too. Unlike a matrix product, it gives a row the same number whatever rows are beside it, and 0 to a vector and
    itself. The sum is in float64 and the result in float32: two pairs at the same distance stay equal, and
    `calibrate` does not find a gap in their last digit."""
    out = np.empty(len(matrix), dtype=np.float32)
    for i in range(0, len(matrix), 256):   # in blocks that stay in the processor's cache
        apart = matrix[i:i + 256] - vector
        out[i:i + 256] = np.square(apart, out=apart).sum(axis=1, dtype=np.float64)
    return np.clip(out / 2, 0.0, 2.0)


class MemoryStore:
    """Long-term memory for an agent.

    `remember` embeds a text and compares it with the nearest active memory made by the same model:
    - closer than `update_distance`: the same thing said again. The old memory is reinforced (confidence up),
      its text is kept;
    - closer than `merge_distance`: the same subject, framed differently. With a `merger` (usually an LLM call)
      the two texts become one, and the old text goes to the history; without one, the new text is added;
    - otherwise: something new, added.

    The thresholds depend on the embedding model. The defaults are a starting point, not a truth: measure yours
    with `calibrate`.

    Nothing is ever deleted: `forget` marks a memory, and every text that a merge replaced stays in `history`.
    All database work runs on one thread, so reads and writes never interleave.

    A store is open or closed, never in between. What a call has already started in the database is finished before
    the connection closes, even if that call was cancelled. One event loop at a time: when an `asyncio.run` has
    ended, the same store works in the next one.

    A vector space is a stamp and a size: the store only compares vectors that share both, and it refuses a
    vector whose size differs from the one its stamp already has here (the chain then tries the next embedder).
    When the file has two sizes under one stamp (a `reembed` that is running, or that stopped halfway), a new memory
    has to have the most common one, and a query may have any of them: it finds the memories of its own size. In a
    chain with a fallback, a query goes first where a new memory would go.
    """

    def __init__(self, path: str, embedder: Embedder | EmbedderChain, *, update_distance: float = _UPDATE,
                 merge_distance: float = 0.30, merger: Merger | None = None, reinforce: float = 0.05,
                 clock: Callable[[], float] = time.time):
        if not 0 <= update_distance < merge_distance <= 2:
            raise ValueError("need 0 <= update_distance < merge_distance <= 2")
        self.path = _fixed(path)   # a later change of working directory must not open another file
        # for a name that begins with "file:", until the first opening fixes it; empty: there was none
        self._folder = None
        if self.path.startswith("file:"):
            try:
                self._folder = os.getcwd()
            except OSError:   # deleted: a whole path and a memory do not need it
                self._folder = ""
        self.chain = embedder if isinstance(embedder, EmbedderChain) else EmbedderChain([embedder])
        self.update_distance = update_distance
        self.merge_distance = merge_distance
        self.merger = merger
        self.reinforce = _fraction("reinforce", reinforce)
        self._clock = clock
        # The connection and its thread: both set (open) or both None (closed).
        self._conn: sqlite3.Connection | None = None
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        # The last job of a connection that is going away, and its thread: the next connection waits for it.
        self._ending: tuple[concurrent.futures.Future, concurrent.futures.ThreadPoolExecutor] | None = None
        # A running reembed: the stamp it writes and the sizes that stamp has meanwhile, the new one first (None: the
        # new one is not known yet).
        self._moving: tuple[str, tuple[int, ...] | None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._write_lock = asyncio.Lock()   # held by every write, and by opening and closing

    # ---- plumbing -------------------------------------------------------------------------------------------

    def _enter_loop(self) -> None:
        """An asyncio lock belongs to the loop that first waited on it, so a new loop gets a new lock."""
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop, self._write_lock = loop, asyncio.Lock()

    async def _db(self, fn, *args):
        """Run `fn(conn, *args)` on the database thread. The job carries its connection, so a `close` queued after
        it cannot take it away. A job that fails is rolled back, or the next one would commit its half."""
        conn, pool = self._conn, self._pool
        if conn is None:
            raise StoreClosed("the store is closed")

        def job():
            try:
                return fn(conn, *args)
            except BaseException:
                conn.rollback()
                raise
        return await asyncio.get_running_loop().run_in_executor(pool, job)

    def _still_open(self, conn: sqlite3.Connection, failure: Exception | None = None) -> None:
        """For a call that has waited (for an embedder, a reranker or the write lock): if the store was closed
        meanwhile, the call ends here, even when another one has opened the store again. `failure`: how the waiting
        ended, if it was with an error."""
        if self._conn is not conn:
            raise StoreClosed("the store was closed while this call was waiting") from failure

    def _connect(self) -> sqlite3.Connection:
        if self._folder is not None:
            self.path, self._folder = _fixed_file(self.path, self._folder), None
        conn = sqlite3.connect(self.path)
        try:
            conn.executescript(_SCHEMA)
            conn.commit()
            try:
                conn.execute("PRAGMA busy_timeout = 0")      # not worth waiting for
                conn.execute(_SIZES_INDEX)
            except sqlite3.OperationalError as e:   # a file that cannot be written, or not now: slower, not wrong
                log.debug("no index on the vector sizes: %s", e)
            finally:
                conn.execute("PRAGMA busy_timeout = 5000")   # what sqlite3.connect sets
            self._load_dims(conn, warn=True)
        except BaseException:
            conn.close()
            raise
        return conn

    def _load_dims(self, conn, warn: bool = False) -> dict[str, list[int]]:
        """The vector sizes of each stamp in this file, the most common first."""
        sizes: dict[str, list[tuple[int, int]]] = {}
        for model_id, dims, count in conn.execute(_SIZES):
            sizes.setdefault(model_id, []).append((count, dims))
        for model_id, found in sizes.items():
            if warn and len(found) > 1:
                log.warning("%s has vectors of %s sizes in this file: only the most common is used for a new memory, "
                            "and a recall finds only the memories of its own size; run reembed",
                            model_id, sorted(d for _, d in found))
        return {model_id: [d for _, d in sorted(found, reverse=True)] for model_id, found in sizes.items()}

    async def _known_dims(self, reading: bool = False) -> dict[str, int | tuple[int, ...]]:
        """Read from the file every time: a copy kept here could go stale after an error or a cancellation.

        A new memory has to have one size: the most common, or the new one while a reembed of this store changes it. A
        query may have any that its stamp has in the file, whoever is moving the memories or was stopped halfway: it
        finds the ones already moved, or the ones still to move. While a reembed of this store does not know the new
        size yet, a query of any size goes through."""
        return await self._db(self._sizes_now, reading)

    def _sizes_now(self, conn, reading: bool) -> dict[str, int | tuple[int, ...]]:
        found = self._load_dims(conn)
        stamp, moving = self._moving or (None, None)
        if not reading:
            known = {model_id: sizes[0] for model_id, sizes in found.items()}
            return known if moving is None else {**known, stamp: moving[0]}
        if moving is not None:
            found[stamp] = [*moving, *found.get(stamp, [])]
        elif stamp is not None:
            found.pop(stamp, None)
        # in order: how many memories have each size is not a change
        every = {model_id: tuple(sorted(set(sizes), reverse=True)) for model_id, sizes in found.items()}
        return {model_id: sizes if len(sizes) > 1 else sizes[0] for model_id, sizes in every.items()}

    def _overtaken(self, known: dict, now: dict, position: int | None) -> bool:
        """Whether an embedder asked before the one that answered (any of them, for None: nobody did) had to give a
        size that is no longer the one its stamp has: it may have been refused for nothing."""
        return any(known.get(e.model_id) != now.get(e.model_id)
                   for e in getattr(self.chain, "embedders", ())[:position])

    async def _asked_first(self, known: dict) -> dict:
        """The sizes to ask a query with. When the chain has a fallback, a new memory goes to the first embedder that
        gives the most common size of its stamp, and a query has to look there first."""
        stamps = [e.model_id for e in getattr(self.chain, "embedders", ())]
        moving = self._moving and self._moving[0]
        split = {m for m in known if len(stamps) > 1 and isinstance(known[m], tuple) and m != moving}
        if not split:
            return known
        written = await self._known_dims()
        return {**known, **{m: written[m] for m in split if m in written}}

    async def open(self) -> "MemoryStore":
        self._enter_loop()
        if self._conn is None:
            async with self._write_lock:   # two calls at once open one connection, not two
                if self._conn is None:
                    await self._start()
        return self

    @staticmethod
    async def _finished(job: concurrent.futures.Future) -> None:
        """Wait for a job of the database thread. A cancellation stops the waiting and not the job, whose error then
        has nobody to go to: it is read here, or asyncio would log it."""
        waiter = asyncio.wrap_future(job)
        waiter.add_done_callback(lambda w: w.cancelled() or w.exception())
        await asyncio.wait([waiter])

    async def _ended(self) -> concurrent.futures.Future:
        """Wait for the connection that is going away and for its thread. Returns its last job."""
        last, pool = self._ending
        await self._finished(last)
        self._ending = None
        pool.shutdown(wait=True)   # its queue is empty by now: this does not block
        return last

    async def _start(self) -> None:
        """Connect on a new thread. If it fails or is cancelled, the store stays closed."""
        if self._ending is not None:   # a cancelled open or close may still be finishing: one thread at a time
            await self._ended()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="vector-memory")

        def discard() -> None:         # queued after `_connect`, on the same thread
            if opening.exception() is None:
                opening.result().close()

        opening = pool.submit(self._connect)
        try:
            await self._finished(opening)
            conn = opening.result()
        except BaseException:
            self._ending = (pool.submit(discard), pool)
            pool.shutdown(wait=False)
            raise
        self._conn, self._pool = conn, pool

    async def close(self) -> None:
        """Waits for the writes in flight, then closes. A call still waiting for the store gets StoreClosed.

        Cancelled while it waits for a write, it leaves the store open. Cancelled later, the store is closed, and
        the connection finishes closing on its thread."""
        self._enter_loop()
        async with self._write_lock:
            if self._conn is not None:
                conn, pool = self._conn, self._pool
                self._conn = self._pool = None
                self._ending = (pool.submit(conn.close), pool)   # after everything already queued
                pool.shutdown(wait=False)
            if self._ending is not None:
                (await self._ended()).result()

    async def __aenter__(self):
        return await self.open()

    async def __aexit__(self, *exc):
        await self.close()

    def _space(self, conn, model_id: str, dims: int) -> tuple[list[tuple], np.ndarray | None]:
        rows = conn.execute(
            "SELECT id, text, confidence, vector FROM memories WHERE model_id = ? AND dims = ? AND status = 'active'",
            (model_id, dims)).fetchall()
        if not rows:
            return [], None
        matrix = np.vstack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        return rows, matrix

    def _spaces(self, conn, here: tuple[str, int] | None = None) -> list[tuple[str, str, int, int]]:
        """Name, stamp, size and active memories of each space. The name is the stamp, plus the size when one stamp
        has two (`here`, a stamp and a size, counts as one even without memories). No two spaces have the same name:
        if that one is already the stamp of another space, it gets an apostrophe."""
        rows = conn.execute(_SIZES).fetchall()
        spaces = {(m, d) for m, d, _ in rows} | ({here} if here else set())
        stamps = [m for m, _ in spaces]
        named = []
        for m, d, c in rows:
            name = m
            if stamps.count(m) > 1:
                name = f"{m} ({d} numbers)"
                while name in stamps:
                    name += "'"
            named.append((name, m, d, c))
        return named

    def _other_spaces(self, conn, model_id: str, dims: int) -> dict[str, int]:
        here = (model_id, dims)
        return {name: c for name, m, d, c in self._spaces(conn, here) if (m, d) != here}

    # ---- writing --------------------------------------------------------------------------------------------

    async def _embed_to_write(self, text: str, known: dict) -> tuple[np.ndarray, str]:
        """The vector and its stamp. The size is checked here too: a chain of the user's own may not look at `known`."""
        vectors, model_id, _ = await self.chain.embed_from([text], DOCUMENT, known)
        vector = _unit(vectors[0])
        if known.get(model_id, len(vector)) != len(vector):
            raise EmbeddingError(f"vectors of {len(vector)} numbers under the stamp {model_id}, whose vectors here "
                                 f"have {known[model_id]}")
        return vector, model_id

    async def remember(self, text: str, *, confidence: float = 0.5) -> Decision:
        confidence = _fraction("confidence", confidence)
        text = text.strip()
        if not text:
            raise ValueError("an empty text is not a memory")
        await self.open()
        conn = self._conn
        asked_with = await self._known_dims()
        for left in reversed(range(_ASKS)):
            try:
                vectors, model_id, position = await self.chain.embed_from([text], DOCUMENT, asked_with)
                vector = _unit(vectors[0])
                break
            except Exception as e:
                self._still_open(conn, e)
                if not left or not isinstance(e, EmbeddingError):
                    raise
                now = await self._known_dims()
                self._still_open(conn, e)
                if not self._overtaken(asked_with, now, None):
                    raise
                asked_with = now
        async with self._write_lock:   # decide and write as one step: two copies of a fact cannot both be added
            self._still_open(conn)
            known = await self._known_dims()   # again: another write may have come first
            # and changed the size of the stamp that answered, or of one that was refused before it: ask again
            if not _fits(known, model_id, len(vector)) or self._overtaken(asked_with, known, position):
                try:
                    vector, model_id = await self._embed_to_write(text, known)
                except EmbeddingError:
                    if not _fits(known, model_id, len(vector)):
                        raise
                    # the answer that was there already is still good
            nearest = await self._db(self._nearest, vector, model_id)
            others = await self._db(self._other_spaces, model_id, len(vector))
            if others:
                log.warning("dedup only sees memories made by %s; %s are in other spaces and cannot be compared",
                            model_id, others)
            if nearest is None or nearest[2] >= self.merge_distance:
                mid = await self._db(self._insert, text, model_id, vector, confidence)
                return Decision(ADD, mid, text, model_id, nearest and nearest[2], nearest and nearest[0])
            neighbor_id, old_text, distance = nearest
            if distance < self.update_distance:
                await self._db(self._reinforce, neighbor_id)
                return Decision(UPDATE, neighbor_id, old_text, model_id, distance, neighbor_id)
            if self.merger is None:
                mid = await self._db(self._insert, text, model_id, vector, confidence)
                return Decision(ADD, mid, text, model_id, distance, neighbor_id)
            merged = await self.merger(old_text, text)
            if not isinstance(merged, str) or not merged.strip():
                raise ValueError(f"the merger must return a non-empty text, not {merged!r:.80}")
            merged = merged.strip()
            merged_vector, merged_model = await self._embed_to_write(merged, known)
            await self._db(self._replace, neighbor_id, merged, merged_model, merged_vector,
                           f"merged with: {text}")
            return Decision(MERGE, neighbor_id, merged, merged_model, distance, neighbor_id)

    def _nearest(self, conn, vector: np.ndarray, model_id: str):
        rows, matrix = self._space(conn, model_id, vector.shape[0])
        if matrix is None:
            return None
        distances = _distances(matrix, vector)
        i = int(np.argmin(distances))
        return rows[i][0], rows[i][1], float(distances[i])

    def _insert(self, conn, text, model_id, vector, confidence) -> int:
        now = self._clock()
        cur = conn.execute(
            "INSERT INTO memories (text, model_id, dims, vector, confidence, created, updated) VALUES (?,?,?,?,?,?,?)",
            (text, model_id, int(vector.shape[0]), vector.astype(np.float32).tobytes(), float(confidence), now, now))
        conn.commit()
        return int(cur.lastrowid)

    def _reinforce(self, conn, memory_id: int) -> None:
        conn.execute("UPDATE memories SET confidence = MIN(1.0, confidence + ?), updated = ? WHERE id = ?",
                           (self.reinforce, self._clock(), memory_id))
        conn.commit()

    def _replace(self, conn, memory_id, text, model_id, vector, reason) -> None:
        now = self._clock()
        old = conn.execute("SELECT text FROM memories WHERE id = ?", (memory_id,)).fetchone()[0]
        conn.execute("INSERT INTO history (memory_id, text, reason, ts) VALUES (?,?,?,?)",
                           (memory_id, old, reason, now))
        conn.execute(
            "UPDATE memories SET text = ?, model_id = ?, dims = ?, vector = ?, updated = ? WHERE id = ?",
            (text, model_id, int(vector.shape[0]), vector.astype(np.float32).tobytes(), now, memory_id))
        conn.commit()

    async def forget(self, memory_id: int, reason: str = "forgotten") -> None:
        await self.open()
        conn = self._conn
        async with self._write_lock:
            self._still_open(conn)
            await self._db(self._forget, memory_id, reason)

    def _forget(self, conn, memory_id: int, reason: str) -> None:
        memory_id = _plain_id(memory_id)
        row = self._row(conn, "text", memory_id)
        if row is None:
            raise KeyError(memory_id)
        conn.execute("INSERT INTO history (memory_id, text, reason, ts) VALUES (?,?,?,?)",
                           (memory_id, row[0], reason, self._clock()))
        conn.execute("UPDATE memories SET status = 'forgotten', updated = ? WHERE id = ?",
                           (self._clock(), memory_id))
        conn.commit()

    @staticmethod
    def _row(conn, columns: str, memory_id: int) -> tuple | None:
        try:
            return conn.execute(f"SELECT {columns} FROM memories WHERE id = ?", (_plain_id(memory_id),)).fetchone()
        except OverflowError:   # beyond 64 bits: no memory can have this id
            return None

    async def reembed(self, embedder: Embedder, batch: int = 64) -> int:
        """Re-embed every active memory with `embedder`, so they all share its space. Returns how many changed.

        Memories already stamped by `embedder` are kept, unless their size differs from what it gives now (a backup
        that wrote first under the same stamp): then they are redone too. Duplicates made while the spaces were split
        stay two memories: re-embedding moves vectors, it does not merge.

        A text that the embedder refuses does not stop the others: they are moved, and at the end an EmbeddingError
        says which memories were left behind. When the embedder answers nothing any more it stops early, with the same
        error, which says how many texts it has not tried one by one. The memories done so far are in the new space and
        the rest in the old ones: run it again.
        """
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            raise ValueError(f"batch must be an integer >= 1, not {batch!r}")
        if isinstance(embedder, EmbedderChain):
            raise ValueError("reembed takes one embedder, not a chain: all the memories have to share one space")
        await self.open()
        conn = self._conn
        async with self._write_lock:
            self._still_open(conn)
            try:
                return await _Move(self, embedder, batch, await self._db(self._active)).run()
            finally:
                self._moving = None

    @staticmethod
    def _active(conn) -> list[tuple]:
        return conn.execute(
            "SELECT id, text, model_id, dims FROM memories WHERE status = 'active' ORDER BY id").fetchall()

    def _set_vector(self, conn, memory_id, text, model_id, vector) -> tuple | None:
        """Write the vector of `text`. If another store on this file has rewritten the memory meanwhile, or forgotten
        it, nothing is written, and the row comes back as it is now."""
        written = conn.execute(
            "UPDATE memories SET model_id = ?, dims = ?, vector = ? WHERE id = ? AND text = ? AND status = 'active'",
            (model_id, int(vector.shape[0]), vector.astype(np.float32).tobytes(), memory_id, text))
        conn.commit()
        return None if written.rowcount else self._row(conn, "id, text, model_id, dims, status", memory_id)

    # ---- reading --------------------------------------------------------------------------------------------

    async def recall(self, query: str, k: int = 5, *, min_confidence: float = 0.0,
                     reranker: Reranker | None = None, candidates: int | None = None) -> list[Hit]:
        """The `k` memories closest to `query`. With a reranker, the closest `candidates` (default 3k, and never
        fewer than `k`) are reordered by its scores, and the best `k` of those come back. `False` means no reranker,
        like `None`.

        What changed while the reranker was working: a memory forgotten meanwhile is left out, and the others come
        back with the text, the confidence and the stamp they have now (the score is the one given to the old text).
        A memory whose text changed, and that is now in another space, is left out: its distance is not known. One
        moved to another space with the same text comes back, with the distance it had."""
        if reranker is False:   # what `flag and Reranker()` gives
            reranker = None
        if k < 1:
            raise ValueError("k must be at least 1")
        await self.open()
        conn = self._conn
        pool_size = max(3 * k if candidates is None else candidates, k) if reranker is not None else k
        known = await self._known_dims(reading=True)
        asked_with = await self._asked_first(known)
        vector = model_id = None
        for left in reversed(range(_ASKS)):
            refused = None
            try:
                vectors, stamp, position = await self.chain.embed_from([query], QUERY, asked_with)
                vector, model_id = _unit(vectors[0]), stamp
            except Exception as e:
                self._still_open(conn, e)
                if not isinstance(e, EmbeddingError):
                    raise
                if left and asked_with != known:   # nobody has that size: any that is in the file will do
                    asked_with = known
                    continue
                refused, position = e, None   # an answer of the question before may still be good
            self._still_open(conn)

            def search(conn):
                # one job and one transaction: the check and the search see the same file, whatever another store
                # writes meanwhile
                conn.execute("BEGIN")
                try:
                    now = self._sizes_now(conn, reading=True)
                    fits = vector is not None and _fits(now, model_id, len(vector))
                    if not fits or (left and refused is None and self._overtaken(known, now, position)):
                        return now, None
                    found = self._search(conn, vector, model_id, pool_size, min_confidence)
                finally:
                    conn.rollback()   # it has only read
                if reranker is None:
                    self._count_hits(conn, found[0])
                return now, found
            now, found = await self._db(search)
            if found is not None:
                break
            self._still_open(conn, refused)
            if refused is not None and not (left and self._overtaken(known, now, None)):
                raise refused
            if not left or now == known:
                have = now[model_id] if isinstance(now[model_id], tuple) else (now[model_id],)
                raise EmbeddingError(f"a query of {len(vector)} numbers under the stamp {model_id}, whose vectors here "
                                     f"have {' or '.join(map(str, have))}")
            known, asked_with = now, await self._asked_first(now)
        hits, others = found
        if others:
            log.warning("recall searched only memories made by %s; %s are in other spaces", model_id, others)
        if reranker is not None and hits:
            try:
                scores = await reranker.rerank(query, [h.text for h in hits])
            except Exception as e:
                self._still_open(conn, e)
                raise
            self._still_open(conn)
            if len(scores) != len(hits):
                raise ValueError(f"the reranker returned {len(scores)} scores for {len(hits)} documents")
            try:
                scores = [float(s) for s in scores]
            except OverflowError:   # an integer too long for a float
                scores = [math.inf]
            if not all(math.isfinite(s) for s in scores):
                raise ValueError("the reranker returned scores that are not finite numbers")
            for h, s in zip(hits, scores):
                h.score = s
            hits.sort(key=lambda h: h.score, reverse=True)
            hits = await self._db(self._still_there, hits, vector, k)
        return hits

    def _search(self, conn, vector, model_id, n, min_confidence) -> tuple[list[Hit], dict[str, int]]:
        """The closest `n` memories, and what is in other spaces."""
        others = self._other_spaces(conn, model_id, vector.shape[0])
        rows, matrix = self._space(conn, model_id, vector.shape[0])
        if matrix is None:
            return [], others
        distances = _distances(matrix, vector)
        order = np.argsort(distances, kind="stable")
        hits = []
        for i in order:
            mid, text, confidence, _ = rows[int(i)]
            if confidence >= min_confidence:
                hits.append(Hit(mid, text, float(distances[i]), confidence, model_id))
            if len(hits) == n:
                break
        return hits, others

    def _still_there(self, conn, hits: list[Hit], vector: np.ndarray, k: int) -> list[Hit]:
        """The first `k` hits that are still active, as they are now, and their use counted."""
        kept = []
        for h in hits:
            row = self._row(conn, "text, confidence, status, model_id, dims, vector", h.id)
            if row is None or row[2] != "active":
                continue
            if row[0] != h.text:
                if row[3:5] != (h.model_id, vector.shape[0]):
                    continue           # rewritten into another space: this query cannot be compared with it
                h.text = row[0]
                h.distance = float(_distances(np.frombuffer(row[5], dtype=np.float32)[None, :], vector)[0])
            h.confidence, h.model_id = row[1], row[3]
            kept.append(h)
            if len(kept) == k:
                break
        self._count_hits(conn, kept)
        return kept

    def _count_hits(self, conn, hits: list[Hit]) -> None:
        if hits:
            try:
                conn.executemany("UPDATE memories SET hits = hits + 1 WHERE id = ?", [(h.id,) for h in hits])
                conn.commit()
            except sqlite3.OperationalError as e:   # read-only, or another program is writing: the answer is there
                conn.rollback()
                log.debug("the hits of this recall are not counted: %s", e)

    async def get(self, memory_id: int) -> dict:
        await self.open()
        columns = ("id", "text", "model_id", "confidence", "hits", "status")
        row = await self._db(self._row, ", ".join(columns), memory_id)
        if row is None:
            raise KeyError(memory_id)
        return dict(zip(columns, row))

    async def history(self, memory_id: int) -> list[dict]:
        await self.open()

        def read(conn):
            try:
                return conn.execute("SELECT text, reason, ts FROM history WHERE memory_id = ? ORDER BY id",
                                    (_plain_id(memory_id),)).fetchall()
            except OverflowError:   # beyond 64 bits: no memory can have this id
                return []
        return [{"text": t, "reason": r, "ts": ts} for t, r, ts in await self._db(read)]

    async def stats(self) -> dict:
        """How many memories, and in which vector spaces: more than one active space means a fallback embedder
        answered at some point, and those memories cannot see each other until `reembed`."""
        await self.open()

        def read(conn):
            by_model = {name: c for name, _, _, c in self._spaces(conn)}
            forgotten = conn.execute("SELECT COUNT(*) FROM memories WHERE status != 'active'").fetchone()[0]
            return {"active": sum(by_model.values()), "forgotten": forgotten, "by_model": by_model}
        return await self._db(read)


class _Refused(Exception):
    """One question of a reembed failed: some of its texts, or the embedder itself."""


class _Move:
    """One reembed, under the store's write lock."""

    def __init__(self, store: MemoryStore, embedder: Embedder, batch: int, rows: list[tuple]):
        self.store, self.chain, self.batch, self.rows = store, EmbedderChain([embedder]), batch, rows
        self.stamp = embedder.model_id
        self.others = [r for r in rows if r[2] != self.stamp]
        self.own = [r for r in rows if r[2] == self.stamp]
        self.sizes_before = {r[3] for r in self.own}
        self.size: int | None = None      # what the embedder gives now; None until it answers
        self.good: str | None = None      # a text it has answered
        self.failures = 0                 # the questions in a row that failed
        self.last: EmbeddingError | None = None
        self.done: set[int] = set()
        self.skipped: set[int] = set()    # done as far as we can: the file itself did not take the vector
        self.refused: set[str] = set()    # the texts refused when they were asked alone
        store._moving = (self.stamp, None)

    async def run(self) -> int:
        up = await self._move(self.others)
        if up and self.own and self.size is None:   # not known yet: ask what size it gives now
            up = await self._answers(self._draw(self.own))
        if up:
            up = await self._move([r for r in self.own if r[3] != self.size])
        rows, left = await self._now()
        for _ in range(_AGAIN):   # a merge in another store may have put back a memory that was done
            back = [r for r in left if r[0] in self.done]
            if not up or not back:
                break
            self.done -= {r[0] for r in back}
            up = await self._move(back)
            rows, left = await self._now()
        self.done -= {r[0] for r in left}
        every = [r[0] for r in rows]
        wrong = left if self.size is not None else left + [r for r in rows if r[2] == self.stamp]
        untried = [] if up else [r for r in wrong if r[1] not in self.refused]
        left = [r[0] for r in left]
        unsure = [r[0] for r in rows if r[2] == self.stamp] if self.size is None else []
        said = []
        if left:
            said.append(f"{len(left)} of {len(every)} memories were not moved to {self.stamp}: ids "
                        f"{_ranges_of(left, every)}")
        if unsure:   # an earlier run may have moved them, all or some
            said.append(f"{len(unsure)} of {len(every)} memories are under {self.stamp} already, but it gave no "
                        f"vector, so it is not known whether their size is right: ids {_ranges_of(unsure, every)}")
        if untried:
            said.append(f"It stopped because the embedder answered none of the last {self.failures} questions: "
                        f"{len(untried)} of these texts were not tried one by one, and it may take some of them")
        if said:
            why = self.last or "none: another store on this file keeps putting them back"
            raise EmbeddingError(". ".join([*said, f"The last failure: {why}"])) from self.last
        return len(self.done)

    async def _now(self) -> tuple[list[tuple], list[tuple]]:
        """The memories of this reembed as they are now (another store may have forgotten one, or moved it), and those
        that are not in the new space."""
        mine = {r[0] for r in self.rows}
        rows = [r for r in await self.store._db(self.store._active) if r[0] in mine]
        return rows, [r for r in rows if r[0] not in self.skipped
                      and (r[2] != self.stamp or self.size not in (None, r[3]))]

    def _draw(self, rows: list[tuple]) -> list[str]:
        """A few texts of these rows. Half are the shortest: a text is most often refused because it is too long. The
        others at random: a run made again does not stop at the same ones."""
        texts = sorted(dict.fromkeys(r[1] for r in rows), key=len)
        short, others = texts[:_SAMPLES // 2], texts[_SAMPLES // 2:]
        return short + random.sample(others, min(_SAMPLES - len(short), len(others)))

    async def _ask(self, texts: list[str]) -> list:
        known = {self.stamp: self.size} if self.size is not None else None
        try:
            vectors, model_id, _ = await self.chain.embed_from(texts, DOCUMENT, known)
        except EmbeddingError as e:
            self.failures, self.last = self.failures + 1, e
            if len(texts) == 1:
                self.refused.add(texts[0])
            raise _Refused() from e
        if model_id != self.stamp:
            raise EmbeddingError(f"the embedder was {self.stamp} and is now {model_id}: two spaces instead of one. "
                                 f"{len(self.done)} memories had been moved")
        self.failures, self.good, self.size = 0, texts[0], len(vectors[0])
        self.store._moving = (self.stamp, (self.size, *sorted(self.sizes_before - {self.size})))
        return vectors

    async def _answers(self, texts: list[str]) -> bool:
        """Whether the embedder answers one of these texts, asked one at a time."""
        for text in texts:
            try:
                await self._ask([text])
                return True
            except _Refused:
                pass
        return False

    async def _move(self, rows: list[tuple]) -> bool:
        """Move these rows, all but the ones refused. False if the embedder answers nothing any more."""
        waiting = [rows[i:i + self.batch] for i in range(0, len(rows), self.batch)][::-1]   # the next is the last
        while waiting:
            part = waiting.pop()
            try:
                vectors = await self._ask([r[1] for r in part])
            except _Refused:
                if len(part) > 1:           # one of them may be the one refused: ask for each half
                    half = len(part) // 2
                    waiting += [part[half:], part[:half]]
                if self.failures >= _PATIENCE and waiting:   # these texts, or the embedder?
                    tried = [self.good] if self.good is not None else self._draw(
                        self.own + [r for p in waiting for r in p])
                    if not await self._answers(tried):
                        return False
                continue
            for row, v in zip(part, vectors):
                now = await self.store._db(self.store._set_vector, row[0], row[1], self.stamp, _unit(v))
                if now is None or (now[1] == row[1] and now[4] == "active"):   # written, or a trigger skipped it
                    self.done.add(row[0])
                    if now is not None:
                        self.skipped.add(row[0])
                elif now[4] == "active" and now[2:4] != (self.stamp, self.size):
                    waiting.append([now])   # another text: ask again, for the one it has now
        return True
