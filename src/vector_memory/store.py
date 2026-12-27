"""The memory store: SQLite rows, unit vectors, and a decision for every new memory."""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import math
import sqlite3
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Protocol

import numpy as np

from .embedders import DOCUMENT, QUERY, Embedder, EmbedderChain, EmbeddingError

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


class StoreClosed(RuntimeError):
    """The store was closed while a call was waiting for it. Open it again to go on."""


def _fraction(name: str, value) -> float:
    # NaN and the infinities fail the comparison too, and an integer of any length can be compared
    if not (isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1):
        raise ValueError(f"{name} must be a number from 0 to 1, not {value!r}")
    return float(value)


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


def _unit(vector) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float64)   # in float32 the squares of very small numbers lose their digits
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("cannot store a zero or non-finite vector")
    return (v / norm).astype(np.float32)


def _distances(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Cosine distances between unit vectors. `calibrate` measures with this too."""
    return np.clip(1.0 - matrix @ vector, 0.0, 2.0)   # rounding can dip just below zero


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
    """

    def __init__(self, path: str, embedder: Embedder | EmbedderChain, *, update_distance: float = 0.15,
                 merge_distance: float = 0.30, merger: Merger | None = None, reinforce: float = 0.05,
                 clock: Callable[[], float] = time.time):
        if not 0 <= update_distance < merge_distance <= 2:
            raise ValueError("need 0 <= update_distance < merge_distance <= 2")
        self.path = path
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

    def _still_open(self, conn: sqlite3.Connection) -> None:
        """For a call that has waited (for an embedder, a reranker or the write lock): if the store was closed
        meanwhile, the call ends here, even when another one has opened the store again."""
        if self._conn is not conn:
            raise StoreClosed("the store was closed while this call was waiting")

    def _connect(self) -> sqlite3.Connection:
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

    def _load_dims(self, conn, warn: bool = False) -> dict[str, int]:
        """The vector size of each stamp in this file: the most common one, if a stamp has two."""
        sizes: dict[str, list[tuple[int, int]]] = {}
        for model_id, dims, count in conn.execute(_SIZES):
            sizes.setdefault(model_id, []).append((count, dims))
        for model_id, found in sizes.items():
            if warn and len(found) > 1:
                log.warning("%s has vectors of %s sizes in this file: only the most common is used; run reembed",
                            model_id, sorted(d for _, d in found))
        return {model_id: max(found)[1] for model_id, found in sizes.items()}

    async def _known_dims(self, reading: bool = False) -> dict[str, int | tuple[int, ...]]:
        """Read from the file every time: a copy kept here could go stale after an error or a cancellation.

        While a reembed changes the size of a stamp, a new memory has to have the new one, and a query may have
        any: it finds the memories already moved, or the ones still to move. Until the new size is known, a query of
        any size goes through."""
        known = await self._db(self._load_dims)
        if self._moving is not None:
            stamp, sizes = self._moving
            if sizes is not None:
                known[stamp] = sizes if reading and len(sizes) > 1 else sizes[0]
            elif reading:
                known.pop(stamp, None)
        return known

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
        vectors, model_id, _ = await self.chain.embed_from([text], DOCUMENT, await self._known_dims())
        vector = _unit(vectors[0])
        async with self._write_lock:   # decide and write as one step: two copies of a fact cannot both be added
            self._still_open(conn)
            known = await self._known_dims()   # again: another write may have come first
            if known.get(model_id, len(vector)) != len(vector):   # and given the stamp another size: ask again
                vector, model_id = await self._embed_to_write(text, known)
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
            return conn.execute(f"SELECT {columns} FROM memories WHERE id = ?", (memory_id,)).fetchone()
        except OverflowError:   # beyond 64 bits: no memory can have this id
            return None

    async def reembed(self, embedder: Embedder, batch: int = 64) -> int:
        """Re-embed every active memory with `embedder`, so they all share its space. Returns how many changed.

        Memories already stamped by `embedder` are kept, unless their size differs from what it gives now (a
        backup that wrote first under the same stamp): then they are redone too. Duplicates made while the spaces were split stay two memories: re-embedding moves vectors, it does not
        merge. If it fails halfway, the memories done so far are in the new space and the rest in the old ones.
        """
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            raise ValueError(f"batch must be an integer >= 1, not {batch!r}")
        await self.open()
        conn = self._conn
        chain = EmbedderChain([embedder])
        stamp = embedder.model_id
        changed = 0
        size: int | None = None

        def learn(vectors):
            nonlocal size
            size = len(vectors[0])
            self._moving = (stamp, (size, *sorted(before - {size})))

        async def move(rows):
            nonlocal changed
            for start in range(0, len(rows), batch):
                part = rows[start:start + batch]
                known = {stamp: size} if size is not None else None
                vectors, model_id, _ = await chain.embed_from([r[1] for r in part], DOCUMENT, known)
                learn(vectors)
                for row, v in zip(part, vectors):
                    vector = _unit(v)
                    await self._db(self._set_vector, row[0], model_id, vector)
                    changed += 1

        async with self._write_lock:
            self._still_open(conn)
            self._moving = (stamp, None)
            try:
                rows = await self._db(lambda conn: conn.execute(
                    "SELECT id, text, model_id, dims FROM memories WHERE status = 'active' ORDER BY id").fetchall())
                others = [r for r in rows if r[2] != stamp]
                own = [r for r in rows if r[2] == stamp]
                before = {r[3] for r in own}      # the sizes the stamp had
                await move(others)
                if own and size is None:      # nothing else to move: ask the embedder what size it gives now
                    vectors, _, _ = await chain.embed_from([own[0][1]], DOCUMENT)
                    learn(vectors)
                await move([r for r in own if r[3] != size])
            finally:
                self._moving = None
        return changed

    def _set_vector(self, conn, memory_id, model_id, vector) -> None:
        conn.execute("UPDATE memories SET model_id = ?, dims = ?, vector = ? WHERE id = ?",
                           (model_id, int(vector.shape[0]), vector.astype(np.float32).tobytes(), memory_id))
        conn.commit()

    # ---- reading --------------------------------------------------------------------------------------------

    async def recall(self, query: str, k: int = 5, *, min_confidence: float = 0.0,
                     reranker: Reranker | None = None, candidates: int | None = None) -> list[Hit]:
        """The `k` memories closest to `query`. With a reranker, the closest `candidates` (default 3k, and never
        fewer than `k`) are reordered by its scores, and the best `k` of those come back. `False` means no reranker,
        like `None`.

        What changed while the reranker was working: a memory forgotten meanwhile is left out, and one rewritten by
        a merge comes back with its new text (its score is the one given to the old text), unless the merge moved
        it to another space: then it is left out too."""
        if reranker is False:   # what `flag and Reranker()` gives
            reranker = None
        if k < 1:
            raise ValueError("k must be at least 1")
        await self.open()
        conn = self._conn
        vectors, model_id, _ = await self.chain.embed_from([query], QUERY, await self._known_dims(reading=True))
        self._still_open(conn)
        vector = _unit(vectors[0])
        pool_size = max(candidates or 3 * k, k) if reranker is not None else k
        hits, others = await self._db(self._search, vector, model_id, pool_size, min_confidence, reranker is None)
        if others:
            log.warning("recall searched only memories made by %s; %s are in other spaces", model_id, others)
        if reranker is not None and hits:
            scores = await reranker.rerank(query, [h.text for h in hits])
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

    def _search(self, conn, vector, model_id, n, min_confidence, count) -> tuple[list[Hit], dict[str, int]]:
        """The closest `n` memories (their use counted, if they are the answer), and what is in other spaces."""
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
        if count:
            self._count_hits(conn, hits)
        return hits, others

    def _still_there(self, conn, hits: list[Hit], vector: np.ndarray, k: int) -> list[Hit]:
        """The first `k` hits that are still active, with the text they have now, and their use counted."""
        kept = []
        for h in hits:
            row = self._row(conn, "text, confidence, status, model_id, dims, vector", h.id)
            if row is None or row[2] != "active":
                continue
            if row[0] != h.text:
                if row[3:5] != (h.model_id, vector.shape[0]):
                    continue           # rewritten into another space: this query cannot be compared with it
                h.text, h.confidence = row[:2]
                h.distance = float(_distances(np.frombuffer(row[5], dtype=np.float32)[None, :], vector)[0])
            kept.append(h)
            if len(kept) == k:
                break
        self._count_hits(conn, kept)
        return kept

    def _count_hits(self, conn, hits: list[Hit]) -> None:
        if hits:
            conn.executemany("UPDATE memories SET hits = hits + 1 WHERE id = ?", [(h.id,) for h in hits])
            conn.commit()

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
                                    (memory_id,)).fetchall()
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
