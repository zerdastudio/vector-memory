# vector-memory

[![tests](https://github.com/zerdastudio/vector-memory/actions/workflows/tests.yml/badge.svg)](https://github.com/zerdastudio/vector-memory/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Long-term memory for an LLM agent, in one SQLite file: the agent remembers what a user or a task taught it, and
recalls it later. Built so the memory stays reliable as it grows: **a fact told twice reinforces the old memory
instead of adding a copy, and a fact told with more detail is merged into it; every vector is stamped with the
model that made it, so a fallback model never gets compared with the main one; what is stored is never deleted
(forgetting marks a memory, a merge keeps the old text in its history); and a calibration tool tells you
whether your embedding model can tell a paraphrase from a different fact at all, before you trust a
threshold.**

SQLite and numpy. Any embedding model, with a fallback chain; OpenAI-compatible APIs and Cohere rerank through
optional SDKs.

**Where it comes from.** This is the memory layer of a multi-agent system I built, where it ran against live
embedding and rerank providers, rewritten here as a standalone library with its own test suite. Earlier
versions lived inside that system and were never released as a package; this standalone rewrite starts at 2.0.

## When to use it

When one agent, in one process, needs a memory of thousands of facts that you can open and read: no server to
run, nothing to deploy, and every decision (add, update, merge) returned to you with its distance. If you need
millions of vectors, many processes writing at once, or a managed memory service, a vector database or a
hosted memory layer is the better choice. This library stays small on purpose, so that each step can be checked
and calibrated.

## What it looks like

`python examples/demo.py` runs offline with a toy bag-of-words embedder. Two moments from it:

```text
2. Remember (update below 0.15, merge below 0.60: thresholds for this toy embedder only)

  add    #1  distance     -  The user prefers metric units in reports.
  update #1  distance 0.000  The user prefers metric units in reports.
  merge  #1  distance 0.209  The user prefers metric units in reports; also: in reports the user prefers metric units and 24-hour times.
  add    #2  distance 1.000  Deploys are frozen on Fridays after 6 pm.
  add    #3  distance 1.000  The staging database is reset every Monday night.

5. The primary embedder goes down

  [warning] embedded with fallback backup-model@128: its vectors are only compared with its own
  [warning] dedup only sees memories made by backup-model@128; {'hashing-bow@256': 4} are in other spaces and cannot be compared
  add    #5  distance     -  The user prefers metric units in reports.
  -> #5 repeats #1, but #1 lives in the other space: dedup could not see it
  spaces: {'backup-model@128': 1, 'hashing-bow@256': 4}
  re-embedded with the backup: 4
  spaces: {'backup-model@128': 5}
```

The same fact said twice reinforces the old memory instead of adding a copy. The same subject with more detail
is merged, and the old text goes to the history. When the main embedding provider fails, the backup answers;
its vectors live in another space, so the store refuses to compare them with the old ones, says so, and shows
the damage (a duplicate that dedup could not see) until you re-embed.

And the demo's first step calibrates the toy embedder on [`examples/pairs.toml`](https://github.com/zerdastudio/vector-memory/blob/main/examples/pairs.toml), and fails
it on purpose:

```text
farthest paraphrase 0.817, closest unrelated 0.817, gap +0.000
PROBLEM: paraphrases reach 0.817 but unrelated pairs start at 0.817: no merge threshold separates them with this model
verdict: do not trust these thresholds
```

A bag of words cannot see that "kilometres and kilograms" means "metric units". That is the check to run on
your real model.

## Quick start

```bash
pip install zerda-vector-memory                    # SQLite and numpy
pip install "zerda-vector-memory[openai,cohere]"   # with the embedding and rerank SDKs
```

The import name is `vector_memory`. Up to 2.0.1 the PyPI package was called `vector-memory`; that name now
installs this one. Coming from 2.0.1, remove the old package first: `pip uninstall vector-memory`, then
`pip install zerda-vector-memory`. The 2.0.1 package and this one own the same files, so removing 2.0.1 after
this one is installed deletes them, and `import vector_memory` fails; pip does exactly that in an in-place
`pip install -U vector-memory`. If it happened to you, `pip install --force-reinstall --no-deps zerda-vector-memory`
puts the files back. A fresh install is not affected.

To run the tests and the demo, work from a clone:

```bash
git clone https://github.com/zerdastudio/vector-memory
cd vector-memory
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                    # 426 tests, offline (the live ones are skipped)
python examples/demo.py   # the tour above
```

With a real model, first check that it separates your facts:

```bash
pip install -e ".[openai]"
export OPENAI_API_KEY=...
python -m vector_memory.calibrate examples/pairs.toml --model text-embedding-3-small
```

Then use it. This is a skeleton: `merge` is yours to write, usually one LLM call. Leave `merger` out and
similar facts are added side by side instead of merged; if the merger raises, the error reaches you and
nothing is written.

```python
import asyncio
from vector_memory import EmbedderChain, MemoryStore, OpenAIEmbedder

embedder = EmbedderChain([
    OpenAIEmbedder("text-embedding-3-small"),
    OpenAIEmbedder("text-embedding-3-small", base_url="https://your-backup-endpoint/v1"),
])

async def merge(old: str, new: str) -> str:
    ...  # an LLM call: "write one memory that keeps what both say"

async def main():
    async with MemoryStore("memory.db", embedder, update_distance=0.10, merge_distance=0.35,
                           merger=merge) as memory:
        print(await memory.remember("The client pays invoices within 30 days."))
        for hit in await memory.recall("When does the client pay?", k=3):
            print(f"{hit.distance:.3f}  {hit.text}")

asyncio.run(main())
```

Use the thresholds `calibrate` suggests for your model and your pairs, not the ones above. Without arguments
the store uses `update_distance=0.15` and `merge_distance=0.30`: a starting point, wrong for most models.

## How a memory is stored

1. **Embed** the text through the chain. The first embedder that answers with the right number of finite
   vectors of even length wins, and its id is the vector's stamp. An answer whose size differs from the size its
   stamp already has in the store is refused too, and the chain goes on: two sizes under one stamp (a backup
   endpoint serving another model under the same name) cannot be compared. Only when the file already has both
   sizes, because a `reembed` is running or stopped halfway, a query may have either: it finds the memories of its
   own size. A new memory has to have the most common one, or the new one while this store is doing the `reembed`.
   In a chain with a fallback, a query asks for the most common size first too, and goes where a new memory goes.
   An embedder whose `model_id` changes while it is answering is asked once more, and if it changes again it has
   failed: nobody could say which model made the vectors.
2. **Find the nearest** active memory **in the same space**, that is the same stamp and the same size. Vectors
   from different models are never compared: the numbers would look fine and mean nothing.
3. **Decide**, under one lock so two copies of a fact arriving together cannot both be added:
   - closer than `update_distance`: **update**. The old memory gains confidence; its text stays, and the new
     one is not kept anywhere (a fixed typo stays unfixed);
   - closer than `merge_distance`: **merge**, if you gave a merger: the two texts become one, re-embedded, and
     the old text goes to `history`. Without a merger the new text is added;
   - otherwise: **add**.
4. **Recall** embeds the query as a query (some models embed questions and documents differently), takes the
   closest memories in the same space, and optionally lets a reranker reorder the closest few.

`forget` marks a memory and keeps it; `history` returns every text a memory had, oldest first; `stats` counts
memories per vector space, so a split after a fallback is visible; `reembed` moves everything into one space.
It moves vectors, it does not merge: a duplicate added while the spaces were split stays two memories. If a
backup wrote first under the primary's stamp, the store keeps the backup's size until you `reembed` with the
primary, or until no active memory has that size.

## The API

All methods are async; `async with MemoryStore(...)` opens and closes the store.

| call | returns | raises |
|---|---|---|
| `remember(text, *, confidence=0.5)` | `Decision`: `op` (add, update, merge), `memory_id`, `text`, `model_id`, `distance`, `neighbor_id` | `ValueError` (empty text, confidence outside 0-1), `EmbeddingError` |
| `recall(query, k=5, *, min_confidence=0.0, reranker=None, candidates=None)` | the `k` closest `Hit`s: `id`, `text`, `distance`, `confidence`, `model_id`, `score` (with a reranker) | `ValueError` (k below 1), `EmbeddingError` |
| `forget(memory_id, reason="forgotten")` | `None` | `KeyError` (unknown id) |
| `get(memory_id)` | a dict: `id`, `text`, `model_id`, `confidence`, `hits`, `status` | `KeyError` (unknown id) |
| `history(memory_id)` | a list of dicts: `text`, `reason`, `ts`, oldest first (empty for an unknown id) | |
| `stats()` | a dict: `active`, `forgotten`, `by_model` (memories per vector space) | |
| `reembed(embedder, batch=64)` | how many memories changed | `ValueError` (batch, or a chain instead of one embedder), `EmbeddingError` (some memories could not be moved: it says which) |

A call still at work when the store closes finishes or raises `StoreClosed`, even if another call has opened the
store again. If its embedder or its reranker failed meanwhile, that error is the `__cause__` of the `StoreClosed`. A
call made after `close`, even while that `close` has not finished, opens it again. `recall` returns the best `k` it
has, however far: filter on `distance` (or on `score`, with a reranker) if a poor match should not count.

## Calibrating

A dedup threshold is a distance, and what a distance means depends entirely on the embedding model. A wrong
threshold fails silently: everything is added, or everything merged, and nothing goes red. `calibrate` measures
three kinds of pairs you write from your own data:

| pairs | example | should be |
|---|---|---|
| duplicates | the same sentence with a typo fixed | update |
| paraphrases | the same fact in other words | merge |
| unrelated | two different facts | add |

The update threshold must fall between the farthest duplicate and the closest paraphrase (or unrelated pair): if there
is no room, that is reported as a problem, unless you pass one that stays below the paraphrases: no words are lost, and
the farther duplicates go to the merger, if the store has one. The merge threshold must fall between the farthest
paraphrase (or a duplicate that is farther still) and the closest unrelated pair. If paraphrases and unrelated pairs
overlap, no threshold works with that model. It also refuses to calibrate if the primary embedder failed and a fallback
answered, even one with the same stamp, since that could measure the wrong model.

An update threshold you pass can only be checked against duplicates: without any, it is reported as a problem. It
has to stay below the paraphrases too: an update keeps the old text only, and the new words would be lost. When there
is no `update_distance` to suggest and the default would take one of your paraphrases for a duplicate, the report says
up to where to set it: pass that to the store with the merge threshold. With an update threshold of 0 the store never
updates: a fact told twice goes to the merger, or is added again without one. If that is what you want, pass 0 to
`calibrate` too: there is no update threshold to check then.

`calibrate` sends all its texts to the embedder in one call, and the store sends one text at a time. With a model that
gives a text another vector when other texts are beside it, the distances in the store can differ from the measured
ones.

The command line exits with 0 when the model separates the pairs (and the thresholds you pass fit), 1 when it
does not, 2 when nothing was measured because of the setup (no key, no SDK, a missing or incomplete pairs file),
and 3 when the embedding calls failed.

## Limits

- Search is exact and brute force (numpy over the vectors of one space): fine for thousands of memories, not
  for millions. Swap in an index if you outgrow it.
- One `MemoryStore` per database file, in one process: what keeps two copies of a fact from both being added is a
  lock inside the store, and two stores on the same file can add both. One event loop at a time per store: when an
  `asyncio.run` has ended, the same store works in the next one, but two loops cannot share it at once.
  If you open a second store on the file all the same, and it runs a `reembed` that changes the size of the vectors, a
  `recall` made at that moment through a chain with a fallback can miss some memories, or find none. Nothing is lost:
  they are in the other space, and a later question finds them if the embedder of that space answers it.
- A merge holds the write lock while the merger (usually an LLM call) runs: other writes wait. So does the second
  question to the embedders when another write has just given their stamp a different size. `close` waits
  for them too; a call still waiting for the store when it closes gets `StoreClosed`.
- On Python 3.11 and 3.12 an embedder runs in a task of its own: it cannot reset a `ContextVar` with a token that it got
  from the caller.
- `recall` does not wait for `reembed`: during one, a store that uses the new embedder sees the memories already
  moved and misses the others, and one that still uses the old embedder sees only those not moved yet. If the
  `reembed` stops halfway, it stays so until you run it again. In a chain with a fallback, a query goes where a
  new memory goes: to the first embedder that gives the size most memories of its stamp have. So as long as a fallback
  answers in place of the new embedder, the memories already moved are not found until a `reembed` ends. With one
  embedder, or with the fallbacks down, they are.
  A text that the embedder refuses does not stop the others: `reembed` moves them, then raises an `EmbeddingError`
  that says which memories were left in the old space. Run it again. When almost every text is refused, `reembed`
  cannot tell that from an embedder that is down: it tries a few more, the shortest ones first, then stops, and the
  error says how many were not tried one by one.
- If the primary goes down during a merge and a fallback embeds the merged text, that memory moves to the fallback's
  space: the primary does not see it until you `reembed`.
- A `remember` cancelled while its database write is running still completes that write: SQLite work runs on
  a thread, and a thread cannot be stopped halfway. The caller sees the cancellation; the memory is there, even
  if the store is closed right after.
- The test suite runs offline: in CI the OpenAI and Cohere clients run against stand-in clients. The live
  check is `tests/test_live.py`, skipped unless you set `LIVE_TESTS=1` and the keys: on 14 November 2026 it passed against the OpenAI
  embeddings API (`text-embedding-3-large`), Gemini embeddings through Gemini's OpenAI-compatible endpoint
  (`gemini-embedding-2`), both native and at 256 dimensions, and Cohere rerank (`rerank-v3.5`). The Gemini run
  found that its endpoint leaves some of the order indexes of a batch empty; 2.0.1 keeps the reply's order then,
  and the check that this order is the order of the texts ran on Gemini. Since 2.0.7 a whole set of different indexes is
  followed. Without one, the order of the reply is kept only if no index is there, or they are all the same, or if one
  alone is empty and the others agree with that order, counting from 0: otherwise the reply is refused, and `reembed`
  asks for fewer texts at a time. On 1 January 2027, in batches of 2, 8 and 64 texts, Gemini's endpoint left out only the
  first index, the 0, and 2.0.7 passed the live tests on it (only on Gemini: OpenAI and Cohere were not run again). An
  endpoint that changes the order and gives no index at all or always the same, or that counts from 1, puts the last text
  first and leaves only that index empty, could still get past this, and nothing would show it: `reembed` would write
  vectors next to the wrong texts, and `calibrate` would suggest wrong thresholds. If you do not know how yours numbers a
  batch, use `reembed(..., batch=1)`, which never depends on the indexes, and run the order check in
  `tests/test_live.py` before you trust `calibrate`.

## Part of a larger system

This library is one piece of a multi-agent system I built, rewritten to stand on its own. The other piece
published so far:

- [llm-router](https://github.com/zerdastudio/llm-router): fallback chains, a spending cap per role reserved before each call, and a ledger of every attempt.

More about the system on my [GitHub profile](https://github.com/zerdastudio).

## License

MIT
