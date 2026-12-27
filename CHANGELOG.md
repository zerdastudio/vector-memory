# Changelog

## 2.0.4 (2026-12-27)

Fixes only: calls and return values stay as they were. A file gets one more index the first time it is opened, and
earlier versions read and write it as before. If you run one thing after upgrading, run `calibrate` again on your
thresholds.

The ones that could stop a store, or lose or hide a memory:

- A call that crossed a `close` could leave the store broken, with `sqlite3.ProgrammingError` on every later call.
  Now a call that crosses a `close` finishes or gets `StoreClosed`, and the store opens again. A call that began
  before a `close` no longer goes on in the store that a later call has opened.
- A `remember` cancelled during its database write lost the memory if the store was closed right after, and reads
  waiting at that moment failed with `AttributeError`. Now `close` waits for everything already started. A
  cancelled `close` leaves the store open or closed, never halfway.
- `calibrate` approved any `update_distance` when there were no duplicate pairs to check it against, and a wrong one
  makes the store drop new facts as repetitions. Now that is reported as a problem, and the command exits with 1.
- A store used in a second `asyncio.run` could raise `RuntimeError` when calls waited for each other, and their
  texts were not stored. Now it works. Two event loops at the same time are still not supported.
- After a merge or a `forget` that failed halfway, the next write saved the failed half in the history. Now a failed
  write leaves nothing behind.

Vector sizes, which the store now reads from the file each time instead of keeping a copy:

- A first call cancelled while the store was opening switched off the size check, and two sizes could end up under
  one stamp.
- After a `reembed` that failed halfway a second size could enter a stamp, and `recall` could fail during a `reembed`
  that changes a stamp's size.
- A write that failed still bound its stamp to a size, and the right one was refused until the store was reopened.
- When two first memories under a new stamp came back with two sizes while another write was running, the second was
  refused without trying the next embedder. Now the chain is asked again.
- A stamp with no active memories left (forgotten, or merged into another space) kept refusing a new size.
- `EmbedderChain.embed_from` also takes a tuple of sizes for a stamp in `known`. If you wrote a chain of your own that
  reads `known`, it can get a tuple from a `recall` made while a `reembed` changes the size of a stamp.

`calibrate`:

- It measures what the store measures: float32 unit vectors, and texts without spaces at the edges. Two pairs that
  the store cannot tell apart no longer count as separated.
- An incomplete or malformed pair in the pairs file exits with 2, before any call to the provider. It could exit
  with 1, the code for "the model does not separate them".
- Text that the terminal's encoding cannot write is escaped. It made a good model exit with 1.
- The suggested update threshold stays below the closest unrelated pair too.
- A duplicate farther apart than a paraphrase is no longer a problem, since a paraphrase may be an update. A
  duplicate farther apart than an unrelated pair is one. In between, the merge threshold has to be above the
  duplicate too, or the store would keep it twice.
- A suggested threshold is printed with all its digits when three decimals would not pass the tool's own check.

The rest:

- `recall` with a reranker leaves out a memory forgotten while the reranker was working, and returns one merged
  meanwhile with its new text, unless the merge moved it to another space. It returned the old text of both.
- A reranker object whose `len()` is 0 was skipped without a word.
- An embedder that returns a mapping, a set or a string, as its whole reply or as one of the vectors, or a vector of
  strings or booleans, now counts as failed, and the chain goes on.
  The keys of a mapping could be stored as if they were the vector.
- Vectors with very small numbers, when they are not refused as zeros, are stored with the right length.
  For this, vectors are scaled in double precision, and a distance can differ from 2.0.3 in its last digits (by less
  than 0.000001).
- The warning about memories in other spaces counts all of them when one stamp has two sizes. `stats` counts all of
  them too when the name it gives to a space ("stamp (3 numbers)") is the stamp of another one.
- `remember` raises `ValueError` for a confidence that is an integer too long for a float. It raised `OverflowError`.
  So does `recall` for such a score from a reranker.
- `get` and `forget` raise `KeyError`, and `history` returns an empty list, for an id beyond 64 bits. They raised
  `OverflowError`.
- `HashingEmbedder` and `OverlapReranker`, the toys for tests and demos, read the letters and vowel signs of every
  alphabet, and not only ASCII. Words are still what stands between spaces and punctuation. The toy vectors of texts
  with non-ASCII letters change: `reembed` does not redo them, so start a toy store again.
- The docstring of `recall` says that `candidates` is never fewer than `k`, and the README that one database file
  takes one `MemoryStore`, not only one process.

## 2.0.3 (2026-12-22)

- README only: "Where it comes from" now says that the versions that lived inside the original system were never
  released as a package (it said "never published"). The code is the same as 2.0.2; this release brings the
  corrected README to the PyPI page.

## 2.0.2 (2026-12-19)

- The PyPI package is now `zerda-vector-memory`, next to `zerda-llm-router`. The import name stays
  `vector_memory` and the code is the same as 2.0.1. `vector-memory` on PyPI stays as a last release that installs
  this package. Coming from 2.0.1: `pip uninstall vector-memory`, then `pip install zerda-vector-memory`. If
  `import vector_memory` fails after an in-place upgrade:
  `pip install --force-reinstall --no-deps zerda-vector-memory`.

## 2.0.1 (2026-11-14)

- When an embedding endpoint leaves some of a batch's order indexes empty (seen on Gemini's OpenAI-compatible
  endpoint), the vectors keep the order of the reply, which is the order of the texts. Live batch-order test.

## 2.0.0 (2026-11-14)

First public release: the memory layer of a multi-agent system I built, rewritten as a standalone library with its
own test suite. Vectors stamped with the model that made them, add/update/merge by distance, nothing stored is
deleted, rerank, and a calibration tool for the thresholds. Live check against OpenAI, Gemini and Cohere on
14 November 2026.
