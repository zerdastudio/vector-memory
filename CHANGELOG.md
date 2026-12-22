# Changelog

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
