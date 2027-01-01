"""Do the numbers discriminate? Measure it before trusting a threshold.

A dedup threshold is a distance. Whether 0.30 means "same subject" or "anything at all" depends entirely on the
embedding model, and a wrong threshold fails silently: every new memory is added, or every one is merged, and
nothing goes red. So this measures, on pairs you choose:

- duplicates: the same fact with trivial edits             -> should be UPDATE
- paraphrases: the same fact in other words                -> should be MERGE (an UPDATE would drop the new words)
- unrelated: different facts                               -> should be ADD

The merge threshold has to fall between the farthest paraphrase, or a duplicate that is farther still, and the
closest unrelated pair. If paraphrases and unrelated pairs overlap, no threshold can work with this model, and the
report says so. The update threshold has to fall between the farthest duplicate and the closest paraphrase: if there
is no room, that is a problem too, unless you give one that stays below the paraphrases: the farther duplicates go to the
merger then. It can only be checked against duplicates: without any, the report says that too, as a problem, but for 0,
which means no updates at all.

    python -m vector_memory.calibrate examples/pairs.toml --model text-embedding-3-small

Exit codes: 0 separates, 1 does not (or a threshold you gave does not fit), 2 nothing measured because of the
setup (key, SDK, pairs file), 3 nothing measured because the embedding calls failed.
"""
from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import tomllib
from dataclasses import dataclass, field

import numpy as np

from .embedders import DOCUMENT, Embedder, EmbedderChain, EmbeddingError
from .store import _UPDATE, _distances, _unit

Pair = tuple[str, str]

# Exit codes of the command line tool.
EXIT_OK = 0                # the model separates the pairs, and the thresholds given (if any) fit
EXIT_NOT_SEPARATED = 1     # measured: the model does not separate them, or a threshold does not fit
EXIT_SETUP = 2             # nothing measured: no key, no SDK, an unreadable or incomplete pairs file
EXIT_FAILED = 3            # nothing measured: the embedding calls failed


@dataclass
class Calibration:
    model_id: str
    distances: dict[str, list[tuple[str, str, float]]]
    suggested_update: float | None
    suggested_merge: float | None
    problems: list[str] = field(default_factory=list)

    def worst(self, group: str, fn) -> float | None:
        values = [d for _, _, d in self.distances.get(group, [])]
        return fn(values) if values else None

    @property
    def discriminates(self) -> bool:
        para, unrel = self.worst("paraphrases", max), self.worst("unrelated", min)
        return para is not None and unrel is not None and para < unrel

    def report(self) -> str:
        lines = [f"model: {self.model_id}", ""]
        for group in ("duplicates", "paraphrases", "unrelated"):
            rows = self.distances.get(group, [])
            if not rows:
                continue
            lines.append(f"{group} (cosine distance)")
            for a, b, d in sorted(rows, key=lambda r: r[2]):
                lines.append(f"  {d:6.3f}  {a[:40]!r} ~ {b[:40]!r}")
            lines.append("")
        para, unrel = self.worst("paraphrases", max), self.worst("unrelated", min)
        if para is not None and unrel is not None:
            lines.append(f"farthest paraphrase {para:.3f}, closest unrelated {unrel:.3f}, gap {unrel - para:+.3f}")
        update_range, merge_range = _ranges(self.distances)
        if self.suggested_update is not None:
            lines.append(f"suggested update_distance: {_digits(self.suggested_update, *update_range)}")
        elif self.distances.get("duplicates"):
            lines.append("no update_distance to suggest: a duplicate is as far apart as another pair")
        if self.suggested_merge is not None:
            lines.append(f"suggested merge_distance:  {_digits(self.suggested_merge, *merge_range)}")
            closest = self.worst("paraphrases", min)   # always below the merge threshold
            if self.suggested_update is None and closest is not None and closest < _UPDATE:
                lines.append("  with it, give the store an update_distance below it too, of "
                             f"{_digits(closest, -math.inf, closest)} or less: with the default, {_UPDATE}, an update")
                lines.append("  would take the closest paraphrase for a duplicate, and not keep its new words")
        lines += [f"PROBLEM: {p}" for p in self.problems]
        lines.append("verdict: " + ("the model separates them" if self.discriminates and not self.problems
                                    else "do not trust these thresholds"))
        return "\n".join(lines)


def _ranges(distances: dict[str, list[tuple[str, str, float]]]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Where the update and the merge threshold can be: above the first number, up to the second. A group without
    pairs sets no limit."""
    def worst(group, fn, missing):
        return fn((d for _, _, d in distances.get(group, [])), default=missing)
    duplicate, paraphrase = worst("duplicates", max, -math.inf), worst("paraphrases", max, -math.inf)
    unrelated = worst("unrelated", min, math.inf)
    # a duplicate past the merge threshold would be stored twice; one past another fact is a problem of its own
    merge_low = max(paraphrase, duplicate) if duplicate < unrelated else paraphrase
    return (duplicate, min(worst("paraphrases", min, math.inf), unrelated)), (merge_low, unrelated)


def _digits(value: float, low: float, high: float) -> str:
    """Three decimals, or all of them when the rounded number would fall outside (low, high]."""
    short = f"{value:.3f}"
    return short if low < float(short) <= high else repr(value)


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(_distances(a[None, :], b)[0])


async def calibrate(embedder: Embedder | EmbedderChain, *, paraphrases: list[Pair], unrelated: list[Pair],
                    duplicates: list[Pair] = (), update_distance: float | None = None,
                    merge_distance: float | None = None) -> Calibration:
    """Measure the pairs, and suggest the thresholds that fit them, or say what is wrong.

    The texts go to the embedder together, in one call; a store sends them one at a time. If the model gives a text
    another vector when other texts are beside it, the distances in the store can differ from these."""
    chain = embedder if isinstance(embedder, EmbedderChain) else EmbedderChain([embedder])
    if not paraphrases or not unrelated:
        raise ValueError("calibration needs at least one paraphrase pair and one unrelated pair")
    groups = {"duplicates": list(duplicates), "paraphrases": list(paraphrases), "unrelated": list(unrelated)}
    # measure what the store will measure: it strips the texts, and keeps unit vectors in float32
    texts = sorted({t.strip() for pairs in groups.values() for pair in pairs for t in pair})
    vectors, model_id, position = await chain.embed_from(texts, DOCUMENT)
    if position:
        raise RuntimeError(f"the primary embedder failed and fallback #{position} ({model_id}) answered: this "
                           "would calibrate the wrong model")
    by_text = {t: _unit(v) for t, v in zip(texts, vectors)}
    distances = {g: [(a, b, _distance(by_text[a.strip()], by_text[b.strip()])) for a, b in pairs]
                 for g, pairs in groups.items()}

    def worst(group, fn):
        values = [d for _, _, d in distances[group]]
        return fn(values) if values else None

    problems = []
    para_max, unrel_min = worst("paraphrases", max), worst("unrelated", min)
    (_, update_limit), (merge_low, _) = _ranges(distances)
    suggested_merge = None
    if para_max < unrel_min:
        suggested_merge = (merge_low + unrel_min) / 2
    else:
        problems.append(f"paraphrases reach {para_max:.3f} but unrelated pairs start at {unrel_min:.3f}: "
                        "no merge threshold separates them with this model")
    suggested_update = None
    dup_max = worst("duplicates", max)
    if dup_max is not None:
        if dup_max < update_limit:
            suggested_update = (dup_max + update_limit) / 2
        elif dup_max >= unrel_min:
            problems.append(f"duplicates reach {dup_max:.3f} but unrelated pairs start at {unrel_min:.3f}: "
                            "no update threshold separates them with this model")
        elif update_distance is None:   # the one given is reported below
            advice = "" if suggested_merge is None else (
                f". One of {_digits(update_limit, -math.inf, update_limit)} or less loses no words, and leaves the farther "
                "duplicates to the merger, if the store has one: if that is what you want, give it here and to the store")
            problems.append(f"duplicates reach {dup_max:.3f} but paraphrases start at {update_limit:.3f}: "
                            f"no update threshold separates them with this model{advice}")
    if update_distance is not None and merge_distance is not None and not (
            0 <= update_distance < merge_distance <= 2):
        problems.append(f"update_distance {update_distance} and merge_distance {merge_distance}: the store needs "
                        "0 <= update < merge <= 2")
    if merge_distance is not None and not (merge_low < merge_distance <= unrel_min):
        problems.append(f"merge_distance {merge_distance} is outside ({merge_low:.3f}, {unrel_min:.3f}]")
    if update_distance == 0:
        pass   # no updates at all: there is nothing to check, and no text can be lost
    elif update_distance is not None and dup_max is None:
        problems.append(f"update_distance {update_distance} cannot be checked: there are no duplicate pairs")
    elif update_distance is not None and not (dup_max < update_distance <= update_limit):
        if dup_max < update_limit:
            problems.append(f"update_distance {update_distance} is outside ({dup_max:.3f}, {update_limit:.3f}]")
        elif not 0 <= update_distance <= update_limit:   # below the closest paraphrase no words can be lost
            problems.append(f"update_distance {update_distance}: no value fits. A duplicate is at {dup_max:.3f} and a "
                            f"pair that is not one at {update_limit:.3f}: an update would drop its new words")
    return Calibration(model_id, distances, suggested_update, suggested_merge, problems)


def load_pairs(path: str) -> dict[str, list[Pair]]:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    groups = {g: data.get(g, []) for g in ("duplicates", "paraphrases", "unrelated")}
    for g, pairs in groups.items():
        if not isinstance(pairs, list):
            raise ValueError(f"{g} must be a list of pairs")
        for p in pairs:
            if not (isinstance(p, list) and len(p) == 2 and all(isinstance(t, str) and t.strip() for t in p)):
                raise ValueError(f"{g}: {p!r:.80} is not a pair of texts")
    return {g: [tuple(p) for p in pairs] for g, pairs in groups.items()}


def _print(text: str, file) -> None:
    """A character that the output cannot write is escaped. One closed by its reader (`| head`) changes nothing."""
    encoding = getattr(file, "encoding", None) or "utf-8"
    try:
        print(text.encode(encoding, "backslashreplace").decode(encoding), file=file, flush=True)
    except BrokenPipeError:   # what is left in the buffer goes nowhere, or Python fails again when it ends
        os.dup2(os.open(os.devnull, os.O_WRONLY), file.fileno())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that an embedding model separates paraphrases from "
                                                 "unrelated texts, and suggest dedup thresholds.")
    parser.add_argument("pairs", help="a TOML file with duplicates, paraphrases and unrelated pairs")
    parser.add_argument("--model", default="text-embedding-3-small")
    parser.add_argument("--dimensions", type=int)
    parser.add_argument("--base-url", help="an OpenAI-compatible endpoint")
    parser.add_argument("--key-env", default="OPENAI_API_KEY", help="the variable that holds the API key")
    parser.add_argument("--update-distance", type=float)
    parser.add_argument("--merge-distance", type=float)
    args = parser.parse_args(argv)
    key = os.environ.get(args.key_env, "").strip()
    if not key:
        _print(f"{args.key_env} is empty", sys.stderr)
        return EXIT_SETUP
    try:
        pairs = load_pairs(args.pairs)
        if not pairs["paraphrases"] or not pairs["unrelated"]:
            raise ValueError(f"{args.pairs} needs at least one paraphrases pair and one unrelated pair")
    except (OSError, ValueError, TypeError, RecursionError) as e:   # tomllib.TOMLDecodeError is a ValueError
        _print(f"cannot use {args.pairs}: {e}", sys.stderr)
        return EXIT_SETUP
    try:
        from .embedders import OpenAIEmbedder
        embedder = OpenAIEmbedder(args.model, api_key=key, base_url=args.base_url, dimensions=args.dimensions)
    except ImportError as e:
        _print(f"the openai SDK is missing ({e}): pip install -e \".[openai]\"", sys.stderr)
        return EXIT_SETUP
    except Exception as e:   # the SDK refuses what it was given, a malformed --base-url for one
        _print(f"cannot set up the openai client: {type(e).__name__}: {e}", sys.stderr)
        return EXIT_SETUP
    try:
        result = asyncio.run(calibrate(embedder, **pairs, update_distance=args.update_distance,
                                       merge_distance=args.merge_distance))
    except (EmbeddingError, RuntimeError) as e:
        _print(f"could not measure: {e}", sys.stderr)
        return EXIT_FAILED
    _print(result.report(), sys.stdout)
    return EXIT_OK if result.discriminates and not result.problems else EXIT_NOT_SEPARATED


if __name__ == "__main__":
    raise SystemExit(main())
