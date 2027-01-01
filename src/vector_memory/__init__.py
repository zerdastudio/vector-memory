"""Long-term memory for LLM agents: stamped embeddings, add/update/merge dedup, rerank, threshold calibration."""
import warnings

# `python -m vector_memory.calibrate` imports this package first, and the package that module: Python warns that it
# will run it a second time. It keeps no state, so nothing goes wrong, and under `-W error` the command did not start.
warnings.filterwarnings("ignore", r"'vector_memory\.calibrate' found in sys\.modules", RuntimeWarning)

from .calibrate import Calibration, calibrate  # noqa: E402
from .embedders import (DOCUMENT, QUERY, Embedder, EmbedderChain, EmbeddingError, HashingEmbedder,
                        OpenAIEmbedder)
from .rerank import CohereReranker, OverlapReranker
from .store import ADD, MERGE, UPDATE, Decision, Hit, MemoryStore, Reranker, StoreClosed

__version__ = "2.0.7"

__all__ = [
    "Calibration", "calibrate", "DOCUMENT", "QUERY", "Embedder", "EmbedderChain", "EmbeddingError",
    "HashingEmbedder", "OpenAIEmbedder", "CohereReranker", "OverlapReranker", "ADD", "MERGE", "UPDATE",
    "Decision", "Hit", "MemoryStore", "Reranker", "StoreClosed",
]
