"""agent-breaker: token & retry circuit breaker for AI agents."""

__version__ = "1.0.0"

from src.breaker import CircuitBreaker
from src.config import BreakerConfig
from src.detector import estimate_cost_usd, hash_payload, jaccard_similarity, normalize_text
from src.store import BreakerStore

__all__ = [
    "__version__",
    "BreakerConfig",
    "BreakerStore",
    "CircuitBreaker",
    "estimate_cost_usd",
    "hash_payload",
    "jaccard_similarity",
    "normalize_text",
]
