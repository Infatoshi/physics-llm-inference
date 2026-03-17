"""
Chapter 10: Production Server

This chapter covers:
- OpenAI-compatible API design
- FastAPI server implementation
- Tokenizer worker pools
- Putting the inference engine together
- Benchmarking and metrics
"""

from .api_design import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageStats,
)
from .benchmark_ch10 import (
    BenchmarkConfig,
    BenchmarkResult,
    run_benchmark,
)
from .engine import (
    EngineConfig,
    GenerationResult,
    InferenceEngine,
)
from .fastapi_server import (
    InferenceServer,
    RateLimiter,
    ServerMetrics,
)
from .integration import (
    LLMServer,
    ServerConfig,
)
from .tokenizer_workers import (
    TokenizerPool,
    TokenizerWorker,
)

__all__ = [
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "UsageStats",
    "TokenizerPool",
    "TokenizerWorker",
    "InferenceEngine",
    "EngineConfig",
    "GenerationResult",
    "BenchmarkConfig",
    "BenchmarkResult",
    "run_benchmark",
    "InferenceServer",
    "RateLimiter",
    "ServerMetrics",
    "LLMServer",
    "ServerConfig",
]
