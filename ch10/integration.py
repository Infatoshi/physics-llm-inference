import threading
import time
from dataclasses import dataclass

import torch

from .api_design import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from .engine import EngineConfig, GenerationRequest, InferenceEngine
from .fastapi_server import InferenceServer, RateLimiter
from .model_loader import load_model
from .tokenizer_workers import TokenizerPool


@dataclass
class ServerConfig:
    dtype: torch.dtype = torch.float16
    block_size: int = 16
    max_batch_size: int = 256
    max_tokens_per_batch: int = 4096
    max_seq_len: int = 4096
    num_layers: int = 32
    num_heads: int = 32
    tokenizer_workers: int = 4
    vocab_size: int = 32000
    hidden_dim: int = 4096
    kv_cache_device: str = "cpu"
    rate_limit_rpm: int = 60
    host: str = "0.0.0.0"
    port: int = 8000


class LLMServer:
    def __init__(
        self,
        model_path: str | ServerConfig,
        config: ServerConfig | None = None,
    ):
        if isinstance(model_path, ServerConfig):
            config = model_path
            model_path = "demo-model"
        elif config is None:
            raise TypeError("LLMServer requires a ServerConfig instance")

        assert config is not None

        self.model_path = model_path
        self.config = config
        self.running = False
        self.model = load_model(
            model_path,
            config.dtype,
            vocab_size=config.vocab_size,
        )

        engine_config = EngineConfig(
            max_batch_size=config.max_batch_size,
            max_seq_len=config.max_seq_len,
            max_total_tokens=config.max_tokens_per_batch,
            vocab_size=config.vocab_size,
            hidden_dim=config.hidden_dim,
            block_size=config.block_size,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            kv_cache_dtype=config.dtype,
            kv_cache_device=config.kv_cache_device,
        )
        self.engine = InferenceEngine(engine_config, model_fn=self.model)

        self.tokenizer_pool = TokenizerPool(
            num_workers=config.tokenizer_workers,
        )

        self.server = InferenceServer(
            engine=self.engine,
            rate_limiter=RateLimiter(max_requests_per_minute=config.rate_limit_rpm),
        )

        self.engine_thread: threading.Thread | None = None

    def start(self):
        self.running = True
        self.engine_thread = threading.Thread(
            target=self._engine_loop,
            daemon=True,
        )
        self.engine_thread.start()

    def _engine_loop(self):
        while self.running:
            if self.engine.pending_queue.empty():
                time.sleep(0.001)
                continue

            request = self.engine.pending_queue.get()
            result = self.engine.generate(request)
            self.engine.results[result.request_id] = result

    def stop(self):
        self.running = False
        self.tokenizer_pool.shutdown()
        if self.engine_thread is not None:
            self.engine_thread.join(timeout=5.0)

    async def handle_request(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        prompt_text = " ".join(m.content for m in request.messages)
        prompt_tokens = self.tokenizer_pool.tokenize(prompt_text)

        gen_request = GenerationRequest(
            request_id=self.engine.allocate_request_id(),
            prompt_tokens=prompt_tokens,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )

        result = self.engine.generate(gen_request)

        return ChatCompletionResponse.create(
            model=request.model,
            content=f"[generated {result.completion_tokens} tokens]",
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            finish_reason=result.finish_reason,
        )

    def get_status(self) -> dict:
        return {
            "running": self.running,
            "config": {
                "max_batch_size": self.config.max_batch_size,
                "max_tokens_per_batch": self.config.max_tokens_per_batch,
                "max_seq_len": self.config.max_seq_len,
                "vocab_size": self.config.vocab_size,
                "block_size": self.config.block_size,
                "tokenizer_workers": self.config.tokenizer_workers,
                "rate_limit_rpm": self.config.rate_limit_rpm,
            },
            "engine_stats": self.engine.get_stats(),
            "tokenizer_stats": self.tokenizer_pool.get_stats(),
            "server_metrics": self.server.metrics.snapshot(),
        }


def explain_integration() -> str:
    return """
LLM Server Integration

Components wired together:
  1. load_model: creates the chapter's demo model callable
  2. InferenceEngine: runs model forward passes
  3. TokenizerPool: parallel text-to-token conversion
  4. InferenceServer: async HTTP handling
  5. RateLimiter: per-client request throttling
  6. ServerMetrics: monitoring and observability

Startup sequence:
  1. Load model onto GPU
  2. Initialize KV cache (sized from model config)
  3. Create scheduler
  4. Start tokenizer worker pool
  5. Start engine thread (daemon)
  6. Start FastAPI event loop

Request lifecycle:
  HTTP -> tokenize (async) -> schedule -> generate (GPU) -> stream back

Configuration:
  - ServerConfig bundles all tunable parameters
  - Block size: memory fragmentation tradeoff
  - Max batch size: concurrent request limit
  - Max tokens per batch: compute per step limit
  - Tokenizer workers: CPU parallelism for encoding

Production deployment:
  uvicorn server:app --host 0.0.0.0 --port 8000 --workers 1
  Single worker because GPU is the bottleneck.
  Add nginx reverse proxy and Prometheus for production.
"""


if __name__ == "__main__":
    print(explain_integration())

    print("\n" + "=" * 60)
    print("LLM Server Integration Demo")
    print("-" * 60)

    config = ServerConfig(
        vocab_size=1000,
        max_batch_size=8,
        tokenizer_workers=2,
    )

    server = LLMServer("book-demo", config)
    print("Server created with config:")
    print(f"  max_batch_size: {config.max_batch_size}")
    print(f"  tokenizer_workers: {config.tokenizer_workers}")
    print(f"  vocab_size: {config.vocab_size}")

    server.start()
    print("\nServer started, engine thread running")

    status = server.get_status()
    print(f"Status: running={status['running']}")
    print(f"Engine stats: {status['engine_stats']}")
    print(f"Tokenizer stats: {status['tokenizer_stats']}")

    server.stop()
    print("\nServer stopped")
