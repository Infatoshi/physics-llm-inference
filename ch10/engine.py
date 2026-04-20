import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from queue import Queue

import torch

from ch07.paged_memory import PagedKVCache
from ch07.scheduler import Scheduler, SchedulerConfig


class ContinuousBatchingScheduler(Scheduler):
    """Book-facing scheduler name used by the chapter 10 engine."""


@dataclass
class EngineConfig:
    max_batch_size: int = 32
    max_seq_len: int = 4096
    max_total_tokens: int = 32768
    vocab_size: int = 32000
    hidden_dim: int = 4096
    block_size: int = 16
    num_layers: int = 32
    num_heads: int = 32
    kv_cache_dtype: torch.dtype = torch.float16
    kv_cache_device: str = "cpu"


@dataclass
class GenerationRequest:
    request_id: int
    prompt_tokens: list[int]
    max_tokens: int = 2048
    temperature: float = 1.0
    top_p: float = 1.0
    stop_token_ids: list[int] = field(default_factory=list)


@dataclass
class GenerationResult:
    request_id: int
    output_tokens: list[int]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    time_to_first_token_ms: float
    total_time_ms: float

    @property
    def tokens_per_second(self) -> float:
        if self.total_time_ms == 0:
            return 0.0
        return self.completion_tokens / (self.total_time_ms / 1000)


class InferenceEngine:
    def __init__(
        self,
        config: EngineConfig,
        model_fn: Callable | None = None,
    ):
        if config.hidden_dim % config.num_heads != 0:
            raise ValueError(
                "hidden_dim must be divisible by num_heads for the KV cache"
            )

        self.config = config
        self.model_fn = model_fn
        self.scheduler = ContinuousBatchingScheduler(
            SchedulerConfig(
                max_running_requests=config.max_batch_size,
                max_tokens_per_batch=config.max_total_tokens,
            )
        )
        self.kv_cache = PagedKVCache(
            num_blocks=max(1, (config.max_total_tokens + config.block_size - 1) // config.block_size),
            block_size=config.block_size,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            head_dim=config.hidden_dim // config.num_heads,
            dtype=config.kv_cache_dtype,
            device=config.kv_cache_device,
        )

        self.pending_queue: Queue = Queue()
        self.results: dict[int, GenerationResult] = {}
        self.next_request_id = 0
        self.lock = threading.Lock()

        self.total_requests = 0
        self.total_tokens_generated = 0
        self.total_time_ms = 0.0

    def _dummy_model(
        self,
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = tokens.shape[0]
        logits = torch.randn(batch_size, self.config.vocab_size)
        return logits

    def submit_request(
        self,
        prompt_tokens: list[int],
        max_tokens: int = 2048,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stop_token_ids: list[int] | None = None,
    ) -> int:
        request_id = self.allocate_request_id()
        request = GenerationRequest(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_token_ids=stop_token_ids or [],
        )

        self.pending_queue.put(request)
        return request_id

    def allocate_request_id(self) -> int:
        with self.lock:
            request_id = self.next_request_id
            self.next_request_id += 1
        return request_id

    def _sample_token(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> int:
        if temperature == 0:
            return logits.argmax().item()

        probs = torch.softmax(logits / temperature, dim=-1)

        if top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            mask = cumsum - sorted_probs > top_p
            sorted_probs[mask] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum()
            probs = torch.zeros_like(probs).scatter_(0, sorted_indices, sorted_probs)

        return torch.multinomial(probs, 1).item()

    def _remove_waiting_request(self, request_id: int) -> None:
        self.scheduler.waiting = [
            req for req in self.scheduler.waiting if req.request_id != request_id
        ]

    def _admit_request(self, request: GenerationRequest) -> None:
        if len(request.prompt_tokens) > self.config.max_total_tokens:
            raise RuntimeError(
                "Prompt length exceeds scheduler capacity for a single request"
            )

        self.scheduler.add_request(
            request_id=request.request_id,
            prompt_len=len(request.prompt_tokens),
            max_tokens=request.max_tokens,
        )
        self.scheduler.schedule()

        if request.request_id not in self.scheduler.running:
            self._remove_waiting_request(request.request_id)
            raise RuntimeError(
                f"Request {request.request_id} could not be admitted to the scheduler"
            )

    def _generate_tokens(
        self,
        request: GenerationRequest,
    ) -> Iterator[int]:
        model_fn = self.model_fn or self._dummy_model
        tokens = torch.tensor([request.prompt_tokens], dtype=torch.long)
        cache_allocated = False

        self._admit_request(request)

        try:
            self.kv_cache.allocate_blocks(request.request_id, len(request.prompt_tokens))
            cache_allocated = True

            for _ in range(request.max_tokens):
                logits = model_fn(tokens)
                next_token = self._sample_token(
                    logits[0, -1] if logits.dim() == 3 else logits[0],
                    request.temperature,
                    request.top_p,
                )

                self.kv_cache.extend_blocks(request.request_id, 1)
                self.scheduler.update(
                    finished_ids=set(),
                    generated_tokens={request.request_id: 1},
                )
                yield next_token

                if next_token in request.stop_token_ids:
                    return

                tokens = torch.cat(
                    [
                        tokens,
                        torch.tensor([[next_token]], dtype=tokens.dtype),
                    ],
                    dim=1,
                )
        finally:
            self.scheduler.update(finished_ids={request.request_id}, generated_tokens={})
            if cache_allocated:
                self.kv_cache.free_blocks_for_request(request.request_id)

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        start_time = time.perf_counter()
        first_token_time = None
        output_tokens = []
        finish_reason = "length"

        for next_token in self._generate_tokens(request):
            if first_token_time is None:
                first_token_time = time.perf_counter()

            output_tokens.append(next_token)

            if next_token in request.stop_token_ids:
                finish_reason = "stop"
                break

        end_time = time.perf_counter()

        result = GenerationResult(
            request_id=request.request_id,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
            prompt_tokens=len(request.prompt_tokens),
            completion_tokens=len(output_tokens),
            time_to_first_token_ms=(first_token_time - start_time) * 1000 if first_token_time else 0,
            total_time_ms=(end_time - start_time) * 1000,
        )

        with self.lock:
            self.total_requests += 1
            self.total_tokens_generated += len(output_tokens)
            self.total_time_ms += result.total_time_ms

        return result

    def generate_stream(
        self,
        request: GenerationRequest,
    ) -> Iterator[int]:
        for next_token in self._generate_tokens(request):
            yield next_token

    def get_stats(self) -> dict:
        with self.lock:
            avg_time = self.total_time_ms / self.total_requests if self.total_requests > 0 else 0
            throughput = self.total_tokens_generated / (self.total_time_ms / 1000) if self.total_time_ms > 0 else 0
            kv_cache_stats = self.kv_cache.get_memory_usage()

            return {
                "total_requests": self.total_requests,
                "total_tokens": self.total_tokens_generated,
                "total_time_ms": self.total_time_ms,
                "avg_latency_ms": avg_time,
                "throughput_tokens_per_sec": throughput,
                "scheduler_running": self.scheduler.get_running_count(),
                "scheduler_waiting": self.scheduler.get_waiting_count(),
                "kv_cache_free_blocks": kv_cache_stats["free_blocks"],
                "kv_cache_utilization": kv_cache_stats["utilization"],
            }


def explain_engine() -> str:
    return """
Inference Engine Design

The engine orchestrates all components:
  - Model execution
  - PagedKVCache management
  - ContinuousBatchingScheduler admission
  - Tokenization

Request lifecycle:
  1. Submit: client sends prompt
  2. Tokenize: convert text to tokens
  3. Queue: add to pending requests
  4. Schedule: decide when to run
  5. Generate: run model iterations
  6. Stream/Return: send results back

Generation loop:
  1. Prefill: process prompt, fill KV cache
  2. Decode: generate tokens one at a time
  3. Sample: pick next token from logits
  4. Check: stop if EOS or max_tokens

Sampling strategies:
  - Temperature: scale logits before softmax
  - Top-p: nucleus sampling
  - Top-k: sample from top k tokens
  - Greedy: argmax (temperature=0)

Streaming:
  - Yield tokens as generated
  - Client sees partial response
  - Better perceived latency

Batched generation:
  - Multiple requests in single forward pass
  - ContinuousBatchingScheduler keeps the batch full
  - Different sequences at different stages
"""


if __name__ == "__main__":
    print(explain_engine())

    print("\n" + "=" * 60)
    print("Inference Engine Demo")
    print("-" * 60)

    config = EngineConfig(vocab_size=1000)
    engine = InferenceEngine(config)

    request = GenerationRequest(
        request_id=0,
        prompt_tokens=[1, 2, 3, 4, 5],
        max_tokens=20,
        temperature=1.0,
        stop_token_ids=[0],
    )

    result = engine.generate(request)

    print(f"Request ID: {result.request_id}")
    print(f"Prompt tokens: {result.prompt_tokens}")
    print(f"Completion tokens: {result.completion_tokens}")
    print(f"Finish reason: {result.finish_reason}")
    print(f"TTFT: {result.time_to_first_token_ms:.2f} ms")
    print(f"Total time: {result.total_time_ms:.2f} ms")
    print(f"Tokens/sec: {result.tokens_per_second:.1f}")

    print(f"\nEngine stats: {engine.get_stats()}")
