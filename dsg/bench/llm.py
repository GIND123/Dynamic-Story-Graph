"""The local model behind the benchmark runs: Ollama, cached, retried.

It extends the generation driver's client with the two request fields the
benchmarks need: ``think``, which turns a reasoning model's hidden reasoning on
or off, and ``schema``, a JSON schema the server constrains the reply to, so a
small model cannot answer in a shape the parser does not expect. Both are part
of the cache key, so a cached answer is only reused for the same request.
``ask_logprobs`` also returns the most likely tokens at each position of the
reply, for questions answered by one token whose probabilities are the answer.
"""

from __future__ import annotations

import json
from pathlib import Path

from dsg.generate.local import Ollama
from dsg.llm.base import GenerationCache

BENCH_CACHE = Path("artifacts/cache/bench.sqlite")


class BenchLLM(Ollama):
    """Chat requests for benchmark runs: greedy by default, cached on disk."""

    def __init__(self, model: str, cache: Path = BENCH_CACHE, num_ctx: int = 8192,
                 **kwargs) -> None:
        super().__init__(model, cache=cache, num_ctx=num_ctx, **kwargs)
        self.prompt_tokens = self.output_tokens = 0

    def ask(self, messages: list[dict], *, max_tokens: int = 512, temperature: float = 0.0,
            seed: int = 0, think: bool = False, schema: dict | None = None) -> str:
        options = {"temperature": temperature, "top_p": 1.0, "seed": seed,
                   "num_predict": max_tokens, "num_ctx": self.num_ctx}
        request = json.dumps([messages, options, think, schema], sort_keys=True)
        key = GenerationCache.key(self.model, request, max_tokens, temperature)
        self.calls += 1
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            return json.loads(hit)["text"]
        body: dict = {"model": self.model, "messages": messages, "stream": False,
                      "options": options, "think": think}
        if schema is not None:
            body["format"] = schema
        data = self._post(body)
        out = {"text": data["message"].get("content", ""),
               "thinking": data["message"].get("thinking", ""),
               "prompt_tokens": int(data.get("prompt_eval_count", 0)),
               "output_tokens": int(data.get("eval_count", 0)),
               "done_reason": data.get("done_reason", "")}
        self.prompt_tokens += out["prompt_tokens"]
        self.output_tokens += out["output_tokens"]
        self.cache.put(key, self.model, json.dumps(messages), json.dumps(out),
                       {"options": options, "think": think, "schema": schema is not None})
        return out["text"]

    def ask_logprobs(self, messages: list[dict], *, top: int = 10, max_tokens: int = 1,
                     think: bool = False) -> tuple[str, list[list[tuple[str, float]]]]:
        """A greedy reply and, per reply token, the ``top`` likeliest tokens with
        their log-probabilities (as the model scored them, before sampling)."""
        options = {"temperature": 0.0, "top_p": 1.0, "seed": 0,
                   "num_predict": max_tokens, "num_ctx": self.num_ctx}
        request = json.dumps([messages, options, think, {"top_logprobs": top}], sort_keys=True)
        key = GenerationCache.key(self.model, request, max_tokens, 0.0)
        self.calls += 1
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            out = json.loads(hit)
            return out["text"], [[(t, lp) for t, lp in pos] for pos in out["top"]]
        data = self._post({"model": self.model, "messages": messages, "stream": False,
                           "options": options, "think": think, "logprobs": True,
                           "top_logprobs": top})
        out = {"text": data["message"].get("content", ""),
               "top": [[[c["token"], c["logprob"]] for c in pos.get("top_logprobs") or []]
                       for pos in data.get("logprobs") or []],
               "prompt_tokens": int(data.get("prompt_eval_count", 0)),
               "output_tokens": int(data.get("eval_count", 0))}
        self.prompt_tokens += out["prompt_tokens"]
        self.output_tokens += out["output_tokens"]
        self.cache.put(key, self.model, json.dumps(messages), json.dumps(out),
                       {"options": options, "think": think, "top_logprobs": top})
        return out["text"], [[(t, lp) for t, lp in pos] for pos in out["top"]]
