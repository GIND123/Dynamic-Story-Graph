"""Run a generation ladder on this machine, through a local Ollama server.

The paid runs use vLLM on a rented GPU (``dsg/infra/modal_generate.py``). This
is the same chapter loop -- the same prompts, extractor, state, guard and
records, from ``dsg.generate.run`` -- driven one request at a time against
Ollama, so a ladder fits a laptop GPU: 8 GB holds Qwen2.5-3B at 4 bits with room
for a 12k-token context. It does not draw best-of-k candidates or serve LoRA
adapters; conditions that need either are refused.

A 4-bit local model is not the bf16 model of the published runs, so a local
run is compared within itself, never against a published run.

Every model call is cached on disk by (model, messages, options), so an
interrupted run resumes by replaying: finished chapters come back from the cache
without touching the GPU. The output has the published runs' schema, so
``dsg.generate.score`` and ``dsg.eval.multiplicity`` read it unchanged.

    ollama pull qwen2.5:3b-instruct
    python -m dsg.generate.local --ladder canon --stories 10 --chapters 10 \\
        --out artifacts/generation/local-canon-pilot.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from dsg.generate.canon import Premise, build_premises, rotate_beats
from dsg.generate.conditions import (
    BASE_LADDER,
    CANON_LADDER,
    CHAPTER_SAMPLING,
    GUARDED_MEMORIES,
    RETRIEVAL_LADDER,
    build_summary_prompt,
    chapter_budget,
    check_conditions,
    memory_of,
    parse_selection,
    template_of,
    variant_of,
)
from dsg.generate.prompt import continuity_of, with_note
from dsg.generate.repair import repair_instruction
from dsg.generate.run import (
    apply_extraction,
    chapter_messages,
    check_chapter_against_state,
    clean_chapter,
    extraction_prompt,
    init_runs,
    record,
)
from dsg.llm.base import GenerationCache

LADDERS = {"canon": CANON_LADDER, "base": BASE_LADDER, "retrieval": RETRIEVAL_LADDER}
CHAPTER_OPTIONS = {"temperature": 0.8, "top_p": 0.95, "seed": 0,
                   "max_tokens": int(CHAPTER_SAMPLING["max_tokens"])}
AUX_OPTIONS = {"temperature": 0.0, "top_p": 1.0, "seed": 0, "max_tokens": 420}
# Waits, in seconds, before each retry of a failed request. A laptop GPU shared
# with the desktop can run out of memory mid-call; Ollama answers 500, unloads
# the model and serves the next request, so a wait and a retry recover a run.
RETRY_WAITS = (15.0, 60.0, 180.0)


def _transient(err: Exception) -> bool:
    """A server-side or connection failure worth retrying; a 4xx is not."""
    if isinstance(err, urllib.error.HTTPError):
        return err.code >= 500
    return isinstance(err, urllib.error.URLError | ConnectionError | TimeoutError)


class Ollama:
    """Chat completions from a local Ollama server, cached on disk."""

    def __init__(self, model: str, host: str = "http://localhost:11434",
                 cache: Path = Path("artifacts/cache/ollama.sqlite"), num_ctx: int = 12288,
                 timeout: float = 600.0, retry_waits: tuple[float, ...] = RETRY_WAITS,
                 sleep: Callable[[float], None] = time.sleep):
        self.model, self.host = model, host.rstrip("/")
        self.num_ctx, self.timeout = num_ctx, timeout
        self.retry_waits, self.sleep = retry_waits, sleep
        self.cache = GenerationCache(cache)
        self.calls = self.hits = self.retries = 0

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(len(self.retry_waits) + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except Exception as err:
                if attempt == len(self.retry_waits) or not _transient(err):
                    raise
                wait = self.retry_waits[attempt]
                self.retries += 1
                print(f"[local] {err}; retry {attempt + 1}/{len(self.retry_waits)} "
                      f"in {wait:.0f}s", file=sys.stderr, flush=True)
                self.sleep(wait)
        raise AssertionError("unreachable")

    def chat(self, messages: list[dict], temperature: float, top_p: float, seed: int,
             max_tokens: int) -> tuple[str, bool, int]:
        """(text, cut off at max_tokens, prompt tokens)."""
        options = {"temperature": temperature, "top_p": top_p, "seed": seed,
                   "num_predict": max_tokens, "num_ctx": self.num_ctx}
        key = GenerationCache.key(self.model, json.dumps([messages, options], sort_keys=True),
                                  max_tokens, temperature)
        self.calls += 1
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            out = json.loads(hit)
            return out["text"], out["truncated"], out["prompt_tokens"]
        data = self._post({"model": self.model, "messages": messages, "stream": False,
                           "options": options})
        out = {"text": data["message"]["content"],
               "truncated": data.get("done_reason") == "length",
               "prompt_tokens": int(data.get("prompt_eval_count", 0))}
        self.cache.put(key, self.model, json.dumps(messages), json.dumps(out),
                       {"options": options})
        return out["text"], out["truncated"], out["prompt_tokens"]


def check_local(conditions: tuple[str, ...]) -> None:
    check_conditions(conditions)
    for c in conditions:
        if parse_selection(c)[0] > 1:
            raise ValueError(f"{c!r}: best-of-k selection is not supported locally")
        if variant_of(c) == "tuned":
            raise ValueError(f"{c!r}: LoRA adapters are not served locally")
        if template_of(c) != "classic":
            raise ValueError(f"{c!r}: only the classic template runs locally")


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def run_ladder(premises: list[Premise], conditions: tuple[str, ...], chapters: int,
               words: int, llm: Ollama, out: Path,
               log: Callable[[str], None] = print) -> dict:
    """Generate every (story, condition) run, checkpointing after each chapter."""
    check_local(conditions)
    by_id = {p.story_id: p for p in premises}
    runs = init_runs(premises, conditions)
    records: list[dict] = []
    extraction_log: dict[str, str] = {}
    repairs = {"attempted": 0, "accepted": 0}
    t0 = time.time()

    def payload(done: int) -> dict:
        return {
            "meta": {
                "model": llm.model, "backend": "ollama", "num_ctx": llm.num_ctx,
                "stories": len(premises), "conditions": list(conditions),
                "chapters": chapters, "chapters_done": done, "words": words,
                "templates": ["classic"], "chapter_sampling": dict(CHAPTER_OPTIONS),
                "seconds": round(time.time() - t0, 1),
                "repairs_attempted": repairs["attempted"],
                "repairs_accepted": repairs["accepted"],
            },
            "premises": [p.to_json() for p in premises],
            "records": records,
            "extractions": extraction_log,
        }

    for chapter in range(1, chapters + 1):
        prompts = chapter_messages(runs, by_id, chapter, chapters, words)
        for run, messages in zip(runs, prompts, strict=True):
            premise = by_id[run.story_id]
            text, cut, prompt_tokens = llm.chat(messages, **CHAPTER_OPTIONS)
            run.chapters.append(clean_chapter(text))
            if memory_of(run.condition) == "rolling-summary":
                run.summary = llm.chat(_user(build_summary_prompt(run, run.chapters[-1])),
                                       **AUX_OPTIONS)[0].strip()
            if run.state is not None:
                raw = llm.chat(_user(extraction_prompt(run, run.chapters[-1])),
                               **AUX_OPTIONS)[0]
                if memory_of(run.condition) in GUARDED_MEMORIES:
                    conflicts = check_chapter_against_state(run, raw, run.chapters[-1])
                    if conflicts:
                        repairs["attempted"] += 1
                        fixed, cut, _ = llm.chat(
                            with_note(messages, repair_instruction(conflicts)),
                            **CHAPTER_OPTIONS)
                        run.chapters[-1] = clean_chapter(fixed)
                        raw = llm.chat(_user(extraction_prompt(run, run.chapters[-1])),
                                       **AUX_OPTIONS)[0]
                        if not check_chapter_against_state(run, raw, run.chapters[-1]):
                            repairs["accepted"] += 1
                extraction_log[f"{run.story_id}|{run.condition}|{chapter - 1}"] = raw
                apply_extraction(run, raw, run.chapters[-1])
            rec = record(
                run, premise, run.chapters[-1], chapter,
                prompt_chars=len("\n".join(m["content"] for m in messages)),
                prompt_tokens=prompt_tokens,
                word_budget=chapter_budget(premise, run, chapter, words),
                truncated=cut, continuity=continuity_of(messages),
            )
            row = rec.to_json()
            row["text"] = rec.text
            records.append(row)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload(chapter)) + "\n", encoding="utf-8")
        log(f"[local] chapter {chapter}/{chapters}: {len(runs)} runs, "
            f"{llm.calls} calls ({llm.hits} cached, {llm.retries} retried), "
            f"{time.time() - t0:.0f}s")
    return payload(chapters)


def keep_awake() -> bool:
    """Ask Windows not to idle-sleep while this process runs; released on exit.

    A ladder runs for hours, longer than a laptop's idle timer. Closing the lid
    still sleeps the machine. Elsewhere this does nothing.
    """
    if sys.platform != "win32":
        return False
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(
        es_continuous | es_system_required))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dsg.generate.local", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ladder", default="canon", choices=sorted(LADDERS))
    p.add_argument("--conditions", default="", help="comma-separated; overrides --ladder")
    p.add_argument("--stories", type=int, default=10)
    p.add_argument("--chapters", type=int, default=10)
    p.add_argument("--words", type=int, default=500)
    p.add_argument("--n-canon", type=int, default=8)
    p.add_argument("--seed", type=int, default=0, help="premise seed")
    p.add_argument("--beat-rotation", type=int, default=0)
    p.add_argument("--model", default="qwen2.5:3b-instruct")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--num-ctx", type=int, default=12288)
    p.add_argument("--cache", default="artifacts/cache/ollama.sqlite")
    p.add_argument("--out", required=True)
    p.add_argument("--keep-awake", action="store_true",
                   help="on Windows, hold off idle sleep until the run ends")
    args = p.parse_args(argv)
    conditions = (tuple(c.strip() for c in args.conditions.split(",") if c.strip())
                  or LADDERS[args.ladder])
    premises = rotate_beats(build_premises(n=args.stories, n_canon=args.n_canon,
                                           seed=args.seed), args.beat_rotation)
    if args.keep_awake and keep_awake():
        print("[local] idle sleep held off until this run ends", flush=True)
    llm = Ollama(args.model, args.host, Path(args.cache), args.num_ctx)
    print(f"[local] {len(premises)} stories x {len(conditions)} conditions x "
          f"{args.chapters} chapters, model={args.model}", flush=True)
    out = run_ladder(premises, conditions, args.chapters, args.words, llm, Path(args.out),
                     log=lambda m: print(m, flush=True))
    print(f"[local] wrote {args.out}: {len(out['records'])} chapters, "
          f"{out['meta']['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
