"""Answer the benchmarks' model calls on a rented GPU, into the harness's own cache.

The benchmark commands in ``docs/RUN_BENCHMARKS.md`` ask one question at a time
and cache every reply. This module makes the same calls, through the same code,
many at once: a container starts a model server, works through the calls a
command would make, and keeps the replies in the harness's cache format. The
cache is then merged into ``artifacts/cache/`` and the documented commands,
given the same ``--model``, run on any machine without a GPU by replaying it.
Scores are only ever produced by those commands.

Two servers: Ollama, for the models the runbook names, and vLLM, for larger
ones. A vLLM model is addressed by a short name (``MODELS``); ``:low``,
``:medium``, ``:high`` or ``:think`` after it turns reasoning on, and is part of
the cache key.

    modal run dsg/infra/modal_bench.py --model gpt-oss-120b --steps ff-official:low,ff-dsg:low

Every job has a hard time limit (``--minutes``) after which the container is
stopped, and the cache is saved every minute, so a stopped job resumes.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

app = modal.App("dsg-bench")
weights = modal.Volume.from_name("dsg-weights", create_if_missing=True)
results = modal.Volume.from_name("dsg-results", create_if_missing=True)
VOLUMES = {"/weights": weights, "/results": results}
REPO = "/root/repo"
DATA = ("project-dialogism-novel-corpus", "FlawedFictions", "flawedfictions_hf", "evolvtrip_hf",
        "memoryagentbench")
DEPS = ("numpy", "pandas>=2.2", "pyarrow>=15", "nltk>=3.9")

# name: (Hugging Face id, vLLM arguments)
MODELS = {
    "gpt-oss-120b": ("openai/gpt-oss-120b", ["--max-model-len", "24576",
                                             "--reasoning-parser", "openai_gptoss"]),
    "gemma-4-31b": ("google/gemma-4-31B-it", ["--max-model-len", "12288",
                                              "--reasoning-parser", "gemma4",
                                              "--limit-mm-per-prompt", '{"image":0,"audio":0}']),
    "qwen4-35b-a3b": ("Qwen/Qwen4-35B-A3B-FP8", ["--max-model-len", "16384",
                                                 "--reasoning-parser", "qwen3",
                                                 "--tokenizer", "tokenizer-compat",
                                                 "--limit-mm-per-prompt",
                                                 '{"image":0,"video":0}']),
}
LARGE = {"gemma-4-31b"}  # served on an H200
REASONING_ROOM = 8000  # extra tokens for hidden reasoning, on top of the caller's limit


def _with_repo(image: modal.Image) -> modal.Image:
    image = image.run_commands("python -c \"import nltk; nltk.download('punkt_tab',"
                               " download_dir='/usr/share/nltk_data')\"")
    for name in DATA:
        image = image.add_local_dir(f"data/bench/{name}", f"{REPO}/data/bench/{name}",
                                    ignore=[".git", ".git/**"])
    return image.add_local_python_source("dsg")


ollama_image = _with_repo(
    modal.Image.debian_slim(python_version="3.11").apt_install("curl", "zstd", "ca-certificates")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh").pip_install(*DEPS))
vllm_image = _with_repo(
    modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.36.0", *DEPS)
    .env({"HF_HOME": "/weights/hf"}))


# ------------------------------------------------------------------ servers
def _wait(url: str, proc: subprocess.Popen, seconds: int = 1500) -> None:
    t0 = time.time()
    while time.time() - t0 < seconds:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            urllib.request.urlopen(url, timeout=5).read()
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(3)
    raise RuntimeError("server did not start")


def _post(url: str, body: dict, timeout: float = 1500.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as err:
        raise RuntimeError(f"{err.code}: {err.read()[:600]!r}") from err


HARMONY = ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
           "Knowledge cutoff: 2024-06\nCurrent date: 2026-12-31\n\nReasoning: {effort}\n\n"
           "# Valid channels: analysis, commentary, final. Channel must be included for every "
           "message.<|end|><|start|>user<|message|>{prompt}<|end|><|start|>assistant")


# Qwen4's published chat template (tokenizer-compat/chat_template.jinja) for one user message.
# vLLM's chat route for this model needs the repository's own code; plain completions do not.
QWEN4 = ("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
         "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>{close}")


def _qwen4_post(base: str, name: str, effort: str, body: dict) -> dict:
    opts = body["options"]
    req = {"model": name, "prompt": QWEN4.format(
               effort="high" if effort else "off", close="" if effort else "</think>",
               prompt=body["messages"][-1]["content"]),
           "max_tokens": opts["num_predict"] + (REASONING_ROOM if effort else 0),
           "temperature": opts["temperature"], "top_p": opts["top_p"], "seed": opts["seed"],
           "skip_special_tokens": False}  # or the end-of-thinking mark is dropped
    if body.get("format"):
        req["structured_outputs"] = {"json": body["format"]}
    if body.get("logprobs"):
        req["logprobs"] = body["top_logprobs"]
    got = _post(f"{base}/v1/completions", req)
    choice = got["choices"][0]
    think, mark, text = choice["text"].partition("</think>") if effort else ("", "x",
                                                                             choice["text"])
    lp = choice.get("logprobs") or {}
    text = text.replace("<|im_end|>", "").strip() if mark else ""
    return {"message": {"content": text, "thinking": think},
            "logprobs": [{"top_logprobs": [{"token": t, "logprob": p} for t, p in pos.items()]}
                         for pos in lp.get("top_logprobs") or []],
            "prompt_eval_count": got["usage"]["prompt_tokens"],
            "eval_count": got["usage"]["completion_tokens"],
            "done_reason": choice.get("finish_reason") or ""}


def vllm_post(base: str, name: str, effort: str, body: dict) -> dict:
    """Send an Ollama-shaped chat request to vLLM and return an Ollama-shaped reply."""
    opts, harmony = body["options"], name.startswith("gpt-oss")
    limit = opts["num_predict"]
    if name.startswith("qwen4"):
        return _qwen4_post(base, name, effort, body)
    if body.get("logprobs") and harmony:
        # The letter is the first token of the final channel, after the reasoning.
        got = _post(f"{base}/v1/completions", {
            "model": name, "prompt": HARMONY.format(effort=effort or "low",
                                                    prompt=body["messages"][-1]["content"]),
            "max_tokens": 3000, "temperature": 0.0, "logprobs": body["top_logprobs"],
            "skip_special_tokens": False, "spaces_between_special_tokens": False})
        lp = got["choices"][0]["logprobs"]
        tokens, at = lp["tokens"], None
        for i in range(2, len(tokens)):
            if tokens[i] == "<|message|>" and tokens[i - 1].strip() == "final":
                at = i + 1
        top = []
        if at is not None and at < len(tokens):
            top = [{"top_logprobs": [{"token": t, "logprob": p}
                                     for t, p in lp["top_logprobs"][at].items()]}]
        text = tokens[at] if top else ""
        return {"message": {"content": text}, "logprobs": top,
                "prompt_eval_count": got["usage"]["prompt_tokens"],
                "eval_count": got["usage"]["completion_tokens"]}
    req: dict = {"model": name, "messages": body["messages"], "temperature": opts["temperature"],
                 "top_p": opts["top_p"], "seed": opts["seed"]}
    if harmony:
        req["reasoning_effort"] = effort or "low"
    else:
        req["chat_template_kwargs"] = {"enable_thinking": bool(effort)}
    req["max_tokens"] = limit + (REASONING_ROOM if harmony or effort else 0)
    if body.get("format"):
        req["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "reply", "schema": body["format"]}}
    if body.get("logprobs"):
        req.update(logprobs=True, top_logprobs=body["top_logprobs"])
    got = _post(f"{base}/v1/chat/completions", req)
    choice = got["choices"][0]
    msg = choice["message"]
    return {"message": {"content": msg.get("content") or "",
                        "thinking": msg.get("reasoning") or msg.get("reasoning_content") or ""},
            "logprobs": [{"top_logprobs": [{"token": t["token"], "logprob": t["logprob"]}
                                           for t in pos["top_logprobs"]]}
                         for pos in ((choice.get("logprobs") or {}).get("content") or [])],
            "prompt_eval_count": got["usage"]["prompt_tokens"],
            "eval_count": got["usage"]["completion_tokens"],
            "done_reason": choice.get("finish_reason") or ""}


# -------------------------------------------------------------------- steps
def _each(pool: ThreadPoolExecutor, label: str, fn, items) -> None:
    items, t0, bad = list(items), time.time(), 0
    futures = [pool.submit(fn, x) for x in items]
    for i, f in enumerate(futures, 1):
        try:
            f.result()
        except Exception as err:  # one failed call is retried by the replay, not fatal here
            bad += 1
            if bad <= 3:
                print(f"[bench] {label}: {type(err).__name__}: {str(err)[:400]}", flush=True)
            if bad >= 25 and bad > i / 2:
                for g in futures:
                    g.cancel()
                raise RuntimeError(f"{label}: too many failures") from err
        if i % max(1, len(items) // 8) == 0:
            print(f"[bench] {label}: {i}/{len(items)} {time.time() - t0:.0f}s", flush=True)


def _step(step: str, llm, pool: ThreadPoolExecutor, limit: int | None) -> None:
    from dataclasses import replace

    kind, _, arg = step.partition("@")
    if kind in ("ff-vote", "ff-graded"):  # ff-graded@100: the tuning stories
        from dsg.bench import flawedfictions as ff
        from dsg.bench import flawedfictions_graded as fg

        stories = ff.balanced_subset(ff.load(), int(arg) if arg else limit)
        _each(pool, step, lambda s: fg.run([s], llm, kind[3:]), stories)
    elif kind.startswith("ff-"):
        from dsg.bench import flawedfictions as ff

        n, _, tokens = arg.partition("/")  # ff-official@40/4096: stories / reply limit
        cap = int(tokens) if tokens else 1500
        stories = ff.balanced_subset(ff.load(), int(n) if n else limit)
        _each(pool, step, lambda s: ff.run([s], llm, kind[3:], cap), stories)
    elif kind.startswith("evolvtrip-"):
        from dsg.bench import evolvtrip as ev

        cond = kind.removeprefix("evolvtrip-")
        _each(pool, step, lambda it: ev.run_model([it], llm, False, condition=cond),
              ev.load()[:limit])
    elif kind == "pdnc":  # pdnc@dev, pdnc@test/1.01 (threshold), pdnc@test/1.01/7 (options)
        from dsg.bench import pdnc_ask as pa
        from dsg.bench import pdnc_dialogue as pd

        split, tau, k = (arg.split("/") + ["", ""])[:3]
        prompts = []
        for name in pa._split(split, pd.ROOT):
            book = pd.with_cast(pd.load_book(pd.ROOT / name, pd._index()), "speaking")
            reader = pd.Reader(book, pd.PRESETS["full"], "text")
            reader.read(causal=False)
            prompts += [q.prompt for q in pa.questions(book, reader.belief,
                                                       float(tau) if tau else pa.TAU,
                                                       int(k) if k else pa.K)]
        _each(pool, step, lambda p: llm.ask_logprobs([{"role": "user", "content": p}], top=10),
              prompts[:limit])
    elif kind in ("fc", "fc-nokind", "fc-long"):  # fc@mh_64k+sh_262k
        from dsg.bench import factconsolidation as fc

        splits = fc.load()
        for name in arg.split("+"):
            split = splits[name]
            if kind == "fc-long":
                import pandas as pandas

                ctx = {str(r["metadata"]["source"]).removeprefix("factconsolidation_"):
                       str(r["context"]) for _, r in pandas.read_parquet(fc.DATA).iterrows()}[name]
                _each(pool, f"{kind} {name}", lambda q, c=ctx: llm.ask(
                    fc.long_context_messages(c, q), max_tokens=64), split.questions[:limit])
                continue
            check = kind == "fc"
            fc.run_split(split, llm, limit=1, kind_check=check)  # extraction, in order
            chunk = [replace(split, questions=split.questions[i:i + 5],
                             answers=split.answers[i:i + 5], ids=split.ids[i:i + 5])
                     for i in range(0, len(split.questions[:limit]), 5)]
            _each(pool, f"{kind} {name}",
                  lambda s, c=check: fc.run_split(s, llm, kind_check=c), chunk)
    else:
        raise ValueError(f"unknown step {step!r}")


def _e2(host: str, cache: Path) -> None:
    from dsg.generate import local
    from dsg.generate.canon import build_premises, rotate_beats

    premises = rotate_beats(build_premises(n=16, n_canon=8, seed=0), 0)
    llm = local.Ollama("qwen2.5:3b-instruct", host, cache, 12288)
    conditions = ("base:last-chapter", "base:full-context", "base:rolling-summary",
                  "base:canon-state", "base:canon-hybrid")

    def one(job) -> None:
        premise, condition = job
        local.run_ladder([premise], (condition,), 20, 500, llm,
                         Path(f"/tmp/e2/{premise.story_id}-{condition.replace(':', '_')}.json"),
                         log=lambda _m: None)
        print(f"[bench] e2 {premise.story_id} {condition} done, {llm.calls} calls, "
              f"{llm.hits} cached", flush=True)

    with ThreadPoolExecutor(6) as pool:
        for f in [pool.submit(one, (p, c)) for p in premises for c in conditions]:
            f.result()


def _save(src: Path, name: str) -> None:
    """A consistent copy of a live cache, onto the volume."""
    out = Path("/results/bench-cache") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    a, b = sqlite3.connect(src), sqlite3.connect("/tmp/snapshot.sqlite")
    with b:
        a.backup(b)
    a.close()
    b.close()
    out.write_bytes(Path("/tmp/snapshot.sqlite").read_bytes())


def merge(src: Path, dst: Path) -> int:
    """Add a cache's rows to another, keeping what is already there."""
    from dsg.llm.base import GenerationCache

    GenerationCache(dst)
    db = sqlite3.connect(dst)
    try:
        before = db.execute("SELECT COUNT(*) FROM gen").fetchone()[0]
        db.execute("ATTACH DATABASE ? AS new", (str(src),))
        db.execute("INSERT OR IGNORE INTO gen SELECT * FROM new.gen")
        db.commit()
        return db.execute("SELECT COUNT(*) FROM gen").fetchone()[0] - before
    finally:
        db.close()


def _work(server: str, model: str, steps: list[str], limit: int | None, workers: int) -> dict:
    t0 = time.time()
    os.chdir(REPO)
    server_log = Path("/tmp/server.log").open("w")  # noqa: SIM115 - the server owns it
    cache_name = {"e2": "ollama.sqlite"}.get(steps[0], f"bench-{model.replace(':', '_')}.sqlite")
    cache = Path("/tmp") / cache_name
    saved = Path("/results/bench-cache") / cache_name
    if saved.exists():
        cache.write_bytes(saved.read_bytes())
    if server == "ollama":
        host = "http://127.0.0.1:11434"
        proc = subprocess.Popen(["ollama", "serve"], env={
            **os.environ, "OLLAMA_MODELS": "/weights/ollama", "OLLAMA_KEEP_ALIVE": "-1",
            "OLLAMA_NUM_PARALLEL": str(workers), "OLLAMA_FLASH_ATTENTION": "1"},
            stdout=subprocess.DEVNULL, stderr=server_log)
        _wait(host, proc)
        subprocess.run(["ollama", "pull", model], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    else:
        host = "http://127.0.0.1:8000"
        hf_id, extra = MODELS[model]
        if "tokenizer-compat" in extra:  # a folder of the snapshot, in the standard format
            from huggingface_hub import snapshot_download

            folder = f"{snapshot_download(hf_id, local_files_only=True)}/tokenizer-compat"
            extra = [folder if a == "tokenizer-compat" else a for a in extra]
        proc = subprocess.Popen(["vllm", "serve", hf_id, "--served-model-name", model,
                                 "--port", "8000", "--gpu-memory-utilization", "0.93",
                                 "--max-logprobs", "20", "--disable-uvicorn-access-log", *extra],
                                stdout=server_log, stderr=subprocess.STDOUT)
        try:
            _wait(f"{host}/health", proc)
        except RuntimeError:
            print(Path("/tmp/server.log").read_text()[-5000:], flush=True)
            raise
    weights.commit()
    print(f"[bench] {model} ready after {time.time() - t0:.0f}s", flush=True)

    stop = threading.Event()

    def saver() -> None:
        while not stop.wait(60):
            if cache.exists():
                _save(cache, cache_name)
                results.commit()

    threading.Thread(target=saver, daemon=True).start()
    done, stats = [], {}
    try:
        if steps[0] == "e2":
            _e2(host, cache)
            done = ["e2"]
        else:
            from dsg.bench.llm import BenchLLM

            def one_step(step: str) -> None:
                name, _, effort = step.partition(":")
                llm = BenchLLM(f"{model}:{effort}" if effort else model, cache=cache,
                               host=host, retry_waits=(2.0, 10.0))
                if server == "vllm":
                    llm._post = lambda body: vllm_post(host, model, effort, body)
                t = time.time()
                try:
                    _step(name, llm, pool, limit)
                    done.append(step)
                except Exception as err:
                    print(f"[bench] STEP FAILED {step}: {err}", flush=True)
                stats[step] = {"seconds": round(time.time() - t), "calls": llm.calls,
                               "cached": llm.hits, "prompt_tokens": llm.prompt_tokens,
                               "output_tokens": llm.output_tokens}
                print(f"[bench] {step}: {stats[step]}", flush=True)

            # A few steps overlap, so one slow story never leaves the GPU to itself.
            with ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(
                    4 if server == "vllm" else 1) as lanes:
                for f in [lanes.submit(one_step, s) for s in steps]:
                    f.result()
    finally:
        stop.set()
        if cache.exists():
            _save(cache, cache_name)
        results.commit()
        proc.terminate()
    return {"cache": cache_name, "done": done, "stats": stats, "seconds": round(time.time() - t0)}


_COMMON = {"volumes": VOLUMES, "retries": 0, "max_containers": 1, "scaledown_window": 2,
           "startup_timeout": 1800}


@app.function(image=ollama_image, gpu="A10", timeout=4 * 3600, **_COMMON)
def on_ollama(model: str, steps: list[str], limit: int | None, workers: int) -> dict:
    return _work("ollama", model, steps, limit, workers)


@app.function(image=vllm_image, gpu="H100", cpu=8, timeout=3 * 3600, memory=32768, **_COMMON)
def on_vllm(model: str, steps: list[str], limit: int | None, workers: int) -> dict:
    return _work("vllm", model, steps, limit, workers)


@app.function(image=vllm_image, gpu="H200", cpu=8, timeout=3 * 3600, memory=32768, **_COMMON)
def on_vllm_large(model: str, steps: list[str], limit: int | None, workers: int) -> dict:
    """More memory for a model whose weights leave an H100 little room for parallel calls."""
    return _work("vllm", model, steps, limit, workers)


@app.function(image=vllm_image, volumes=VOLUMES, timeout=3600, cpu=4, retries=0)
def download(model: str) -> str:
    """Fetch weights on a CPU container, so no GPU waits for a download."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODELS[model][0], ignore_patterns=["original/*", "metal/*", "*.bin"])
    weights.commit()
    return path


@app.local_entrypoint()
def main(model: str, steps: str = "", limit: int = 0, workers: int = 0, minutes: int = 60,
         expect_workspace: str = "") -> None:
    if expect_workspace:
        info = subprocess.run(["modal", "token", "info"], capture_output=True, text=True).stdout
        if f"Workspace: {expect_workspace} " not in info:
            sys.exit(f"wrong Modal workspace, expected {expect_workspace}:\n{info}")
    if not steps:
        print(download.remote(model))
        return
    vllm = model in MODELS
    runner = (on_vllm_large if model in LARGE else on_vllm) if vllm else on_ollama
    fn = runner.with_options(timeout=minutes * 60)
    out = fn.remote(model, steps.split(","), limit or None, workers or (64 if vllm else 6))
    print(json.dumps(out, indent=1))
    target = Path("artifacts/modal") / out["cache"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fh:
        for chunk in results.read_file(f"bench-cache/{out['cache']}"):
            fh.write(chunk)
    local = Path("artifacts/cache") / ("ollama.sqlite" if steps == "e2" else "bench.sqlite")
    print(f"{merge(target, local)} new calls merged into {local}")
