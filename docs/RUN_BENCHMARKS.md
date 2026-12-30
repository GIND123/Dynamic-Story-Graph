# Running the benchmarks on a GPU

Every command below runs from the repository root and writes its result to
`audit/bench/`. Every model call is cached in `artifacts/cache/bench.sqlite`,
so a run that stops can be restarted with the same command; it resumes from
the cache.

## Setup

```bash
git pull
pip install -e ".[bench,dev]" huggingface_hub
bash scripts/fetch_bench_data.sh          # data into data/bench/, pinned revisions
ollama pull qwen3.5:4b                    # the model all reported numbers use
ollama pull qwen2.5:3b-instruct           # the E2 story generator
python scripts/restore_checkpoint.py      # resume from the laptop's model calls
python -m pytest -q tests/dsg -k bench    # quick check, no GPU needed
```

`restore_checkpoint.py` merges `handoff/*.sqlite.gz` (the laptop's caches as
of 31 December 2026) into `artifacts/cache/`, keeping anything already there.
With it, the commands below replay what the laptop finished and only run the
rest:

- FactConsolidation: `sh_6k`, `mh_6k`, `sh_32k`, `mh_32k` and `sh_64k` replay
  (scored 99, 92, 98, 79, see `audit/bench/factconsolidation.md`); `mh_64k`,
  `sh_262k` and `mh_262k` are new.
- E2: chapters 1 to 13 of all 80 runs replay; chapters 14 to 20 are new.

Keep one Ollama server (`ollama serve`). Leave `--num-ctx` at its default
(8192) for every run of the same model, or Ollama reloads the model between
requests.

## Runs, in this order

1. **FactConsolidation, all eight splits** (the longest: the 262K splits).
   ```bash
   python -m dsg.bench.factconsolidation --model qwen3.5:4b \
     --splits sh_6k,mh_6k,sh_32k,mh_32k,sh_64k,mh_64k,sh_262k,mh_262k \
     --out audit/bench/factconsolidation.json
   python -m dsg.bench.factconsolidation --model qwen3.5:4b --no-kind-check \
     --splits sh_6k,mh_6k,sh_32k,mh_32k,sh_64k,mh_64k,sh_262k,mh_262k \
     --out audit/bench/factconsolidation_no_kind_check.json
   ```
2. **PDNC, graph proposes and model decides.** Dev novels first, then the 22
   published novels, then scoring (CPU).
   ```bash
   python -m dsg.bench.pdnc_ask ask --split dev
   python -m dsg.bench.pdnc_ask ask --split test
   python -m dsg.bench.pdnc_ask score --votes e1-qwen7b-v3-raw.json
   ```
   The E1 votes download from the project's Hugging Face repository
   (`audit/e1/hub_manifest.json`); log in with `hf auth login` if it asks.
3. **EvolvTrip with its controls** (is the answer guessable without the story?).
   ```bash
   python -m dsg.bench.evolvtrip --model qwen3.5:4b \
     --conditions released,direct,no-story,options-only
   ```
4. **FlawedFictions**, the authors' prompt and the DSG pipeline (414 stories;
   add `--limit 40` for a quick pilot first).
   ```bash
   python -m dsg.bench.flawedfictions --system official --out audit/bench/flawedfictions_official.json
   python -m dsg.bench.flawedfictions --system dsg --out audit/bench/flawedfictions_dsg.json
   ```

5. **E2, story generation at 20 chapters** (16 stories x 5 conditions), then
   its analysis (CPU). Keep the command exactly as written: the cache only
   replays a call with the same model, prompt and `--num-ctx` (12288 here).
   ```bash
   python -m dsg.generate.local \
     --conditions base:last-chapter,base:full-context,base:rolling-summary,base:canon-state,base:canon-hybrid \
     --stories 16 --chapters 20 --out artifacts/generation/local-e2.json
   python -m dsg.eval.pilot --plan e2-laptop
   ```
   The first line should report chapters 1 to 13 as cached in seconds. If it
   starts generating chapter 1 again, the restore step was skipped or a
   setting differs: stop and check. The analysis writes
   `audit/generation/local_e2.json`.

## Optional, with a larger GPU

Repeat runs 1, 2 and 4 with a larger model (for example `--model qwen3.5:9b`)
and a different `--out` (for `pdnc_ask`, a different `--answers`), to show how
the DSG gain changes with model size. Report the 4B numbers first; they are
the ones comparable with the rest of the repository.

## When done

Commit `audit/bench/` (the `.json` files and the `.md` summaries) and
`audit/generation/local_e2.json`, and push to `main`. The cache, the data and
`artifacts/` stay local; they are git-ignored.
