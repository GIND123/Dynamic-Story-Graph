#!/usr/bin/env bash
# The data dsg.bench reads, into data/bench/ (git-ignored), each source in its
# own folder and pinned to the revision the reported numbers were run on.
# Needs git and huggingface_hub (pip install huggingface_hub). Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"
mkdir -p data/bench

clone () {  # clone <url> <folder> <commit>
  local url="$1" dir="data/bench/$2" commit="$3"
  [ -d "$dir/.git" ] || git clone --quiet "$url" "$dir"
  git -C "$dir" checkout --quiet "$commit"
  echo "$2 @ ${commit:0:7}"
}

clone https://github.com/Priya22/project-dialogism-novel-corpus.git project-dialogism-novel-corpus \
      e507a27b89a85c1e9710a897ad0b3f5a9ad73dc4
clone https://github.com/deezer/llms_quotation_attribution.git llms_quotation_attribution \
      503dc34d813355a2ddea97914535cb80e9e19504
clone https://github.com/kabirahuja2431/FlawedFictions.git FlawedFictions \
      8b18c7995f14c028412bf55e77cf7ae1f1c05265
clone https://github.com/Bernard-Yang/EvolvTrip.git EvolvTrip \
      bee5b7bd92ad3a2646bf44270b914c4543e190eb
clone https://github.com/HUST-AI-HYZ/MemoryAgentBench.git mab_code \
      477003a471ba343a0ca54058c5dff2545656aae0

# Hugging Face datasets. Run from the repository root, so nothing inside the
# downloaded folders is ever on Python's import path.
"$PY" - <<'EOF'
from huggingface_hub import snapshot_download

for repo, folder, patterns in [
    ("ai-hyz/MemoryAgentBench", "memoryagentbench", ["data/Conflict_Resolution-*.parquet"]),
    ("kahuja/flawed-fictions", "flawedfictions_hf", ["data/*.parquet", "README.md"]),
    ("yangbh217/EvolvTrip", "evolvtrip_hf", ["*.json", "README.md"]),
]:
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=f"data/bench/{folder}",
                      allow_patterns=patterns)
    print(f"{folder} <- {repo}")
EOF

# FlawedFictions' metric splits sentences with NLTK's punkt tables.
"$PY" -c "import nltk; nltk.download('punkt_tab', quiet=True)"
