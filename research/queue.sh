#!/bin/bash
# Sequential embedding queue (word2vec is the bottleneck: ~45 min per run on this laptop).
cd "$(dirname "$0")/.."
while pgrep -f "research.embed bgs rdf2vec_tl " >/dev/null; do sleep 30; done
for job in "bgs rdf2vec_tl_text" "bgs geo_best_text" "dmg777k rdf2vec_tl_text" "dmg777k geo_best_text"; do
  uv run python -m research.embed $job --seeds 0 2>&1 | grep -vE "PROGRESS|Warn" >> research/logs/queue.log
done
