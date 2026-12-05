#!/bin/bash
# Sequential embedding queue (word2vec is the bottleneck: ~45 min per run on this laptop).
cd "$(dirname "$0")/.."
while pgrep -f "research.embed bgs geo_best_text" >/dev/null; do sleep 30; done
for job in "bgs rdf2vec_tl_text_near" "dmg777k rdf2vec_tl_text" "dmg777k geo_best_text"; do
  uv run python -m research.embed $job --seeds 0 2>&1 | grep --line-buffered -vE "PROGRESS|Warn" >> research/logs/queue.log
done
