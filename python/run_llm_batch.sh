#!/bin/sh
# The LLM policy searches after the first one, run one after another, unattended:
#   nohup sh run_llm_batch.sh > runs/llm/batch.log 2>&1 &
# Each search has its own $3 cap. A finished search is skipped if the batch is started again.
cd "$(dirname "$0")" || exit 1
run() {
    out="runs/llm/$1"
    shift
    if [ -f "$out/final.json" ]; then
        echo "=== $out already finished, skipping"
        return
    fi
    echo "=== $out  ($(date '+%H:%M'))"
    sh run_llm_search.sh "$out" --rounds 8 --budget-usd 3 "$@" > "$out.log" 2>&1
    tail -2 "$out.log"
}
run grid_cm05_return_rep2   --grid --env c_mig=0.5
run grid_cm05_return_rep3   --grid --env c_mig=0.5
run grid_cm05_myopic        --grid --env c_mig=0.5 --objective myopic
run corridor_cm05_return    --env c_mig=0.5
run corridor_cm05_myopic    --env c_mig=0.5 --objective myopic
echo "=== batch done ($(date '+%H:%M'))"
