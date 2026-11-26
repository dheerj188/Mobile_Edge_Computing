#!/bin/sh
# LLM-guided RL on the grid (c_mig 0.5, threshold hybrid with per-group observations), unattended:
#   nohup sh run_llm_rl_pipeline.sh > runs/llm_rl/pipeline.log 2>&1 &
# 1. Evolve a shaping potential with the LLM (llm_reward_search.py; validation episodes only).
# 2. Train TD3 for 1,500 episodes on clean seeds 0-2 in five variants: plain; anchored to the rule (control);
#    anchored to the LLM-written policy; shaped with the evolved potential; anchored to the LLM policy and shaped.
# The anchor policies are written to runs/llm_rl/ beforehand (anchor_rule.py, anchor_llm.py). Finished runs are
# skipped if the pipeline is started again.
cd "$(dirname "$0")" || exit 1
R=runs/llm_rl
ENV="c_mig=0.5 group_obs=1"
SEEDS=${SEEDS:-"0 1 2"}  # e.g. SEEDS="3 4 5 6 7 8 9" sh run_llm_rl_pipeline.sh
if [ ! -f $R/reward_search/best_potential.py ]; then  # the search calls the API: run it only once
    echo "=== reward search ($(date '+%H:%M'))"
    caffeinate -is .venv/bin/python llm_reward_search.py --grid --env $ENV --resume --out $R/reward_search > $R/reward_search.log 2>&1
    tail -2 $R/reward_search.log
fi

echo "=== TD3 runs ($(date '+%H:%M'))"
{
    for s in $SEEDS; do
        echo "plain $s"
        echo "anchor_rule $s --anchor $R/anchor_rule.py"
        echo "anchor_llm $s --anchor $R/anchor_llm.py"
        if [ -f $R/reward_search/best_potential.py ]; then
            echo "shaped $s --shaping $R/reward_search/best_potential.py"
            echo "anchor_llm_shaped $s --anchor $R/anchor_llm.py --shaping $R/reward_search/best_potential.py"
        fi
    done
} | xargs -P 5 -L 1 sh -c '
    out="'$R'/$0_s$1"; shift 1
    [ -f "$out/history.json" ] && exit 0
    caffeinate -is .venv/bin/python train_td3.py --grid --hybrid threshold --gamma 0.98 --seed "$(basename "$out" | sed "s/.*_s//")" \
        --episodes 1500 --eval-every 100 --env '"$ENV"' --out "$out" "$@" > "$out.log" 2>&1
'
echo "=== done ($(date '+%H:%M'))"
