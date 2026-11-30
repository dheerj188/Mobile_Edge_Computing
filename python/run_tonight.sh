#!/bin/sh
# 2026-11-29: train RL migration with the oracle split (main, arrival 6.5), then the 100-episode headline table.
cd "$(dirname "$0")" || exit 1
while pgrep -f "rl_plus_oracle.py --settings" > /dev/null; do sleep 30; done
.venv/bin/python run_proposal_experiments.py > runs/proposal/runner_oraclesplit.log 2>&1
.venv/bin/python eval_100.py > runs/proposal/eval_100.log 2>&1
echo done > runs/tonight.done
