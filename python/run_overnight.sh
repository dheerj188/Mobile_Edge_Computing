#!/bin/sh
# 2026-11-26 overnight batch: residual control on the corridor (70 runs), then the grid LLM-RL study for seeds 3-9.
cd "$(dirname "$0")" || exit 1
caffeinate -is .venv/bin/python run_proposal_experiments.py > runs/proposal/runner_residual.log 2>&1
SEEDS="3 4 5 6 7 8 9" sh run_llm_rl_pipeline.sh > runs/llm_rl/pipeline_seeds3to9.log 2>&1
echo done > runs/overnight.done
