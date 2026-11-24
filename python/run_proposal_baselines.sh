#!/bin/bash
# Rule and oracle baselines for every setting of run_proposal_experiments.py (migration cost 0.5 unless swept).
cd "$(dirname "$0")"
P="uniform:edge proportional:edge proportional:late triage:late triage:edge oracle: oracle:late"
O=results/proposal
.venv/bin/python eval_baselines.py --policies $P --env c_mig=0.5 --out $O/baselines_main.json
.venv/bin/python eval_baselines.py --policies $P --sweep c_mig 0.2 1.0 --out $O/baselines_cmig.json
.venv/bin/python eval_baselines.py --policies $P --env c_mig=0.5 --sweep arrival_rate 3.5 6.5 --out $O/baselines_arrival.json
.venv/bin/python eval_baselines.py --policies $P --env c_mig=0.5 --sweep backhaul 0.05 0.2 --out $O/baselines_backhaul.json
