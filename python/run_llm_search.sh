#!/bin/sh
# Run one LLM policy search unattended.
#
#   nohup sh run_llm_search.sh runs/llm/grid_cm05_return --grid --env c_mig=0.5 --budget-usd 5 > runs/llm/grid.log 2>&1 &
#
# - caffeinate keeps the Mac awake while the search runs (on AC power; closing the lid still sleeps
#   unless `sudo pmset -a disablesleep 1` is set).
# - If the search stops early (no network for more than ~30 minutes, a crash), it is restarted with
#   --resume, up to 5 times. Finished rounds and the spend so far are kept, so nothing is paid twice.
cd "$(dirname "$0")" || exit 1
out="$1"
shift
mkdir -p "$out"
for attempt in 1 2 3 4 5; do
    if caffeinate -is .venv/bin/python llm_search.py --out "$out" --resume "$@"; then
        exit 0
    fi
    if [ -f "$out/STOPPED" ]; then
        echo "not restarting: $(cat "$out/STOPPED")"
        exit 1
    fi
    echo "search stopped (attempt $attempt of 5); resuming in 60 s"
    sleep 60
done
echo "giving up after 5 attempts"
exit 1
