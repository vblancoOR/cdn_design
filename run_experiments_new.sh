#!/bin/bash
# Experiments of the resubmission. From the folder of the project:
#     ./run_experiments_new.sh                  all the stages (at most 3 weeks, if all the runs reached the time limit)
#     ./run_experiments_new.sh single compare   only these stages
#     WORKERS=6 ./run_experiments_new.sh        number of simultaneous runs (default: cores - 2)
# It can be stopped (Ctrl+C) and started again: the finished runs are not repeated.
set -eo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if ! "$PY" -c "import numpy, pandas, mosek.fusion" 2>/dev/null; then   # packages not installed
    ENV="$HOME/.venv_cdn"                       # virtual environment, outside OneDrive
    [ -d "$ENV" ] || "$PY" -m venv "$ENV"
    "$ENV/bin/pip" install -r requirements.txt
    PY="$ENV/bin/python"
fi
if [ ! -f "$HOME/mosek/mosek.lic" ] && [ -z "$MOSEKLM_LICENSE_FILE" ]; then
    echo "MOSEK license not found: copy mosek.lic to $HOME/mosek/"; exit 1
fi
WORKERS=${WORKERS:-$(( $(sysctl -n hw.ncpu) - 2 ))}
mkdir -p results/new
echo "== 1. Installation"; "$PY" experiments/cdn_experiments_new.py --check
echo "== 2. Validation against enumeration (2 minutes)"; "$PY" tests/validate_new.py 6
echo "== 3. Short test"; "$PY" experiments/cdn_experiments_new.py --workers "$WORKERS" test
echo "== 4. Experiments, $WORKERS at the same time (log in results/new/run.log)"
caffeinate -i "$PY" -u experiments/cdn_experiments_new.py --workers "$WORKERS" ${@:-all} 2>&1 | tee -a results/new/run.log
echo "== 5. Tables (results/new/tables)"; "$PY" analysis/cdn_tables_new.py | tee results/new/tables.log
