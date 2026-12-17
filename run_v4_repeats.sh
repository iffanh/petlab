#!/bin/bash
# Repeat the V4 SPE10 CLRM study back-to-back, indefinitely.
#
# The configs are identical apart from output_dir, so the spread across runs
# measures the one genuine source of run-to-run variation left in the
# pipeline: the unseeded observation perturbation inside ESMDA.update. The
# prior is deterministically seeded now, so it is the same for every run.
#
# Each run is retried up to 3 times. A retry is not a fresh start -- clrm
# resumes from checkpoint.json -- so an interrupted run continues from the
# stage after the last one that completed.
#
# Detach it:  nohup setsid ./run_v4_repeats.sh > repeats_driver.log 2>&1 &
# Stop it:    touch STOP_REPEATS   (finishes the run in flight, then exits)

set -u
cd "$(dirname "${BASH_SOURCE[0]}")"

BASE=data/SPE10_CLRM/SPE10_CLRM_v4.json
MIN_FREE_GB=30

echo "[driver] $(date '+%F %T') waiting for the in-flight study to finish"
while pgrep -f "bin/petlab clrm" >/dev/null; do sleep 60; done
echo "[driver] $(date '+%F %T') first study done; starting repeats"

i=2
while true; do
    [ -f STOP_REPEATS ] && { echo "[driver] STOP_REPEATS present -- exiting"; exit 0; }

    free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
    if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
        echo "[driver] $(date '+%F %T') only ${free_gb}G free (< ${MIN_FREE_GB}G) -- stopping rather than filling the disk"
        exit 1
    fi

    cfg="data/SPE10_CLRM/SPE10_CLRM_v4_run${i}.json"
    out="simulations/clrm/spe10_demo_v4_run${i}"
    .venv/bin/python - "$cfg" "$out" <<'PY'
import json, sys
cfg, out = sys.argv[1], sys.argv[2]
d = json.load(open('data/SPE10_CLRM/SPE10_CLRM_v4.json'))
d['output_dir'] = out          # only difference from the base study
json.dump(d, open(cfg, 'w'), indent=4)
PY

    echo "[driver] $(date '+%F %T') === study $i -> $out ==="
    for attempt in 1 2 3; do
        [ -f STOP_REPEATS ] && break
        echo "[driver] $(date '+%F %T') study $i attempt $attempt"
        .venv/bin/petlab clrm /usr/bin/flow "$cfg" >> "v4_run${i}.log" 2>&1
        if [ -f "$out/clrm_result.json" ]; then
            echo "[driver] $(date '+%F %T') study $i COMPLETE"
            break
        fi
        echo "[driver] $(date '+%F %T') study $i attempt $attempt did not finish; will resume from checkpoint"
    done

    [ -f "$out/clrm_result.json" ] || echo "[driver] $(date '+%F %T') study $i FAILED after 3 attempts -- moving on"
    i=$((i + 1))
done
