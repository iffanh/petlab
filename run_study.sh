#!/bin/bash
# Run the open-loop vs closed-loop study matrix.
#
# Order is deliberate: each truth is completed before the next one starts, so
# stopping early leaves whole truths finished rather than every truth
# half-done. Within a truth the cheap perfect-information run goes first.
#
# Every run is skipped if its clrm_result.json already exists, and a failed
# run is retried -- a retry resumes from checkpoint.json rather than starting
# over, so an interruption costs one stage, not one study.
#
# Detach it:  nohup setsid ./run_study.sh > study_driver.log 2>&1 &
# Stop it:    touch STOP_STUDY   (finishes the run in flight, then exits)

set -u
cd "$(dirname "${BASH_SOURCE[0]}")"

CONFIGS=data/SPE10_CLRM/studies/configs
LOGS=data/SPE10_CLRM/studies/logs
MIN_FREE_GB=40
CASES="${CASES:-perfect openloop closed}"
TRUTHS="${TRUTHS:-1 2 3 4}"
mkdir -p "$LOGS"

run_one() {
    local name=$1
    local cfg="$CONFIGS/${name}.json"
    local out
    out=$(.venv/bin/python -c "import json;print(json.load(open('$cfg'))['output_dir'])")

    if [ -f "$out/clrm_result.json" ]; then
        echo "[study] $(date '+%F %T') $name already complete -- skipping"
        return 0
    fi

    local free_gb
    free_gb=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
    if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
        echo "[study] $(date '+%F %T') only ${free_gb}G free (< ${MIN_FREE_GB}G) -- stopping"
        exit 1
    fi

    for attempt in 1 2 3; do
        [ -f STOP_STUDY ] && return 0
        echo "[study] $(date '+%F %T') $name attempt $attempt"
        .venv/bin/petlab clrm /usr/bin/flow "$cfg" >> "$LOGS/${name}.log" 2>&1
        if [ -f "$out/clrm_result.json" ]; then
            echo "[study] $(date '+%F %T') $name COMPLETE"
            return 0
        fi
        echo "[study] $(date '+%F %T') $name did not finish; will resume from checkpoint"
    done
    echo "[study] $(date '+%F %T') $name FAILED after 3 attempts -- moving on"
}

for truth in ${TRUTHS}; do
    [ -f STOP_STUDY ] && { echo "[study] STOP_STUDY present -- exiting"; exit 0; }
    echo "[study] ================= truth $truth ================="
    # openloop first: the perfect-information bound warm starts from its
    # solution, so its config has to be regenerated once openloop exists.
    run_one "openloop_t${truth}"
    .venv/bin/python examples/optimization/spe10/make_study_configs.py >/dev/null 2>&1
    run_one "perfect_t${truth}"
    # noassim is generated but not run by default -- add it to CASES to
    # separate the receding-horizon structure from the assimilation itself.
    case " ${CASES} " in *" noassim "*) run_one "noassim_t${truth}" ;; esac
    for seed in 1 2 3; do
        run_one "closed_t${truth}_s${seed}"
    done
done

echo "[study] $(date '+%F %T') all runs done"
