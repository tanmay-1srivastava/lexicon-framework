#!/bin/bash
# check_timeouts.sh - show every run (job name), its latest job's state,
# how far it got, and what to do next.
#
# Usage (on the NVwulf login node, inside lexicon-framework/):
#   bash check_timeouts.sh               # jobs since 2026-11-25
#   bash check_timeouts.sh 2026-11-20    # jobs since another date
#
# STATUS column:
#   DONE         all conversations finished
#   CONTINUING   a job with this name is queued or running now
#   NEEDS RESUB  stopped (time limit / cancelled) with conversations left
#   FAILED       last job failed - look at its .err log
#
# Does not use "sacct -s TIMEOUT" (that filter returns nothing on some setups);
# it reads every job's real final state instead.

SINCE=${1:-2026-11-25}
LOGS=/lustre/nvwulf/scratch/$USER/logs

printf "%-28s %-10s %-11s %-9s %-12s %s\n" "JOB NAME" "LAST JOB" "LAST STATE" "PROGRESS" "STATUS" "ACTION"
printf -- "-%.0s" {1..120}; echo

# All jobs since SINCE -> newest job per name (sorted by job ID, later wins)
sacct -u "$USER" -S "$SINCE" -X -n -P --format=JobID,JobName,State \
  | grep -E '\|qwen' \
  | sort -t'|' -k1,1n \
  | awk -F'|' '{split($3, s, " "); last[$2] = $1 "|" s[1]} END {for (n in last) print last[n] "|" n}' \
  | sort -t'|' -k3 \
  | while IFS='|' read -r jobid state name; do

    # --- Is a job with this name queued or running right now? ---
    active=$(squeue -u "$USER" -h -n "$name" -o "%i:%T" | tr '\n' ' ')

    # --- Progress from the newest log of this run ---
    log=$(ls -t "$LOGS/${name}"_*.out 2>/dev/null | head -1)
    total=""; outdir=""; finished=""
    if [ -n "$log" ]; then
        total=$(grep -m1 -oE '^[0-9]+ files total' "$log" | grep -oE '^[0-9]+')
        outdir=$(grep -m1 '^Output folder: ' "$log" | sed 's/^Output folder: //')
    fi
    if [ -n "$outdir" ] && [ -d "$outdir" ]; then
        finished=$(find "$outdir" -name '*_predictions.json' -type f | wc -l)
    fi
    progress="${finished:-?}/${total:-?}"

    # --- Which SLURM script + THINK value this job name belongs to ---
    size=${name#qwen}; size=${size%%-*}             # 06b / 4b / 8b / 27b
    [ "$size" = "06b" ] && size="0_6b"
    case "$name" in *locres*) task=local_resolution ;; *) task=info_gap_detection ;; esac
    case "$name" in *-fs-*|*-fs) fs=_fewshot ;; *) fs="" ;; esac
    case "$name" in *think*) think=1 ;; *) think=0 ;; esac
    script="run_qwen${size}_${task}${fs}.slurm"
    if [ -f "$script" ]; then
        resub="sbatch --job-name=$name --export=ALL,THINK=$think $script"
    else
        resub="(script $script not found here - resubmit with its original command)"
    fi

    # --- Decide ---
    if [ -n "$active" ]; then
        status="CONTINUING"; action="queued/running: $active"
    elif [ -n "$finished" ] && [ -n "$total" ] && [ "$finished" -ge "$total" ]; then
        status="DONE"; action="all conversations finished"
    elif [ "$state" = "FAILED" ] || [ "$state" = "OUT_OF_MEMORY" ] || [ "$state" = "NODE_FAIL" ]; then
        status="FAILED"; action="check: tail -n 30 $LOGS/${name}_${jobid}.err"
    elif [ "$state" = "COMPLETED" ]; then
        status="DONE?"; action="completed, progress unknown - check: tail -n 5 $LOGS/${name}_${jobid}.out"
    else
        status="NEEDS RESUB"; action="$resub"
    fi

    printf "%-28s %-10s %-11s %-9s %-12s %s\n" "$name" "$jobid" "$state" "$progress" "$status" "$action"
done