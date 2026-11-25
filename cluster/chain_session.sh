#!/bin/bash
# Run on a login node with nohup: run a resumable session script in a chain of short GPU hold jobs
# (short jobs backfill sooner). Waits for hold job J; when it starts, runs SCRIPT in it (srun --overlap)
# and cancels the job when the session ends; then, until DONE_FILE exists, submits another hold job
# (submit_hold.sh GPU_SPEC LIMIT) and repeats, at most 6 jobs. Mails TO when the chain ends.
# Usage: nohup setsid bash chain_session.sh JOBID SCRIPT LOG DONE_FILE GPU_SPEC LIMIT TO < /dev/null > chain.log 2>&1 &
J=$1; SCRIPT=$2; LOG=$3; DONE_FILE=$4; GPUS=$5; LIMIT=$6; TO=$7
HERE=$(cd "$(dirname "$0")" && pwd)
chunk=1
while true; do
    echo "$(date '+%F %T') waiting for job $J (chunk $chunk)"
    while st=$(squeue -h -j "$J" -o %T 2>/dev/null); [ -n "$st" ]; do
        if [ "$st" = RUNNING ]; then
            echo "$(date '+%F %T') job $J running, launching $SCRIPT"
            srun --jobid="$J" --overlap bash "$SCRIPT" >> "$LOG" 2>&1
            echo "$(date '+%F %T') session ended (exit $?)"
            scancel "$J"
        fi
        sleep 60
    done
    [ -e "$DONE_FILE" ] && break
    [ "$chunk" -ge 6 ] && { echo "$(date '+%F %T') giving up after $chunk jobs"; break; }
    chunk=$((chunk + 1))
    J=$(bash "$HERE/submit_hold.sh" "$GPUS" "$LIMIT") || { echo "submit failed"; break; }
    echo "$(date '+%F %T') submitted chunk $chunk as job $J"
done
status=$([ -e "$DONE_FILE" ] && echo finished || echo "NOT finished")
{ echo "$SCRIPT: $status after $chunk job(s)"; grep -E "^=====|branches already done|FAILED|Traceback" "$LOG" | tail -20; } \
    | mail -s "[credit] $(basename "$SCRIPT") $status" "$TO"
echo "$(date '+%F %T') mail sent: $status"
