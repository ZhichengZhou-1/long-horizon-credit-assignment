#!/bin/bash
# Mirror the newest checkpoint (and the log) of a training run on the lab VM gin-worker to Zaratan.
# Runs on the Mac: the VM has no key for Zaratan, so data streams VM -> Mac -> Zaratan and needs the
# Mac awake plus the user's Zaratan ControlMaster (ssh -fN zaratan). Zaratan's copy has the same layout
# as OUT/ckpt (global_step_N + latest_checkpointed_iteration.txt), so train_session.sh can resume from it.
# Usage: nohup caffeinate -is bash cluster/sync_ckpt_gin.sh replay3f_s0 >> <log> 2>&1 &
set -o pipefail
RUN=${1:?run name under ~/lhca/runs on the VM}
VM=zhicheng@40.121.8.47
SRC=lhca/runs/$RUN                     # relative to the VM home; the log is $SRC.log
DST=/scratch/zt1/project/cmsc848n/user/zzhou121/credit/lhca-runs/train/gin_$RUN
INT=${INT:-300}
ZA=(ssh -o BatchMode=yes -o ConnectTimeout=30 zaratan)
VMS=(ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30 $VM)
fails=0
note() { echo "$(date '+%F %T') $*"; }
alert() { note "$*"; osascript -e "display notification \"$*\" with title \"ckpt sync $RUN\"" 2>/dev/null; }

"${ZA[@]}" "mkdir -p $DST/ckpt" || alert "cannot reach Zaratan (ControlMaster down?)"
note "start: $VM:$SRC -> zaratan:$DST every ${INT}s"
while true; do
    it=$("${VMS[@]}" "cat $SRC/ckpt/latest_checkpointed_iteration.txt 2>/dev/null")
    have=$("${ZA[@]}" "cat $DST/ckpt/latest_checkpointed_iteration.txt 2>/dev/null")
    if [ -n "$it" ] && [ "$it" != "$have" ]; then
        note "syncing global_step_$it (Zaratan has ${have:-none})"
        s=$(date +%s)
        G=global_step_$it
        # copy into .part, check file sizes match the VM, then swap in and drop older steps
        if "${VMS[@]}" "cd $SRC/ckpt && tar cf - $G | zstd -T8 -1" \
             | "${ZA[@]}" "cd $DST/ckpt && rm -rf .part && mkdir .part && zstd -d -c | tar -C .part -xf -" \
           && [ "$("${VMS[@]}" "cd $SRC/ckpt && find $G -type f -printf '%s %p\n' | sort")" = \
                "$("${ZA[@]}" "cd $DST/ckpt/.part && find $G -type f -printf '%s %p\n' | sort")" ] \
           && "${ZA[@]}" "cd $DST/ckpt && rm -rf $G && mv .part/$G . && rmdir .part && echo $it > latest_checkpointed_iteration.txt \
                && for d in global_step_*; do [ \$d = $G ] || rm -rf \$d; done"; then
            note "global_step_$it synced in $(( $(date +%s) - s )) s"; fails=0
        else
            fails=$((fails + 1)); note "global_step_$it sync failed ($fails in a row), retrying next round"
            [ $fails -ge 3 ] && alert "checkpoint sync failed $fails times in a row"
        fi
    fi
    # only push the log when the VM answered (an unreachable VM must not blank Zaratan's copy)
    T=$(mktemp) && "${VMS[@]}" "cat $SRC.log" > $T && [ -s $T ] && \
        "${ZA[@]}" "cat > $DST/train.log.tmp && mv $DST/train.log.tmp $DST/train.log" < $T
    rm -f $T
    if "${VMS[@]}" "grep -q '===== .* done (exit' $SRC.log" 2>/dev/null; then
        it=$("${VMS[@]}" "cat $SRC/ckpt/latest_checkpointed_iteration.txt 2>/dev/null")
        have=$("${ZA[@]}" "cat $DST/ckpt/latest_checkpointed_iteration.txt 2>/dev/null")
        if [ "$it" = "$have" ]; then alert "training finished, final step $it on Zaratan"; exit 0; fi
    fi
    sleep $INT
done
