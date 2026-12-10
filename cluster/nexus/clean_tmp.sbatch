#!/bin/bash
# Remove this user's alfworld job stages (/tmp, /dev/shm) left on a node by jobs that are no longer running
# (jobs cancelled or preempted before alfworld_weak.sbatch trapped TERM). Submit pinned to a node: -w NODE.
#SBATCH -J alf-clean
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH -t 00:10:00
for d in /tmp/alfworld-$USER-* /dev/shm/alfworld-$USER-*; do
    [[ -e $d ]] || continue
    id=${d##*/alfworld-$USER-}; id=${id%%.*}
    if squeue -h -j "$id" -t RUNNING,COMPLETING 2>/dev/null | grep -q .; then echo "keep $d (job $id running)"; continue; fi
    echo "remove $d ($(du -sh "$d" 2>/dev/null | cut -f1))"; rm -rf -- "$d"
done
echo "$(hostname -s): $(df -h /tmp | tail -1)"
