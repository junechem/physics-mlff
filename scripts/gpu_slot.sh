#!/bin/bash
# gpu_slot.sh md|train COMMAND... : queue jobs on a small shared GPU so they cannot run it out of memory.
# There are two slots. An MD run or a quick check takes one, a training takes both. A job waits until its
# slot is free, and the slot is released when the job ends, however it ends.
kind=$1; shift
dir=${PHYSMLFF_LOCKS:-$HOME/.cache/physmlff}; mkdir -p "$dir"
exec 7>"$dir/slot1" 8>"$dir/slot2"
case $kind in
  train) flock 7; flock 8 ;;
  md) until flock -n 7 || flock -n 8; do sleep 2; done ;;
  *) echo "usage: gpu_slot.sh md|train COMMAND..." >&2; exit 2 ;;
esac
"$@"
