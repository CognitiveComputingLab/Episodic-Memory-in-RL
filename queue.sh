#!/bin/bash
# A work queue of experiment runs on the cluster's shared filesystem. A claim is an atomic mkdir, so any number of
# workers (cluster jobs via run_queue.sh, other machines via queue_worker.sh over ssh) never take the same run.
#
#   queue.sh init   <queue> <experiment> <index>...   create the queue; runs are claimed in the order given
#   queue.sh claim  <queue> <worker>                   print the next unclaimed "index run_name" (exit 1: none left)
#   queue.sh mark   <queue> <index> done|failed
#   queue.sh status <queue>                            counts, plus runs claimed but not finished
#   queue.sh release <queue> <index>                   un-claim a run (after its worker died) so it is retried
#
# The queue lives in logs/queue/<queue>/ next to this script.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cmd="$1"; Q="$REPO/logs/queue/$2"

case "$cmd" in
  init)
    [ -e "$Q" ] && { echo "queue $Q already exists" >&2; exit 2; }
    exp="$3"; shift 3
    mkdir -p "$Q/claimed" "$Q/done" "$Q/failed"
    echo "$exp" > "$Q/experiment"
    # "index run_name" per line, run names from the experiment's own configs
    (cd "$REPO" && python3 -c "
import importlib, sys
m = importlib.import_module(sys.argv[1])
for i in sys.argv[2:]:
    print(i, m.make_config(int(i)).trainer.run_name)
" "$exp" "$@") > "$Q/order"
    wc -l < "$Q/order" ;;
  claim)
    while read -r i name; do
      if mkdir "$Q/claimed/$i" 2>/dev/null; then
        echo "$3 $(hostname) $(date -Is)" > "$Q/claimed/$i/by"
        echo "$i $name"; exit 0
      fi
    done < "$Q/order"
    exit 1 ;;
  mark)
    mkdir -p "$Q/$4/$3"; date -Is > "$Q/$4/$3/at" ;;
  release)
    rm -rf -- "$Q/claimed/$3" ;;
  status)
    total=$(wc -l < "$Q/order"); claimed=$(ls "$Q/claimed" | wc -l)
    done_=$(ls "$Q/done" | wc -l); failed=$(ls "$Q/failed" | wc -l)
    echo "total $total  claimed $claimed  done $done_  failed $failed  unclaimed $((total - claimed))"
    for d in "$Q"/claimed/*/; do
      [ -d "$d" ] || continue; i=$(basename "$d")
      [ -e "$Q/done/$i" ] || [ -e "$Q/failed/$i" ] || echo "running $i $(grep "^$i " "$Q/order" | cut -d' ' -f2) $(cat "$d/by")"
    done
    for d in "$Q"/failed/*/; do [ -e "$d" ] && echo "FAILED $(basename "$d")"; done; true ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
