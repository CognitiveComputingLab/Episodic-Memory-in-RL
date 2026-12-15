#!/bin/bash
# Claim runs from a queue (queue.sh) and train them one after another until the queue is empty.
#   queue_worker.sh <queue> <worker-id> [ssh-host]
# With ssh-host the queue is on that host (~/Episodic-Memory-in-RL), and this machine trains with its own checkout.
# PY selects the interpreter (default python3). Each run's output goes to logs/<queue>/<run_name>.out.
set -uo pipefail
QUEUE="$1"; WID="$2"; HOST="${3:-}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
cd "$REPO"; mkdir -p "logs/$QUEUE"

q() {   # run a queue.sh command locally or on the queue's host; retry ssh failures (exit 255)
  local tries=0 rc
  while true; do
    if [ -n "$HOST" ]; then
      ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "bash ~/Episodic-Memory-in-RL/queue.sh $*"; rc=$?
    else
      bash "$REPO/queue.sh" "$@"; rc=$?
    fi
    [ $rc -ne 255 ] && return $rc
    tries=$((tries + 1)); [ $tries -ge 10 ] && return $rc
    sleep 30
  done
}

exp=$(if [ -n "$HOST" ]; then ssh -o BatchMode=yes "$HOST" "cat ~/Episodic-Memory-in-RL/logs/queue/$QUEUE/experiment"; \
      else cat "logs/queue/$QUEUE/experiment"; fi)
while claim=$(q claim "$QUEUE" "$WID"); do
  read -r i name <<< "$claim"
  echo "$(date -Is) [$WID] start $i $name"
  if $PY run_experiment.py "$exp" --index "$i" > "logs/$QUEUE/$name.out" 2>&1; then state=done; else state=failed; fi
  q mark "$QUEUE" "$i" "$state"
  echo "$(date -Is) [$WID] $state $i $name"
done
echo "$(date -Is) [$WID] queue empty, exiting"
