#!/usr/bin/env bash
# Records when each phase marker first appears in Q6 run logs (logs carry no per-line timestamps).
O=~/runs/p1/q6_marks.log
while :; do
  for f in ~/runs/p1_q6_*.log; do
    [ -f "$f" ] || continue; n=$(basename $f .log)
    for m in "Loading model to Neuron" "Finished weights loading" "Warmup completed" "Beginning benchmark sampling" \
             "FATAL-RT" "EXIT_STATUS"; do
      grep -qF "$n|$m" $O 2>/dev/null && continue
      grep -qF "$m" $f && echo "$(date -u +%FT%TZ)|$n|$m" >> $O
    done
  done
  sleep 20
done
