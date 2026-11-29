#!/usr/bin/env bash
# Q6 T1: replicate V vs C at 2048, interleaved B C V, n=5 (same harness as Q5 T6).
T=/home/ubuntu/nki-moe-megakernel/tools
bash $T/bench_q4.sh q6_t1 2048 5 B C V
echo "$(date -u +%FT%TZ) T1_DONE" >> ~/runs/p1/bench_q6_t1.log
