#!/bin/bash
# Bucket-invariance comparisons from existing teacher-forced captures (CPU only).
set -u
PY=~/venv-neuron-229/bin/python
T=/home/ubuntu/nki-moe-megakernel/tools
O=/home/ubuntu/nki-moe-megakernel/results/phase1/q7_t1
V=~/runs/p1/val
declare -A D=(
 [XLA_768]=$V/xla_plain [XLA_2048]=$V/xla_s2048_plain [XLA_4096]=$V/xla_s4096_plain [XLA_8192]=$V/xla_s8192_plain
 [B_768]=$HOME/runs/repro_proof/validate/B_s768 [B_2048]=$V/B_s2048_plain [B_4096]=$V/B_s4096_plain [B_8192]=$V/B_s8192_plain
 [C_768]=$V/nki [C_2048]=$V/C_s2048_plain [C_4096]=$V/C_s4096_plain
 [V_768]=$V/agent_c1_2 [V_2048]=$V/V_s2048_plain [V_4096]=$V/V_s4096_plain [V_8192]=$V/V_s8192_plain
 [XLAcap_768]=$V/xla_self
)
PAIRS="XLA_768:XLA_2048 XLA_768:XLA_4096 XLA_768:XLA_8192 XLA_2048:XLA_4096 XLA_2048:XLA_8192 XLA_4096:XLA_8192
B_768:B_2048 B_768:B_4096 B_768:B_8192 B_2048:B_4096 B_2048:B_8192 B_4096:B_8192
C_768:C_2048 C_768:C_4096 C_2048:C_4096
V_768:V_2048 V_768:V_4096 V_768:V_8192 V_2048:V_4096 V_2048:V_8192 V_4096:V_8192
C_768:V_768 C_2048:V_2048 C_4096:V_4096 XLA_768:XLAcap_768"
for p in $PAIRS; do
  a=${p%%:*}; b=${p##*:}; out=$O/${a}_vs_${b}.json
  [ -f $out ] && continue
  echo "$(date -u +%T) $a vs $b"
  $PY $T/r2r_compare.py ${D[$a]} ${D[$b]} --out $out
done
echo DONE
