#!/usr/bin/env bash
# Q6 device chain: t2 = frozen validator v1.1 at --seq-len 8192 (XLA compiled here, then B, V);
# t3 = one retry of C at 8192 under a watchdog, then a B@768 device check.
# Usage: q6_chain.sh STEP...   (steps: t2 t3)
Q=/home/ubuntu/qwen-30b-a3b; V=/home/ubuntu/runs/p1/val
MK=/home/ubuntu/nki-moe-megakernel; T=$MK/tools; WT=$MK/.claude/worktrees
DEV=$WT/q1q2/tools/validator/device.py; VAL=$WT/q1q2/tools/validator/validate.py
C=$WT/q1q2/results/phase1/corpus/corpus.json
PY=~/venv-neuron-229/bin/python
COMMON=(--on-device-sampling --top-k 1 --do-sample '' --output-logits)
L=~/runs/p1/q6_chain.log
WATCH_S=${WATCH_S:-1200}   # no exit this long after the first runtime error = hang
NOERR_S=${NOERR_S:-2700}   # no exit this long after warmup = hang
LOAD_S=${LOAD_S:-9000}     # no warmup this long after start = load failure
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
warm() { for f in $Q/hf_model/model-*.safetensors; do dd if=$f of=/dev/null bs=16M 2>/dev/null; done; }
st() { grep -o 'EXIT_STATUS=[0-9]*' ~/runs/$1.log | tail -1; }
ev() { local s=fail; [ "$(st $1)" = EXIT_STATUS=0 ] && s=ok
  $PY ~/runs/ledger_event.py "$1_$(date -u +%Y%m%d)" ~/runs/$1.log status=$s "${@:2}" > /dev/null; }

t2() {
  s=8192; out_dir=$MK/results/phase1/q6_t2_s$s; mkdir -p $out_dir
  for c in xla B V; do
    case $c in
      xla) kind=xla; d=$Q/traced_xla_trn2_229_s${s}_greedy; env="MK_DIR=$WT/q1q2" ;;
      B) kind=libmoe; d=$Q/traced_libmoe_trn2_229_s${s}_greedy_sweep; env="MK_DIR=$WT/q1q2" ;;
      V) kind=nki; d=$Q/traced_V_q3final_s$s; env="MK_DIR=$WT/q3/wt/c1_35309c3 MK_AGENT_VARIANT=1" ;;
    esac
    name=p1_q6_t2_${c}_s$s; out=$V/${c}_s${s}_plain
    if [ ! -f $out/device.json ]; then
      ( exec 9> ~/runs/device.lock; flock 9; warm; df -h / | tail -1 >> $L; log "start $name"
        # shellcheck disable=SC2086
        env $env ~/runs/run_py.sh $name $DEV $kind $d $out --corpus $C --refs ~/runs/p1/refs --tf --ppl --repeat --seq-len $s )
      ev $name kind=validator_device task=Q6-T2 backend=$c seq_len=$s notes="frozen device.py --seq-len $s"
      log "end $name $(st $name)"
    fi
    [ -f $out/device.json ] || { log "no capture for $name"; [ $c = xla ] && return 1; continue; }
    $PY $VAL score --cand $out --base-logits $V/xla_s${s}_plain --out $out/report.json > $out/score.log 2>&1
    $PY $VAL score --cand $out --out $out/report_base768.json > $out/score_base768.log 2>&1
    $PY -c "import json,sys; o=sys.argv[1]; json.dump({'report': json.load(open(o+'/report.json')), 'report_base768': json.load(open(o+'/report_base768.json'))}, open(sys.argv[2],'w'), indent=1)" \
      $out $out_dir/$c.json
  done
}

t3() {
  name=p1_q6_t3_C_s8192; R=~/runs/p1/q6_t3; mkdir -p $R
  ( exec 9> ~/runs/device.lock; flock 9; warm
    echo "NEURON_RT_LOG_LEVEL=${NEURON_RT_LOG_LEVEL:-unset (runtime default)}" > $R/rt_log_level.txt
    sudo dmesg > $R/dmesg_before.txt
    sudo dmesg -w > $R/dmesg_w.txt 2>&1 9>&- & dpid=$!
    df -h / | tail -1 >> $L; log "start $name (watchdog ${WATCH_S}s after first runtime error, ${NOERR_S}s after warmup)"
    MK_DIR=$WT/q1q2 PYTHONUNBUFFERED=1 setsid bash ~/runs/run_job.sh $name $Q/traced_nki_trn2_229_s8192_greedy_sweep --enable-nki \
      --seq-len 8192 "${COMMON[@]}" --skip-compile > /dev/null 2>&1 9>&- & jpid=$!
    # stdout is block-buffered and has no per-step output; a stuck step shows as the runtime's
    # 30 s exec-timeout errors (stderr). Hang = no exit WATCH_S after the first runtime error,
    # or no exit NOERR_S after warmup (healthy 2048 run: ~18 min warmup -> exit).
    t0=$(date +%s); tw=""; te=""; verdict=""
    while kill -0 $jpid 2>/dev/null; do
      sleep 30; now=$(date +%s)
      if [ -z "$tw" ] && grep -q "Warmup completed" ~/runs/$name.log; then tw=$now; log "$name warmup done at +$((now - t0))s"; fi
      if [ -z "$te" ] && grep -q -E "FATAL-RT|ERROR +TDRV|NRT_EXEC_HW_ERR" ~/runs/$name.log; then te=$now; log "$name first runtime error at +$((now - t0))s"; fi
      if [ -n "$te" ] && [ $((now - te)) -ge $WATCH_S ]; then verdict=hang; break; fi
      if [ -n "$tw" ] && [ $((now - tw)) -ge $NOERR_S ]; then verdict=hang_noexit; break; fi
      if [ -z "$tw" ] && [ $((now - t0)) -ge $LOAD_S ]; then verdict=load_timeout; break; fi
    done
    if [ -n "$verdict" ]; then
      log "$name $verdict: killing process group $jpid"
      kill -TERM -- -$jpid 2>/dev/null; sleep 60; kill -KILL -- -$jpid 2>/dev/null; sleep 10
      echo "EXIT_STATUS=killed_$verdict" >> ~/runs/$name.log
    else
      wait $jpid
    fi
    sleep 30; kill $dpid 2>/dev/null; sudo dmesg > $R/dmesg_after.txt
    cp ~/runs/$name.log $R/run.log
    ls -la /tmp/neuron-core-dump /tmp/neuron-input-dump > $R/dumps_ls.txt 2>&1
    sudo lsof /dev/neuron0 > $R/lsof_after.txt 2>&1
    fatal=$(grep -c -E "FATAL-RT|ERROR +TDRV|NRT_EXEC_HW_ERR" ~/runs/$name.log)
    log "end $name verdict=${verdict:-exited} $(st $name) runtime_errors=$fatal"
    if [ -n "$verdict" ] || [ "$fatal" -gt 0 ] || [ "$(st $name)" != EXIT_STATUS=0 ]; then
      if [ -s $R/lsof_after.txt ] && grep -q python $R/lsof_after.txt; then log "device still held; not reloading driver"; else
        sudo rmmod neuron && sudo modprobe neuron; log "driver reload rc=$? $(neuron-ls 2>&1 | grep -c 'trn2.3xlarge')"; fi
    fi )
  if [ -f ~/runs/$name/benchmark_report.json ]; then
    bash ~/runs/ledger_bench.sh $name 8192 C "q6_t3 C 8192 retry (watchdog)" >> $L 2>&1
  else
    ev $name kind=bench task=Q6-T3 backend=C seq_len=8192 notes="C 8192 retry under watchdog; logs ~/runs/p1/q6_t3"
  fi
  bash $T/bench_q4.sh q6_t3check 768 1 B
  log "T3 check $(grep -o 'EXIT_STATUS=[0-9]*' ~/runs/p1_q6_t3check_B_s768_r1.log | tail -1)"
}

for step in "$@"; do
  log "STEP $step"
  case $step in t2) t2 ;; t3) t3 ;; esac
  log "STEP_DONE $step"
done
log "CHAIN_DONE $*"
