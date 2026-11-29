# Post-freeze supplementary results (Q6 + Q7, Nov 28–30, 2026)

**Post-freeze supplementary.** Not part of the frozen results in [`SUMMARY_FINAL.md`](SUMMARY_FINAL.md) / [`NUMBERS.md`](NUMBERS.md), which are unchanged. Queues: [`docs/queues/Q6.md`](../../docs/queues/Q6.md) (T1–T3), [`docs/queues/Q7.md`](../../docs/queues/Q7.md) (bucket invariance, corrections; CPU only). Number sources not in `NUMBERS.md`: [`NUMBERS_SUPP.md`](NUMBERS_SUPP.md). Same hardware, SDK, builds and harness as the freeze. Ledger: [`results/phase1/ledger.jsonl`](../phase1/ledger.jsonl) (ids below get a `_20261129` suffix). Claims are Measured unless marked Hypothesis.

## T1 — V vs C at 2048, replication (Measured)

`tools/q6_t1.sh` → `tools/bench_q4.sh q6_t1 2048 5 B C V`: the Q5 T6 harness and flags, one order per round (B → C → V), each run in a separate process, page cache pre-warmed, Nov 29 03:27–12:03 UTC. Stats: `tools/bench_q4_stats.py` → [`results/phase1/bench_q6_t1.json`](../phase1/bench_q6_t1.json). Run ids `p1_q6_t1_{B,C,V}_s2048_r{1..5}`.

TKG p50 (ms), mean ± std per session; the two sessions are reported side by side, not pooled:

| Config | Frozen session (Q5 T6, Nov 27, n=3) | This session (Q6 T1, Nov 29, n=5) |
|---|---|---|
| B | 10.922 ± 0.002 | 10.935 ± 0.024 |
| C | 10.388 ± 0.052 | 10.363 ± 0.029 |
| V | 10.194 ± 0.216 | 10.113 ± 0.027 |

Rounds (this session): B 10.893 / 10.945 / 10.941 / 10.940 / 10.958; C 10.327 / 10.366 / 10.401 / 10.343 / 10.378; V 10.123 / 10.132 / 10.118 / 10.127 / 10.066.

| Delta (ms) | Frozen: mean (2 × pooled std); paired by round | This session: mean (2 × pooled std); paired by round; paired mean ± std |
|---|---|---|
| **V − C** | −0.194 (0.314); −0.262, −0.325, +0.005 | **−0.250 (0.056)**; −0.204, −0.235, −0.283, −0.216, −0.312; −0.250 ± 0.046 |
| V − B | −0.728 (0.305); −0.849, −0.858, −0.478 | −0.822 (0.052) (−7.52%); −0.770, −0.813, −0.823, −0.812, −0.892; −0.822 ± 0.044 |
| C − B | −0.534 (0.074) | −0.572 (0.054) (−5.23%); −0.566, −0.578, −0.540, −0.597, −0.580; −0.572 ± 0.021 |

- **Reading: replicated.** V − C = −0.250 ms, beyond 2 × pooled std (0.056) in this session; every round has V faster than C. In the frozen session the delta was not significant only because of V's one high round (r3 10.443); its other two rounds (−0.262, −0.325) agree with this session.
- Limits: one session, n=5; 2048 only. Every run ended `EXIT_STATUS=1` *after* writing its benchmark report: `main.py`'s post-benchmark score step reads compile HLOs from `/tmp/nxd_model`, which the pre-approved `/tmp` cleanup removed. The TKG numbers come from the reports and are unaffected (FINDINGS, Q6 state on start).

## T2 — frozen validator v1.1 on the 8192 builds (Measured)

`tools/q6_chain.sh t2` (same procedure as the 2048 / 4096 validations, Q4 T4): XLA compiled at 8192 here (`traced_xla_trn2_229_s8192_greedy`, compile + capture 82 min), then B (`traced_libmoe_…_s8192_greedy_sweep`) and V (`traced_V_q3final_s8192`, `MK_AGENT_VARIANT=1`); `device.py --tf --ppl --repeat --seq-len 8192`, scored vs the XLA 8192 logits and vs the 768 baseline. Nov 29 12:03–14:05 UTC, 2.0 h of the 5 h box. Run ids `p1_q6_t2_{xla,B,V}_s8192`, all `EXIT_STATUS=0`. Reports: [`results/phase1/q6_t2_s8192/`](../phase1/q6_t2_s8192/). **Like the 2048 and 4096 checks, this covers positions < 768 only (v1 corpus); it does not test long-context accuracy.** C is not validated at 8192 (it hangs; T3).

| Build at 8192 | v1.1 | mean KL vs golden | KL ratio vs XLA 8192 | KL ratio vs XLA 768 | top-1 = golden | worst pos max KL / gross | ppl | run-to-run (in-process) |
|---|---|---|---|---|---|---|---|---|
| XLA | PASS | 2.2588e-03 | 1.0000 | 0.9996 | 98.747% | 0.833 / 0 | 8.3933 | 64/64 |
| B lib MoE | PASS | 1.9331e-03 | 0.8558 | 0.8554 | 98.678% | 0.564 / 0 | 8.3790 | 64/64 |
| V | **FAIL** (`worst_pos`) | 2.2320e-03 | 0.9881 | 0.9877 | 98.733% | 0.961 / **2** | 8.3873 | 64/64 |

- **V fails v1.1 at 8192** on one row: `worst_pos` finds 2 gross positions (p40 pos 87, p42 pos 93: candidate KL > 0.2 with a top-1 change where the baseline is clean, KL < 0.01). Every other row passes: KL ratio 0.988 (limit 1.25), ppl within 0.5%, run-to-run bit-identical. At 4096 V passed with 0 gross positions (max KL 0.858, ratio 0.914).
- **XLA and B are bit-identical between their 2048, 4096 and 8192 builds** (7,264/7,264 positions, max |Δlogit| 0); their 768 builds differ from the longer builds on 14 of 64 prompts, only at positions past 512 (Q7 bucket-invariance section). **V is not bucket-invariant at any length:** V 4096 vs V 8192 differ at 6,958 positions (76 top-1 changes, mean KL between them 1.7e-3), and V 2048 vs V 4096 already differ at 7,127 (94 top-1 changes, 1.9e-3). The 8192 failure is that bucket-to-bucket variation crossing the gross-position threshold on 2 positions, not a new kind of failure (`r2r_*.json` in the reports dir).
- Hypothesis (untested): the megakernel attention's KV reduction order depends on the compiled length (it attends over the whole compiled-length cache in every bucket), while XLA and the library path give the same result for the same bucket size whatever the compiled length. Measured in Q7: C and V at 4096 are **not** bit-identical (they differ on 2 of 64 prompts, KL between them 4.7e-6, no top-1 changes), but C and V drift between lengths in the same way, and that drift is 200–400× larger than the C-vs-V difference, so the length dependence is in the shared attention kernel, not in V's collectives (Q7 section).
- Limits: positions < 768 only; one capture per build. V's frozen 8192 timing (10.313 ms) is from a build that does not pass v1.1; cite it with this caveat.

## T3 — C at 8192, one retry: the hang reproduces (Measured)

`tools/q6_chain.sh t3`, Nov 29 14:07–14:57 UTC (50 min of the 2 h box). C = `traced_nki_trn2_229_s8192_greedy_sweep` (unmodified, `--enable-nki --skip-compile`, same flags as the bench harness, plus `PYTHONUNBUFFERED=1` so log markers land in order). Runtime log level: `NEURON_RT_LOG_LEVEL` unset (runtime default). `dmesg -w` captured for the whole run. Watchdog: kill if no exit 20 min after the first runtime error (the runtime reports a stuck step after its 30 s exec timeout; the logs have no per-step output) or 45 min after warmup. Run id `p1_q6_t3_C_s8192` (status fail); device check `p1_q6_t3check_B_s768_r1`. Logs, the runtime's collectives core dump and the Neuron lines of `dmesg`: [`results/phase1/q6_t3/`](../phase1/q6_t3/).

**Reading: reproduces.** Timeline (UTC): start 14:07:47 → weights loaded 14:30:53 → warmup done 14:31:13 → benchmark started → first runtime error 14:37:05 → process exited by itself 14:38:36 (`EXIT_STATUS=1`, `RuntimeError: Failed to execute the model status=1200`). The watchdog did not need to kill it.

Where it stopped:
- In the token-generation graph, bucket `_tp0_bk6` (`model.MODULE_3bb1a795…+dc551b1f.neff`), inside the benchmark's timed loop (`benchmark.py:479`), so at least the benchmark's warm-up generate (a full prompt + decode) completed first. The Nov 26 hang stopped in `_tp0_bk4`, in the benchmark's warm-up generate (`benchmark.py:469`), ~2 min after warmup.
- Same signature both times: on 3 of 4 ranks "missing collectives status … Suspected hang in collectives operation 63 (OP:1, STREAM:0). Only got collectives START notification"; on the 4th (NC 4 here, NC 0 on Nov 26) "hang after successful execution of collectives operation 0 … Likely not a collectives issue". Then `execution timeout (30000 ms)`, `FATAL-RT-UNDEFINED-STATE` on all four, `NRT_EXEC_HW_ERR_COLLECTIVES` ×4 and `NRT_EXEC_HW_ERR_DMA_ABORT` ×1.
- `dmesg`: no driver-level errors; only the runtime's own messages (mirrored) and the normal core claim / reset / HBM scrub / release lines.

Recovery: no process held the device after exit; `sudo rmmod neuron && sudo modprobe neuron` (rc 0, 14:39:41), done as a precaution (whether the device was wedged this time was not tested first). **Device check: B@768 n=1 ran normally, TKG p50 10.497 ms** (frozen B@768 10.522 ± 0.030).

- Limits: two attempts in total (Nov 26 and this one), both failed; the stop point differs (bucket index and benchmark phase), so the hang is reproducible but not at a fixed step. Not diagnosed; no kernel changes, no fix (per the queue). The frozen Hypothesis (C's per-layer SB2SB all-reduce collectives at this build; V, which replaces them, runs) is consistent with the "collectives operation 63" signature but is not tested.

## Q7 T1 — bucket invariance across compiled lengths (Measured, CPU only)

`tools/q7_t1.sh` runs `tools/r2r_compare.py` on teacher-forced validator captures already on disk (no new captures), Nov 29 19:45–20:16 UTC. Positions: the v1 corpus (64 prompts, 7,264 positions, all < 768). For each pair: % of positions bit-identical, max |Δlogit|, mean KL(a ‖ b), top-1 agreement. Table: [`bucket_invariance.csv`](bucket_invariance.csv) (`tools/q7_t1_table.py`); per-pair and per-prompt JSONs: [`results/phase1/q7_t1/`](../phase1/q7_t1/); first differing step per prompt: `tools/q7_t1_firstdiff.py`. Captures: XLA `xla_plain` (768), `xla_s{2048,4096,8192}_plain`; B `repro_proof/validate/B_s768` (production build, bit-identical to the frozen B capture, Q4b T11), `B_s{2048,4096,8192}_plain`; C `nki` (768), `C_s{2048,4096}_plain`; V `agent_c1_2` (768), `V_s{2048,4096,8192}_plain`.

| Build | Pair | Bit-identical positions | Prompts differing | max \|Δlogit\| | mean KL | top-1 agreement |
|---|---|---|---|---|---|---|
| XLA | 768 vs 2048 / 4096 / 8192 | 87.78% (888 differ) | 14/64 | 13.84 | 2.92e-4 | 99.85% |
| XLA | 2048 vs 4096, 2048 vs 8192, 4096 vs 8192 | **100%** | 0/64 | 0 | 0 | 100% |
| B | 768 vs 2048 / 4096 / 8192 | 87.76% (889 differ) | 14/64 | 18.13 | 2.67e-4 | 99.86% |
| B | 2048 vs 4096, 2048 vs 8192, 4096 vs 8192 | **100%** | 0/64 | 0 | 0 | 100% |
| C | 768 vs 2048 | 1.79% | 64/64 | 21.06 | 1.87e-3 | 98.84% |
| C | 768 vs 4096 | 1.89% | 64/64 | 20.03 | 1.59e-3 | 98.94% |
| C | 2048 vs 4096 | 1.89% | 64/64 | 13.33 | 1.87e-3 | 98.71% |
| V | 768 vs 2048 | 1.79% | 64/64 | 21.13 | 1.88e-3 | 98.84% |
| V | 768 vs 4096 | 1.89% | 64/64 | 20.09 | 1.59e-3 | 98.94% |
| V | 768 vs 8192 | 1.94% | 64/64 | 17.38 | 1.93e-3 | 99.04% |
| V | 2048 vs 4096 | 1.89% | 64/64 | 13.33 | 1.87e-3 | 98.71% |
| V | 2048 vs 8192 | 1.80% | 64/64 | 14.09 | 1.89e-3 | 98.97% |
| V | 4096 vs 8192 | 4.21% | 64/64 | 12.05 | 1.74e-3 | 98.95% |
| **C vs V** | at 768 | 98.38% (118 differ) | 2/64 (p44, p57) | 3.25 | 9.6e-6 | 100% |
| **C vs V** | at 2048 | **100%** | 0/64 | 0 | 0 | 100% |
| **C vs V** | at 4096 | 99.28% (52 differ) | 2/64 (p00, p03) | 4.25 | 4.7e-6 | 100% |
| XLA capture vs production | 768 | 89.54% (760 differ) | 8/64 (p48–p56) | 5.69 | 2.56e-4 | 99.86% |

Not available: C at 8192 (it hangs, no capture); E and Eh at 2048 / 4096 (their builds were benchmarked but never captured with the validator; teacher-forced outputs exist at 768 only). No raw outputs needed for these pairs had been deleted.

- **XLA and B depend on the bucket used, not on the compiled length.** Their 2048, 4096 and 8192 builds are bit-identical. Their 768 builds differ only on the 14 prompts that reach past position 512 (p20–p23, p54–p63), and only from the first step past 512 (the prefill when the prompt is longer than 512; otherwise decode steps at positions 514–517). NxDI's auto-bucketing gives the 768 build buckets 128 / 256 / 512 / 768 and the longer builds 128 / 256 / 512 / 1024 / … (`neuronx_distributed_inference/modules/autobucketing.py:generate_buckets`), so past 512 the 768 build runs a 768 bucket where the others run 1024. The drift is small (mean KL 2.7–2.9e-4; 10–11 top-1 changes).
- **C and V depend on the compiled length at every position.** Between any two lengths, 96–98% of positions differ, on all 64 prompts. The first difference comes at once: C 768 vs 2048 differ at the prefill on 11 prompts, and on the rest by decode step 12 at the latest (median step 1), including the 44 prompts whose first differing position is in the 128 bucket, where XLA and B are identical. Mean KL between lengths is 1.6–1.9e-3, close to each build's own error vs golden (2.07–2.23e-3), with 70–94 top-1 changes. The error vs golden does not grow with length (V mean KL 2.17 / 2.18 / 2.06 / 2.23e-3 at 768 / 2048 / 4096 / 8192). Hypothesis (untested): the megakernel attention attends over the whole compiled-length cache (masked) in every bucket, so its reduction depends on the compiled length.
- **C and V drift the same way.** On 60 of 64 prompts, C's and V's cross-length differences are identical (same positions, same top-1 changes, same max |Δ|). They differ only on the 4 prompts where C and V differ from each other (p44 and p57 at 768, p00 and p03 at 4096). Totals match too: 7,134 / 7,127 / 7,127 positions and 84 / 77 / 94 top-1 changes for 768–2048 / 768–4096 / 2048–4096.
- **Attention-kernel drift vs collectives-change drift.** At a fixed length, C vs V (the collectives change) is KL 0–1e-5 with no top-1 change. Across lengths, the attention kernel's drift is KL 1.6–1.9e-3 with 70–94 top-1 changes, 200–400× larger. The length dependence that fails V at 8192 is therefore the shared attention kernel's, and (Hypothesis) C would show it too; C at 8192 cannot be checked.
- C vs V at 4096 differ on p00 and p03 only (from positions 105 and 116 on). That accounts for the whole difference between their 4096 KL ratios (C 0.9173, V 0.9141; C mean KL 2.0719e-3, V 2.0648e-3).
- The capture-vs-production check repeats Q1's finding (`FINDINGS.md:518`): 8/64 prompts (p48–p56) differ, with max per-position KL 0.22. That explains XLA's 0.9991 KL ratio in tab3 (`NUMBERS_SUPP.md`).
- Limits: positions < 768 only; one capture per build; the 768 builds are separate compiles from the `_sweep` and `q3final` builds at the other lengths, so "768 vs X" compares build and length together. For XLA and B the differences sit exactly at the bucket change, which points to the bucket rather than the build.

## Corrections to frozen files (Q6 + Q7)

The frozen files are not edited. **Which version to cite:** for each statement listed below, cite the corrected statement here (SUPPLEMENT.md as of Q7, Nov 30). For everything else, the frozen files of Nov 28 (`SUMMARY_FINAL.md`, `NUMBERS.md`, `TABLES.md`, tab/fig CSVs) remain the version of record.

| Frozen statement | File:line | Corrected statement | Source |
|---|---|---|---|
| Gate 4 at 8192, secondary: "V 10.313 vs B 11.398 ms: 9.52%", verdict "≥ 5%" | `tab7_gates.csv:6`; `TABLES.md:96`; `NUMBERS.md:50` | V's 8192 build **fails v1.1** (`worst_pos`, 2 gross positions), so it is not a validated variant and Gate 4 has no validated V at 8192. The 10.313 ms / 9.52% is the timing of a build that fails v1.1. 2048 and 4096 are unchanged (those V builds pass). | Q6 T2 above |
| Headline table, 8192 row "V 10.313 ± 0.006 … 9.52%"; "At 2048 / 4096 / 8192 V clears 5%" | `SUMMARY_FINAL.md:20,23` | V clears 5% at 2048 / 4096 (validated builds). At 8192 the build fails v1.1; report the 9.52% only with that caveat. | Q6 T2 |
| "V's lead over B keeps growing to 8192" | `SUMMARY_FINAL.md:25` | The timing holds, but the 8192 point is a build that fails v1.1. | Q6 T2 |
| "C @ 8192 runtime … hang …; 1 attempt" | `NUMBERS.md:78` | Hangs on **2 of 2 attempts** (Nov 26: bucket `_tp0_bk4`, benchmark warm-up; Nov 29: `_tp0_bk6`, timed loop). Same collectives-op-63 signature, not at a fixed step. | Q6 T3 |
| "C hangs at runtime at 8192 (one attempt; device wedged until a driver reload)" | `SUMMARY_FINAL.md:29` | 2 of 2 attempts. The device was wedged after the **Nov 26** hang: the next three processes failed HBM init, and the driver was reloaded. After the **Nov 29** hang the driver was reloaded as a precaution, without first testing whether the device was wedged, so "the hang wedges the device" is shown for one attempt only. | Q6 T3; `FINDINGS.md:91` |
| "V − C @ 2048: −0.194 ms (2σ pooled 0.314)", not significant | `NUMBERS.md:26` | The frozen session's value stands as measured. The difference **replicates and is significant** in a second session: −0.250 ms (2σ 0.056, n=5, every round negative). | Q6 T1 |
| "the 2048 and 4096 builds of XLA, B, C, V pass v1.1 at positions < 768" (no 8192 statement) | `SUMMARY_FINAL.md:27` | Addition: at 8192, XLA and B pass, V fails (`worst_pos`), and C is not validated (it hangs). Still positions < 768 only. | Q6 T2 |
| "C and V are bit-identical on 62/64 prompts at 768, all prompts at 2048" (4096 not stated) | `SUMMARY_FINAL.md:26` | Addition: at 4096, 62/64 prompts are identical too (p00 and p03 differ; KL between them 4.7e-6, no top-1 changes). The frozen sentence stays correct. | Q7 T1 |

Corrections to this file's own Q6 text (not frozen; edited in place in Q7): "C and V at 4096 were bit-identical (Q4 T5)" was wrong (Q4 T5 was the 768 check), and "XLA and B are bit-identical between their 4096 and 8192 builds" is now stated precisely (invariant at 2048 / 4096 / 8192, differing from 768 past position 512).

## Wrap-up

T1 replicated; T2 XLA and B pass, V fails (`worst_pos`); T3 the hang reproduces. Frozen files under `results/final/` other than this one are unchanged. Disk cleanup (pre-approved): 31 GB, all items in `~/runs/deletions.log`.

Q7 (Nov 29, CPU only): bucket-invariance table added; this file's Q6 C = V at 4096 claim corrected; corrections to frozen files listed above; number sources in `NUMBERS_SUPP.md`. No compiles, device jobs or deletions. Frozen files unchanged.
