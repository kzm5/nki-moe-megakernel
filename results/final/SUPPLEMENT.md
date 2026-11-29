# Post-freeze supplementary results (Q6, Nov 28–30, 2026)

**Post-freeze supplementary.** Not part of the frozen results in [`SUMMARY_FINAL.md`](SUMMARY_FINAL.md) / [`NUMBERS.md`](NUMBERS.md), which are unchanged. Queue: [`docs/queues/Q6.md`](../../docs/queues/Q6.md). Same hardware, SDK, builds and harness as the freeze. Ledger: [`results/phase1/ledger.jsonl`](../phase1/ledger.jsonl) (ids below get a `_20261129` suffix). Claims are Measured unless marked Hypothesis.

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
- **XLA and B are bit-identical between their 4096 and 8192 builds** (7,264/7,264 positions, max |Δlogit| 0). **V is not bucket-invariant at any length:** V 4096 vs V 8192 differ at 6,958 positions (76 top-1 changes, mean KL between them 1.7e-3), and V 2048 vs V 4096 already differ at 7,127 (94 top-1 changes, 1.9e-3). The 8192 failure is that bucket-to-bucket variation crossing the gross-position threshold on 2 positions, not a new kind of failure (`r2r_*.json` in the reports dir).
- Hypothesis (untested): the megakernel attention's KV reduction order depends on the bucket length (tile count over the cache), while XLA and the library path reduce the padded cache in a length-independent order. C and V at 4096 were bit-identical (Q4 T5), so this is the attention kernel, not V's collectives.
- Limits: positions < 768 only; one capture per build. V's frozen 8192 timing (10.313 ms) is from a build that does not pass v1.1; cite it with this caveat.
