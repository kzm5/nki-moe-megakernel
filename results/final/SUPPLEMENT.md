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
