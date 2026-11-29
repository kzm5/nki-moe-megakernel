# Source addendum to NUMBERS.md (Q7 T3)

**Post-freeze supplementary.** Numbers the report's Sections 4, 6 and 7 use that [`NUMBERS.md`](NUMBERS.md) does not list, each mapped to its source (file + field or line) and, where computed, its derivation. `NUMBERS.md` is unchanged. Line numbers refer to the files at commit `d5ea9a2` (Q7 start). All numbers Measured unless marked Hypothesis. Post-freeze results (Q6, Q7) are in [`SUPPLEMENT.md`](SUPPLEMENT.md).

## Router census (Phase 0 Task R, Nov 12–13)

Corpus: the Phase 0 **24-prompt** validation set (2,816 decode positions × 48 layers = 135,168 layer-positions per build), **not** the v1 / v1.1 64-prompt corpus. Builds: library MoE (B's MoE kernel, capture build `traced_xlamoe_trn2_229_s768_router2`) and XLA (`traced_xla_trn2_229_s768_router`). Flips are tie-tolerant (golden's top-8 not a valid top-8 of the build's returned bf16 router logits).

| Number | Value (lib MoE / XLA) | Source |
|---|---|---|
| Share of MoE-output squared error on flipped layer-positions ("~87%") | 86.6% / 87.7% (flipped = 8.40% / 9.60% of layer-positions) | `results/phase0/FINDINGS.md:753` (table "Share of MoE-output squared error"); raw `~/runs/router/router_census.json` (not in git; produced by `tools/router_census.py`, command at `results/phase0/FINDINGS.md:722`) |
| Golden 8th−9th router-logit gap as flip predictor, AUC ("0.78") | 0.780 / 0.786 tie-tolerant (strict 0.829 / 0.829) | `results/phase0/FINDINGS.md:748` |
| Flip rate by golden-gap decile, smallest → largest (%) | lib MoE 27.9, 18.0, 11.9, 8.5, 6.1, 3.9, 2.8, 2.2, 1.5, 1.2; XLA 31.3, 20.8, 14.4, 10.3, 6.7, 4.7, 2.9, 2.3, 1.4, 1.2 | `results/phase0/FINDINGS.md:749` |
| Tie-tolerant flip rate | 8.40% / 9.60%; lib MoE − XLA −1.21 pp (per layer −2.70 … 0.00 pp) | `results/phase0/FINDINGS.md:738,743` |
| Exact-bf16-tie share of XLA flips | ~4 pp (strict 13.82% vs tie-tolerant 9.60%) | `results/phase0/FINDINGS.md:739,761` |

On the v1 corpus the validator's router row gives XLA 9.52% and B 8.11% (`NUMBERS.md`, rows "median ρ … router flips"); those, not the census, are the v1.1 numbers.

## H2.2 as a share of XLA's error

| Number | Value | Derivation |
|---|---|---|
| bf16 expert-GEMM inputs, % of XLA's KL ("30%") | 30.3% | `tab4_precision.csv` row `H2.2 expert GEMMs,bf16in` kl_mean 6.8457e-4 ÷ `tab3_accuracy.csv` row `XLA` kl_mean 2.2577e-3 |
| + bf16 accumulation, % of XLA's KL ("44%") | 43.7% | `tab4_precision.csv` row `bf16acc` kl_mean 9.8645e-4 ÷ 2.2577e-3 |

The denominator is XLA's capture build scored against the production baseline (tab3 `XLA` row, `reports_v11/xla_self.json` logits_tf.kl_mean_cand); the production build's own mean KL (2.2598e-3, `reports_v11/m1.json` logits_tf.kl_mean_base) gives the same 30% / 44% to two digits. Same statement in `results/phase1/FINDINGS.md:462,619`. The emulation is CPU-golden (fp32 model with only the expert GEMMs rounded), not a device build.

## Eh profile breakdown and the null-call cost

Eh profile: `p1_prof_Eh_s768`, rank vnc_1, bucket 128, 768 build (Q3 T3). Per-layer wall time by phase, from `results/phase1/t3/Eh_s768_b128_phase.json` field `<phase>.wall_us` (intervals merged per phase; the phases sum to `_total.wall_us`):

| Phase | µs/layer | Phase | µs/layer |
|---|---|---|---|
| moe.gate_up | 51.5 | xla.ops | 9.9 |
| idle | 29.0 | attn.core | 9.4 |
| moe.down | 27.7 | attn.o_proj | 7.3 |
| attn.qkv | 13.2 | attn.cc | 6.3 |
| moe.router | 12.8 | attn.x_load_y_store | 5.6 |
| moe.other | 10.2 | attn.block_other | 4.4 |
| xla.cc | 3.9 | attn.allreduce_gather | 2.6 |
| attn.qk_norm | 2.1 | attn.kv_update | 1.5 |
| attn.qk_rope | 1.0 | moe.cc | 0.9 |
| **total** (`_total.wall_us`) | **199.3** | | |

| Number | Value | Source |
|---|---|---|
| Eh, E, C wall µs/layer (768, bucket 128) | 199.3 / 231.3 / 192.7 | `tab5_profile.csv` wall_us; `t3/{Eh,E,C}_s768_b128_phase.json` `_total.wall_us` |
| Hoist recovers of E − C | 32.0 of 38.6 µs/layer (83%): idle −16.0, QKV −6.7, mask −4.3, RoPE −2.7, XLA glue −1.9, MoE gate_up −1.8, block_other −1.5 | `results/phase1/FINDINGS.md:385` (difference of the E and Eh phase JSONs) |
| Remaining Eh − C | +6.6 µs/layer: X load / Y store +5.6, MoE other +4.5, router +2.7, offset by XLA CC −4.2 and C's in-kernel layer glue −3.9 | `results/phase1/FINDINGS.md:386` (difference of the Eh and C phase JSONs) |
| Null NKI call cost (N − B), per step ("0.17 ms") | +0.169 ms/step (2 × pooled std 0.133); N 10.690 ± 0.039 ms, n=3 | `results/phase1/bench_t8b.json`; `results/phase1/FINDINGS.md:599,602` |
| Null NKI call cost, per call ("3.5 µs") | ≈ 3.5 µs = 0.169 ms ÷ 48 calls (one per layer) | `results/phase1/FINDINGS.md:602` |
| Null-call share of E − B | 10% (0.169 of E's +1.69 ms in that session) | `results/phase1/FINDINGS.md:602` |

The null-call numbers are from the T8b session (Nov 18, n=3, B → C → E → N → F interleaved), not the final session.

## Day-2 "gross errors" artifact (Phase 0, Nov 11–12)

| Number | Value | Source |
|---|---|---|
| Day-2 "gross single-step errors" | 16 (7 lib MoE, 9 megakernel), all with the emitted token already split from XLA's at an earlier step (7/7, 9/9) | `results/phase0/FINDINGS.md:539` (count), `:632–637` (audit table) |
| XLA's emitted token ≠ its own argmax at exact bf16 top-2 ties | 27 of 36 ties | `results/phase0/FINDINGS.md:630`; `~/runs/triage/tie_audit.json` (not in git; `tools/tie_audit.py`) |
| Gross positions under teacher forcing | 0 in 2,816 per build | `results/phase0/SUMMARY_DAY3.md:52`; `results/phase0/QUEUE_STATE.md:45` |

24-prompt Phase 0 corpus, free-running generation.

## Mutants (Gate 1), aggregate rows per mutant, v1.1

From `results/phase1/reports_v11/m{1..4}.json` fields `rows.op_boundary.per_boundary.{attn,moe,resid}.rho_median` / `rho_max` / `rho_max_layer`, `rows.router.delta_pp`, `rows.logits_tf.kl_ratio`, `rows.worst_pos.{gross_count,max_kl}`, `rows.perplexity.rel_delta`, `rows.run_to_run.status`. Same table: `results/phase1/FINDINGS.md:565–569` (gross counts there are v1.0; v1.1 at `:674–677`).

| Mutant | v1.1 | median ρ attn / MoE / resid | max ρ (layer) | router Δ (pp) | KL ratio | gross / max KL | ppl Δ | run-to-run |
|---|---|---|---|---|---|---|---|---|
| m1 bf16 down-proj accumulation | FAIL (worst_pos) | 1.018 / 1.016 / 1.021 | MoE 1.454 (L33) | +0.10 ¹ | 1.043 | 1 / 0.961 | −0.28% | bit-identical |
| m2 no top-k renormalization | FAIL (op_boundary, logits_tf, worst_pos, perplexity) | 9.36 / 8.01 / 11.37 | attn 48.76 (L1) | +80.1 ¹ | 301.4 | 1,373 / 14.07 | +166.5% | bit-identical |
| m3 reordered expert sum (control) | PASS | 1.016 / 1.014 / 1.013 | MoE 1.202 (L33) | +0.07 ¹ | 1.033 | 0 / 0.745 | −0.07% | bit-identical |
| m4 8th → 9th expert at L24 | FAIL (router) | 1.000 / 1.000 / 1.000 | MoE 1.575 (L24) | +2.10 (L24 +69.7) | 1.215 | 0 / 0.508 | −0.18% | bit-identical |

¹ m1–m3's router row is "not measurable" under v1.1 (per-layer captures deleted for disk before the rescore); the value carries over from the v1.0 reports (`results/phase1/FINDINGS.md:669`).

## Skill audit (Phase 1 T11, Nov 17–18)

Source: `results/phase1/SKILL_AUDIT.md`. Counts are of the listed bullets.

| Skill | Errors found | Other | Lines |
|---|---|---|---|
| nki-kernel-optimizer (trn2) | 5 errors: `hw_dge` enum name, `platform_target=` rejected, wrong venv path, no `nki.simulate` path / no bf16-rounding warning, Beta-1 syntax in examples (3 of them API/environment facts, the verdict's "3 checked facts") | 2 trn3-only facts stated without a trn2 caveat; planted flaws found 2/2 | `SKILL_AUDIT.md:20–28,58` |
| neuron-profile | 6 errors: time units (ns, not ps), "1 cycle ≈ 1 ns" (≈ 1.2 GHz), hardcoded CC-core 8, "layer 0 is slow" / CC-op count, output-size rule, `evt_wait_time` summing | 4 misses: multi-rank skew, LNC=2, interval merging, no-source bucket; numbers agree with `profile_table.py` on every row | `SKILL_AUDIT.md:47–55,59` |

The skills were fixed in Q3 T1 (`2af2cf5`, doc-only).

## Agent study (Q3 T4, Nov 20–23)

Source: `results/final/tab6_agents.csv` (columns compiled, compile_failures, pass_v1.1, nondeterministic, eligible, interventions, idle_min), which reads `results/phase1/t4/agent_study_meta.json` and `t4/reports/agent_*.json`.

| Number | Value | Derivation / source |
|---|---|---|
| Setup-C builds compiled | 7 | c1 3 + c2 2 + c2r 2 (tab6 `compiled`) |
| Setup-C builds non-deterministic | 2 (c1 iter 1, c2r iter 2) | tab6 `nondeterministic`; `t4/reports/agent_c1_1.json`, `agent_c2r_2.json` rows.run_to_run.status = documented |
| Setup-C builds failing v1.1 | 1 (c1 iter 3, worst_pos) | `t4/reports/agent_c1_3.json` pass = false, rows_failed = [worst_pos] |
| Setup-C eligible builds | 4 | 7 − 2 − 1 (tab6 `eligible`: 1 + 2 + 1) |
| Setup-A builds compiled / compile failures / eligible | 6 / 1 / 6 | a1 3 + a2 3 compiled; a2 1 compile failure; all pass and deterministic |
| Orchestrator interventions | 4, all in setup C: c1 2 (neutral resume after a runtime-forced hand-back; deadline +55 min), c2 2 (resumes after 2 forced hand-backs); 0 human interventions | tab6 `interventions`; `results/phase1/FINDINGS.md:269,294,324,327` |
| Idle time inside budgets | c1 55 min, c2 2 min, others 0 | tab6 `idle_min` |
| The 41 h approval idle (Q4b, not part of the agent study) | 41 h, Nov 24 18:15 → Nov 26 11:38 ET: the session waited on a deletion approval for T10 with the device idle | `results/phase1/FINDINGS.md:97` |
| Best eligible per run (harness n=2, ms) | a1 10.101, c1 10.023, a2 10.060, c2 10.035 (partial), c2r 10.082 | tab6 `best_eligible_ms` |

## Eh share of C − B at 2048 / 4096 (final session T6)

Share of C's lead over B that the unfused-but-hoisted Eh also gets: (B − Eh) ÷ (B − C), from the `NUMBERS.md` rows "Eh − B" and "C − B" (T6, Nov 27, n=3).

| Length | B − Eh (ms) | B − C (ms) | Share |
|---|---|---|---|
| 768 | −0.110 | 0.285 | < 0 (Eh slower than B) |
| 2048 | 0.196 | 0.534 | **36.7% ("37%")** |
| 4096 | 0.480 | 0.738 | **65.0% ("65%")** |

The Q4 T2 session's values were 33% / 50% (`results/phase1/QUEUE_STATE.md`, Q4Q5 T2 row); the report cites the final session.

## H2.6 crossover (Nov 18)

Source: `results/phase1/error_budget/xla_B_E.csv`, rows `boundary=resid, bucket=all` (`rel_l2` vs fp32 golden, 7,200 decode positions, v1 corpus, capture builds).

| Number | Value | Derivation |
|---|---|---|
| Layers where B and E exceed XLA | L33–L36 only (B/XLA 1.135, 1.111, 1.088, 1.025; E/XLA 1.189, 1.162, 1.135, 1.066); below XLA at every other layer | rel_l2 ratio per layer |
| Peaks | XLA 0.0681 (L34), B 0.0758 (L33), E 0.0794 (L33) | max rel_l2 per build |
| Peak above XLA's peak ("11–17%") | B +11.3%, E +16.6% | 0.0758 ÷ 0.0681, 0.0794 ÷ 0.0681 |
| Layer 0 | B / XLA 0.70, E / XLA 0.69 | `NUMBERS.md` H2.6 row; `results/phase1/FINDINGS.md:628` |

## XLA's KL ratio 0.9991 in tab3

| Number | Value | Source / why |
|---|---|---|
| XLA row KL ratio | 0.9991 | `tab3_accuracy.csv` row `XLA` ← `reports_v11/xla_self.json` rows.logits_tf.kl_ratio |
| Why ≠ 1 | The tab3 XLA row scores the **capture** build (`traced_xla_trn2_229_s768_vcap`, run `xla_self`) against the **production** build (`traced_xla_trn2_229_s768_greedy`, run `xla_plain`), the logits-row baseline. The two builds differ from prefill on in 8 of 64 prompts (p48–p56, lengths 259–499: the 512 context-encoding bucket) and are bit-identical elsewhere. | `results/phase1/FINDINGS.md:518`; re-measured in Q7 T1 (`results/final/bucket_invariance.csv`, row `XLA_768` vs `XLAcap_768`) |
| Perplexity | identical (8.3933): perplexity passages prefill one token | `reports_v11/xla_self.json` rows.perplexity |
