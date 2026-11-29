# Daily notes (≤15 lines each)

## 2026-11-17 (Tue, written 21:30 ET)
- Done: T1 XLA bit-identical to Phase 0 refs 24/24; corpus 64 prompts + 16×512 ppl (T3); validator built, golden computed, **frozen 14:06 ET** with hook (T2); XLA error budget, all buckets (T4).
- Done: T5 **Gate 1 met** — XLA passes vs itself (bit-identical across processes); m1 fails (worst_pos), m2 fails (all rows), m4 fails (router); control m3 passes.
- Done: frozen validator on B and C — **C (megakernel) passes**; **B (lib MoE) fails worst_pos on one position** (p60@69, KL 0.23 vs XLA 0.0098, same top-1, router flips at near-tie). Candidate fix (top-1 condition) in FINDINGS; spec not changed — your call.
- Done: T11(a) optimizer skill found both planted flaws (sim bit-identical; device check pending); 5 verified skill errors. T10 trn3 script drafted.
- Findings: capture build ≠ production XLA at the 512 prefill bucket (8/64 prompts) → logits rows use production XLA as baseline; m1's chunked-einsum fault took 2.4 h to compile.
- In progress: T6 config E first compile + validator run (started 21:15 ET).
- Blockers: GitHub issues disabled on kzm5/nki-moe-megakernel (enabling was denied to me) → status lines in `results/phase1/STATUS.md`.
- Decisions by rule: none (no m1/m2/m4 passed; m3 passed).

## 2026-11-18 (Wed, 08:00 ET)
- Done: T6 **config E built** (new files `attn_e_nki.py`, `qwen_attn_e.py`; first compile OK, ~1 h of the 10 h box). T7: E passes op-boundary (median ρ 0.93/0.93/0.94) and router (−1.27 pp); fails worst_pos on 1 same-top-1 position (p17@41), same pattern as B.
- Done: E's attention matches XLA's accuracy (L0 rel-L2 0.0026 vs 0.0028); E capture build bit-identical to its production build.
- Done: T8 seq 768, n=5 interleaved: **B 10.49 ± 0.08, C 10.29 ± 0.02, E 12.14 ± 0.01 ms** (p50 TKG). E is 1.65 ms *slower* than B (≈ config D's 12.08); fusion E→C = 1.85 ms ≫ 2× pooled std (0.03).
- In progress: T8 2048 (round 1: B 10.89, C 10.32, E 12.34), then 4096 (~6 h); then T9 profile of E, T11(b).
- Decision taken: E's timings are reported although E fails worst_pos as frozen (B fails the same way); labelled conditional. Decision rule at 768 points to "fusion share is real → Phase 4 sweep back in scope", pending 2048; caveat: E pays 48 NKI call boundaries/step and uses B's −O1 flags (C −O3) — T9 profile will split device vs host.
- Blockers: none. Waiting on you: worst_pos spec decision (FINDINGS "Gate 1", candidate 1); GitHub issues disabled.
- 10:40 ET addendum — T8 2048 (n=3): B 10.96 ± 0.07, C 10.37 ± 0.10, E 12.33 ± 0.07. ~~Decision rule applied: fusion share ≈1.9 ms; Phase 4 sweep back in scope.~~ **Corrected (Kevin): C − E is not fusion's share (E lands near config D, not B); fusion's net gain is C vs B = 0.20 / 0.59 ms; sweep NOT in scope.**
- 23:10 ET — T9 done (E's +1.8 ms is device time); T11 done (both skills give right numbers, several verified wrong instructions; optimized kernel bf16 bit-identical on device). **T8b: null NKI call per layer costs 0.17 ms/step (≈3.5 µs/call) = 10% of E's +1.69 ms → not the mechanism; C's flags change nothing (−0.04 ms).** H2.6 done: NKI builds start 30% more accurate at L0, converge by L47; all damp after L33–34.
- 17:35 ET — T8 done (4096: B 11.12, C 10.40, E 12.56 ms; C vs B 0.20/0.59/0.72 ms at 768/2048/4096). Rescore: under v1.1 **B, C, E pass**, Gate 1 still met (m1/m2/m4 caught, m3 passes). Found that `*.json` is gitignored — 17 Phase 1 JSONs had never been pushed; force-added (4d83e8d). Deleted the 6 approved builds (9.8 GB). Now: T9 profile E, then T8b.
- 14:10 ET — Kevin's decisions applied: spec v1.1 (worst_pos needs a top-1 change) written and re-frozen with v1.0 kept; rescoring all builds under both after T8 4096; T8b (null NKI kernel per layer; E with C's flags) queued after T9.

## 2026-11-20 (Fri, 05:25 ET) — Q3 day 1
- Done: T1 skill fixes (`2af2cf5`). T2: fp32 router logits + top-k are already in B, C and XLA; bf16 CPU emulation vs bf16 logits: KL −21.6%, strict flips −2.98 pp, tie-tolerant flips +1.36 pp → **T2.2 skipped by rule** (would be a no-op).
- Done: T3.1 attribution E vs C (C re-profiled): ~20 of E's +38.6 µs/layer is the per-call mask/RoPE build (software-DGE DMAs stall the attention block and the QKV weight load). T3.2 Eh (built once per step): passes v1.1, bit-identical to E; **10.707 vs E 12.255 / C 10.373 / B 10.579 ms (n=5) → 82% of E − C recovered**, still +0.335 ms vs C (> 2σ), ≈ B.
- Done: SUMMARY_Q3_mid.md (T1–T3) — two days before the checkpoint.
- Done: T4 harness sanity on the unmodified megakernel (PASS, 10.311 ms); **A1 (setup A): 3 iterations, all pass, best 10.101 ms (harness n=2), first improvement after 2 h 20 min, 0 interventions.** C1 (setup C) running 10:21–16:21 UTC.
- Kevin's decisions applied: disk 678 GB (JSONs kept); C pre-sharded (59 GB); swappiness 10 (Kevin); `MK_LOAD_PRESHARDED=1` hook bit-identical 64/64 + 16/16, load 149 s vs 806 s sharding on load (2,049 s before swappiness 10; Eh's cold load 2,537 s).
- Next: C1 → decide on A2/C2 → final interleaved bench of the best variant vs C and B (n=5).
- Blockers: none.

## 2026-11-23 (Mon, 16:10 ET) — Q3 resumed and done
- Resumed Nov 22 17:30 ET after the credit outage (no work Nov 21–22). C2 partial kept as a record (2 iters, both pass v1.1, deterministic, best 10.035 ms); restarted as **C2r**: 2 iters, best eligible 10.082 ms, iter 2 (9.859) non-deterministic → not eligible; 0 interventions.
- **Final bench (V = C1 iter 2, all-gather + local sum; cross-process bit-identical): V 10.050 / 10.064 / 10.139 ms, C 10.224 / 10.323 / 10.401, B 10.500 / 10.893 / 11.089 at 768 / 2048 / 4096. V − C −1.7 / −2.5 / −2.5%; V gain over B 4.28 / 7.61 / 8.57% → Gate 4 (5%) not met at 768;** met at 2048/4096 on builds the 768-only validator cannot score.
- Agent study: every run (A1, C1, A2, C2, C2r) beat C within 6 h; best eligible results within harness noise of each other (10.02–10.10). Setup C tried the riskier all-gather rewrite (2 of 3 implementations non-deterministic); setup A made only bit-exact changes.
- Done: `SUMMARY_Q3.md`; 51 GB of superseded agent builds and their scoring dirs deleted (approved); free disk 71 GB.
- Waiting on you: Gate 4's sequence length (V clears 5% only at 2048/4096); whether to merge V (`35309c3`, branch `q3/t4-c1`).
- Blockers: none.

## 2026-11-24 (Tue, 06:50 ET) — Q4 day 1
- Done: **T1** V + trace-time asserts merged (`a62b8af`, gated `MK_AGENT_VARIANT=1`). NEFFs not byte-identical (every graph recompiled, HLO hashes changed); fallback met: outputs bit-identical to `35309c3`'s build 64/64 (7,264 positions, 16/16 ppl).
- Done: **T3** V bit-identical across 5 separate processes (3 new captures, each = captures 1 and 2). V eligible.
- Done: **T5** H2.4. Emulated bf16-per-add all-reduce +43% KL vs fp32 sum; on device C and V bit-identical on 62/64 prompts (KL −0.2%) → Hypothesis: trn2's bf16 all-reduce does not round per add; all-reduce precision is not a lever here.
- Done: **T4 at 2048** — XLA (compiled), B, C, V all pass frozen v1.1 at `--seq-len 2048` (positions < 768 only; corpus limit). C and V rows identical.
- Interim **T2 at 2048 (n=3):** B 10.991, C 10.392, V 10.145, Eh 10.792 ms. Eh − C +0.399 (> 2σ 0.331), Eh − B −0.199 (< 2σ 0.341; all 3 rounds negative). At 768 Eh − C was +0.335, Eh − B +0.128. Round 1 high for all configs (+0.23–0.34 ms; session effect after T4), so within-round deltas are also reported.
- In progress: T2 at 4096 (12 runs, ~7 h). Then Q4 wrap-up; Q5 T6 starts after (well before Thu 12:00).
- Tooling: chain's bit-identity check exited 1 on a passing T3 result (float `sys.exit`); fixed, ~1 min lost.
- Waiting on you: T4 at 4096 needs ~19 GB; free disk is 22 GB. Run it only with a deletion — I'll send a `du` list if you want it.
- Blockers: none. trn3 day shelved (noted).

## 2026-11-26 (Thu, 11:50 ET) — Q4b (no note Nov 25: session idle)
- Done Nov 24: Q4 (T1–T5, T4 at 2048); Q4b T9 supplementary long-context validation — XLA, B, C, V pass the v1.1 rows at 2048 on 16 prompts of 1,400–1,895 tokens; C = V bit-identical on 16/16 prompts.
- Done Nov 24: T11 package (`scripts/reproduce/`, `docs/REPRODUCE.md`); proof bench B@768 10.701 ms vs ledger 10.524 ± 0.088 (+0.18 ms, n=1).
- Idle Nov 24 18:15 → Nov 26 11:38: waiting on the deletion question with the device idle (T11 validate proof could have run meanwhile; it did not).
- Done today: approved deletions (52.3 GB, all Tier 2 checks passed; free 67 GB).
- In progress: T10 8192 compiles B, C, V → bench n=3 (box to ~21:45 ET). Then T11 validate proof; T4 at 4096 only if it fits before Fri 12:00; Q5 T6 by Fri 12:00.
- Blockers: none.

## 2026-11-27 (Fri, 07:00 ET) — Q4b done, Q5 T6 running
- Done: **T10 8192** — B 11.398, V 10.313 ms (n=2; V − B −9.5%): the lead keeps growing with context, more slowly (7.7 / 8.2 / 9.5% at 2048 / 4096 / 8192). C compiles but hangs at runtime at 8192 (one attempt); the hang wedged the device (HBM init failures) until a Neuron driver reload. Eh not attempted (box).
- Done: **T11** reproducibility package; proof from clean worktrees — `validate` B@768 PASS and bit-identical 64/64 to the original capture; `bench` 10.701 vs ledger 10.524 ± 0.088 ms. Two script bugs found by the proof, fixed.
- Done: **T4 at 4096** — XLA, B, C, V pass v1.1 (positions < 768).
- In progress: **T6** final session (started 00:55 ET): 768 round 4 of 5; interim 768 p50 A ~15.10, B ~10.51, C ~10.24, E ~12.17, Eh ~10.62, V ~10.04 ms. Expected done ~Sat 01:00 ET, then T7 (script ready) and T8.
- Disk 14 GB free (T6 adds logs only). Blockers: none.

## 2026-11-28 (Sat, 03:40 ET) — Q5 done, results frozen
- Done: T6 final session (54/54): 768 A 15.116, B 10.522, C 10.238, E 12.183, Eh 10.632, V 10.052 ms → **Gate 4 not met at 768 (V − B 4.47%)**; 2048 / 4096 V gain 6.67 / 9.22%; 8192 (T10) 9.52%.
- Done: T7 (`results/final/TABLES.md`, 3 figures + 6 tables with CSVs) and T8 (`SUMMARY_FINAL.md`, `NUMBERS.md` with 82 sourced numbers, RESUME, transcripts).
- Plan discrepancies recorded in FINDINGS (fusion is worth −0.26 to −0.40 ms at every length, contrary to the Phase 0 headline; C − B at 2048 is 4.89%, not 5.23%).
- Device idle; tree clean; everything pushed. Ready for the final AMI.

## 2026-11-29 (Sun, 10:15 ET) — Q6 done
- Done: **T1** V vs C at 2048 replicated: V − C −0.250 ms (2σ 0.056, n=5, every round negative); B 10.935, C 10.363, V 10.113 ms. Took 8.6 h (runs ~35 min each), not ~3 h.
- Done: **T2** v1.1 at 8192 (positions < 768): XLA, B PASS (bit-identical to their 4096 builds); **V FAIL** on `worst_pos` (2 gross positions). V's outputs change with bucket length at every length (2048 vs 4096 differ at 98% of positions too).
- Done: **T3** C 8192 retried once: the hang reproduces (collectives op 63 on 3/4 ranks, bucket `_tp0_bk6`); device recovered by driver reload; B@768 check OK.
- Cleanup (pre-approved): `/tmp` compile dirs + mutant raw outputs, 31 GB. Side effect: deleting `/tmp/nxd_model` made T1's runs exit 1 after their reports were written (timing unaffected).
- Device idle; tree clean; everything pushed. Ready for the final AMI.

## 2026-11-29 (Sun, 15:30 ET) — Q7 done (CPU only)
- Done: **T1** bucket invariance from existing captures: XLA and B bit-identical across 2048/4096/8192 (their 768 builds differ only past position 512, where the bucket is 768 vs 1024); C and V differ at 96–98% of positions between any two lengths and drift identically → the length dependence is the shared attention kernel, not V's collectives. C vs V at 4096 differ on 2/64 prompts (not bit-identical, as SUPPLEMENT had said).
- Done: **T2** SUPPLEMENT fixed + "Corrections to frozen files" table; **T3** `results/final/NUMBERS_SUPP.md`.
- Device idle (no device jobs in Q7); tree clean; everything pushed. Ready for the final AMI.
