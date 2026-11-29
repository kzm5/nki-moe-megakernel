## Session rules

- At session start, read in order: `docs/queues/Q7.md` (current queue, read-only; Q1+Q2 done: `docs/queues/Q1Q2.md`, Q3 done: `docs/queues/Q3.md`, Q4Q5 done: `docs/queues/Q4Q5.md`, Q6 done: `docs/queues/Q6.md`), `docs/RESEARCH_PLAN.md` (snapshot; master copy is the user's Claude doc, don't edit it here), `results/phase1/QUEUE_STATE.md`, `results/phase1/FINDINGS.md`, `results/phase1/DAILY.md`, `results/phase0/RESUME.md`, `results/phase1/ledger.jsonl`.
- Use `~/venv-neuron-229` (SDK 2.29) with nkilib fork branch `2.29_release`.
- Run only one compile or device job at a time. Host RAM peaks around 121 GiB of 124; there is a 64 GB swapfile.
- `--seq-len` must be a multiple of 256 at LNC=2.
- Record every run, including failures, in the ledger (`~/runs/ledger.jsonl`, copied to `results/phase1/ledger.jsonl`) and in `results/phase1/FINDINGS.md`. Label every claim Measured or Hypothesis.
- Commit and push to remote `mine` after each task.
- Don't edit kernel files without the user's approval.
- The Capacity Block ends 2026-12-01 06:30 ET and terminates the instance. Everything must be pushed before then.
- `docs/RESEARCH_PLAN.md` mirrors the user's master plan doc and is committed by the user's planning assistant: never edit, regenerate or delete it. Record any discrepancy between it and the results in `results/phase1/FINDINGS.md`.
- Before every push, run `git pull --no-rebase mine phase0/trn2-setup` so pushes from both sides stay fast-forward (merge commits are fine; a rebase cannot rewrite the read-only validator files).

## NKI Kernel Development

When fixing NKI kernels, never remove existing optimizations (e.g., SBUF hoisting, DMA optimizations) unless explicitly asked. Fixes must preserve performance characteristics.

## General Rules
Do not modify files the user hasn't asked you to modify. If integration work requires changes to adjacent files, ask first before editing.

Do not read files in this repo for context unless the user references them. Some of them may be deprecated. 
You can reliably read the library files for context:
1. NxDI: /opt/aws_neuronx_venv_pytorch_2_9_nxd_inference/lib/python3.12/site-packages/neuronx_distributed_inference/
2. NKI Library: /opt/aws_neuronx_venv_pytorch_2_9_nxd_inference/lib/python3.12/site-packages/nkilib/

## Neuron Compiler

When exploring compiler flags or CLI options, do not assume a flag is invalid just because it doesn't appear in --help output. Ask the user before removing flags. Avoid long rabbit holes of bash exploration for internal binaries.

## NKI Kernel Development
For MoE kernels on trn2: bucket sizes must be 128-aligned, expert/tensor dimensions are intentionally hardcoded (pad inputs in the forward pass, not in the kernel), and always verify TP=4 shape assumptions before editing.

## Code Style
Applies to all code written in this repo. Default Claude verbosity is wrong here — write less, write tighter.

- **Comments are concise and focused.** One short line. Describe what's non-obvious about the code, not what the code already says through its identifiers.
- **No long rationales in code.** Don't leave paragraphs explaining "I tried X but it regressed by Yus because the scheduler...". Past A/B tests, profiling deltas, and investigation history belong in PR descriptions, commit messages, or design docs — not in the source file. Future readers need to know what the code does, not how it was arrived at.
- **No task-specific or plan-specific references in code.** Don't write "Phase 1", "the live path", "added for the qwen3 spec branch", "ROOT CAUSED in <commit>", "this fixes the bug from issue #123", "TODO from yesterday's review". They make no sense out of context and rot fast.
- **Docstrings are brief and structured.** Match the surrounding file's existing docstring sections (e.g. `Computes:`, `Tiled computation:`, `Returns:`, `Note:` in nkilib-derived files). For optional kwargs that select alternative code paths, list them as a short precedence block, not multi-paragraph "Optional X:" sub-sections.
- **No commentary about the change itself.** Don't write "NEW: this kwarg was added for...", "MODIFIED to handle...", "this used to be Y but is now Z." The diff shows what changed; the code shows the current state.
- **Module-level constants** (env flags, dimension defaults, dtype maps) live together at the top of the module, not wedged between import groups or buried near first use.
- **Don't make drive-by edits.** When fixing or adding something, change only what the task requires. Dropped `align=` kwargs, swapped dim references in unrelated branches, reformatted unrelated functions — all show up as suspect in review and waste reviewer time.
- **Additive when extending vendored code.** Files under `nki_kernels/` are vendored from upstream `nkilib/` (see `nki_kernels/_vendor_meta.md`). When extending them with new functionality, the upstream behavior must remain reachable (typically env-gated off by default), and the diff against upstream should read as "imports + additive code + tighter comments."

When asked to "clean up", these are the rules to apply.

## Hardware Constraints
- Target hardware is Trainium2 (trn2.3xlarge, NeuronCore-v3).
- Kernels must work with LNC=2 sharding and respect `shared_hbm` requirements.

## Multi-Layer Fused TKG Megakernel
Ongoing effort: extend the single-layer Qwen3 MoE TKG kernel (`megakernels/qwen3_moe/transformer_qwen.py`) into a multi-layer megakernel that runs all decoder layers in one NKI invocation, with SBUF-resident residual across layer boundaries and in-place KV cache updates. Requires moving pre-attention RMSNorm (`input_layernorm`) inside the kernel, modifying v13bc attention to write KV in-place, and overriding `NeuronQwen3MoeModelV2.forward` to bypass NxDI's per-layer loop. Reference template: `nkilib/experimental/transformer/transformer_tkg.py`.

## Repo Layout
- `megakernels/<model>/` — per-model megakernel + NxDI integration. Each model folder contains `<model>.py` (XLA baseline subclass), `<model>_with_megakernel.py` (NKI-enabled subclass, used when `--enable-nki`), `transformer_<model>.py` (the multilayer megakernel itself), and any model-specific NKI subkernels.
- `nki_kernels/{attention,moe,norm}/` — shared NKI primitives reused across models (vendored from nkilib for op-name uniqueness — see `nki_kernels/_vendor_meta.md`).
- `tests/<model>/` — per-model unit tests for kernels.
- `main.py` — CLI / benchmark entrypoint. Model registry in `_MODEL_REGISTRY` maps `--model` to the per-model module triple.