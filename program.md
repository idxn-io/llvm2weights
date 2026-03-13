# Autoresearch Program

## Current Objective
Build and validate the 2D convex hull attention primitive — the core building block
for compiling programs to transformer weights.

## Fold 1 Roadmap
1. [ACTIVE] 2D attention head with convex hull KV cache
2. Weight compiler: LLVM IR instruction → attention pattern
3. Multi-head composition for full instruction dispatch
4. End-to-end: compile simple arithmetic program → transformer weights → verify execution

## Fold 2 Roadmap (after Fold 1 validates)
1. MPPPCA analysis of OLMoE router manifold
2. Identify N+1 expert slot via MCMC gap sampling
3. Splice compiled expert as expert #65
4. Verify deterministic routing through MoE gate

## Constraints
- All experiments must log results to /workspace/autoresearch/logs/
- Checkpoints saved to /workspace/autoresearch/checkpoints/
- No training — all weights are analytically compiled
- Validate against known-correct outputs (not loss metrics)
