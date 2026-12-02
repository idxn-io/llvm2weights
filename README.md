# llvm2weights — Analytical Weight Compiler for Transformers

**Translate freestanding C programs into exact PyTorch transformer weights — no training, no gradient descent.**

*Paper:* [`paper/main.pdf`](paper/main.pdf) · *Sequel (26.4B Looped MoE Cartridges & SYSCALL ABI):* [`idxn-io/executable-kv-cartridges`](https://github.com/idxn-io/executable-kv-cartridges) · *Contact:* `hello@idxn.io`

---

## Overview

Given a freestanding C function, `llvm2weights` invokes Clang to emit LLVM IR and analytically constructs the attention and ReLU FFN weight matrices of a transformer that executes the program exactly:

- **Zero training:** All weights are computed algebraically from the SSA control-flow graph — no dataset, no loss function, no optimization loop.
- **Exact PWL arithmetic in $O(1)$ layers:** Multiplication via difference-of-squares ReLU piecewise-linear ($x^2$, default `PWL_N = 128`, `512` hidden units) networks; signed division (`sdiv`, 29 layers) and remainder (`srem`, 28 layers) via PWL reciprocal (`M = 288`, `580` hidden units) with algebraic rounding correction.
- **Scalar integer control flow (no pointers/heap):** Lowers 13 core LLVM IR integer/comparison/bitwise/shift opcodes (`add`, `sub`, `mul`, `sdiv`, `srem`, `icmp`, `select`, `and`, `or`, `xor`, `shl`, `lshr`, `ashr`), 3 type casts (`sext`, `zext`, `trunc`), 3 scalar intrinsics (`abs`, `smax`, `smin`), conditional branches, bounded loops, PHI nodes, and nested loops onto 12 register-machine VM opcodes (11 analytical ReLU FFN opcodes + `NOP`). Validated across 82/82 tests: 37 isolated primitive-weight tests + 45 end-to-end C test cases across 11 functions (including Fibonacci, exponentiation, GCD, and Collatz steps).

> **Looking for execution inside a frozen pretrained LLM?** See our follow-up repository, **[`idxn-io/executable-kv-cartridges`](https://github.com/idxn-io/executable-kv-cartridges)**, which grafts a verified freestanding C → LLVM IR → `.ikv` cartridge console and capability-mediated `SYSCALL` / NoPE-DMA ABI directly onto a frozen **26.4B looped MoE transformer** (`thinkingmachines/TML-d24-varloop-research`) with `0.00e+00` prose logit drift.

---

## Structure

```text
lib/
  compiled_primitives.py    # Analytical FFN weights for all 11 active VM opcodes (+ NOP = 12 VM opcodes)
  weight_compiler_v2.py     # Instruction layer: attention read + FFN compute + residual write
  full_compiler_v2.py       # C -> clang -> LLVM IR (13 core IR ops + casts/intrinsics/CFG) -> weights
  hull_attention.py         # Parabolic attention for positional reads
  archive/                  # Earlier compiler iterations (kept for reference)
tests/
  test_primitives.py        # 37/37 tests: all 11 active VM opcodes as real FFN weight matrices
  test_compiler.py          # 45/45 tests across 11 C functions: full C -> transformer pipeline
paper/
  main.tex                  # March 2026 technical paper source (synced with v2 code)
  main.pdf                  # Compiled PDF
scratch/                    # Historical development scripts
```

## Quick Start

Requires Python 3.10+, PyTorch, and `clang` (tested with Clang 14–19).

```bash
pip install -r requirements.txt

python3 tests/test_primitives.py   # ~2s, validates all FFN opcode weight matrices
python3 tests/test_compiler.py     # ~5s, validates full C -> LLVM IR -> transformer pipeline
```

## Citation

```bibtex
@techreport{mccabe2026llvm2weights,
  title       = {Analytical Compilation of Programs into Transformer Weights},
  author      = {McCabe, Shayne},
  institution = {Index[n] Corporation},
  year        = {2026},
  month       = mar,
  note        = {Open-source code at https://github.com/idxn-io/llvm2weights}
}
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
