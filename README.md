# llvm2weights — Analytical Weight Compiler for Transformers

## Structure

```
lib/                        # Canonical source
  compiled_primitives.py    # FFN weight matrices for all 12 opcodes (matmul+ReLU only)
  weight_compiler_v2.py     # Instruction layer: attention read + FFN compute + residual write
  full_compiler_v2.py       # C → clang → LLVM IR → transformer weights
  hull_attention.py         # Parabolic attention for positional reads
  archive/                  # Superseded versions (kept for history)

tests/
  test_primitives.py        # 37 tests: every opcode as real weight matrices
  test_compiler.py          # 38 tests: full C → transformer pipeline

scratch/                    # Development scripts (not part of the build)
paper/                      # LaTeX paper
logs/                       # Experiment logs
```

## Quick Start

```bash
python tests/test_primitives.py   # ~2s, validates all FFN opcodes
python tests/test_compiler.py     # ~5s, validates C → transformer pipeline (needs clang-14)
```

## Known Issues

- **GCD with 3+ srem iterations:** ROUND had a bias bug (adj=1.0 created dead zones near half-integers).
  drift across loop iterations. Single-iteration srem (sdiv, collatz_step) is exact.
  Multi-iteration (gcd with large inputs) drifts. Fix: higher PWL resolution or
  error-correcting ROUND.

