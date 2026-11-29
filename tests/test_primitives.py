"""Test compiled FFN primitives — every opcode as real weight matrices.

Validates: compiled_primitives.py + weight_compiler_v2.py
Each opcode is W1/b1/W2/b2 → matmul + ReLU + matmul. No Python control flow.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "lib")))
import sys, torch
sys.path.insert(0, '/workspace/autoresearch/lib')
from weight_compiler_v2 import compile_program, make_registers, \
    ADD, MUL, SUB, MOV, CONST, NEG, ABS, CMPL, CMPE, RECIP, ROUND, NOP

D = 8
N = 16

def run(program, inputs, ret_reg=2):
    model = compile_program(program, num_registers=N, d_model=D)
    regs = make_registers(D, N, inputs)
    with torch.no_grad():
        out = model(regs)
    return out[0, ret_reg, 0].item()

def check(label, got, expected, tol=0.01):
    ok = abs(got - expected) < tol
    print(f"  {'✅' if ok else '❌'} {label}: {got:.4f} (expected {expected})")
    return ok

passed = total = 0

print("=== ADD ===")
for a, b, exp in [(3, 5, 8), (-4, 7, 3), (0, 0, 0), (-3, -6, -9)]:
    total += 1; passed += check(f"{a}+{b}", run([(ADD, 0, 1, 2)], {0: a, 1: b}), exp)

print("=== SUB ===")
for a, b, exp in [(10, 3, 7), (3, 10, -7), (0, 0, 0)]:
    total += 1; passed += check(f"{a}-{b}", run([(SUB, 0, 1, 2)], {0: a, 1: b}), exp)

print("=== MUL ===")
for a, b, exp in [(3, 5, 15), (17, 23, 391), (0, 99, 0), (-4, 5, -20)]:
    total += 1; passed += check(f"{a}*{b}", run([(MUL, 0, 1, 2)], {0: a, 1: b}), exp)

print("=== NEG ===")
for a, exp in [(5, -5), (-3, 3), (0, 0)]:
    total += 1; passed += check(f"neg({a})", run([(NEG, 0, 0, 2)], {0: a}), exp)

print("=== ABS ===")
for a, exp in [(5, 5), (-5, 5), (0, 0)]:
    total += 1; passed += check(f"|{a}|", run([(ABS, 0, 0, 2)], {0: a}), exp)

print("=== MOV ===")
for a, exp in [(42, 42), (-7, -7)]:
    total += 1; passed += check(f"mov({a})", run([(MOV, 0, 0, 2)], {0: a}), exp)

print("=== CONST ===")
for val in [42, -7, 0]:
    total += 1; passed += check(f"const({val})", run([(CONST, 0, 0, 2, val)], {}), val)

print("=== CMPL (a < b) ===")
for a, b, exp in [(3, 7, 1), (7, 3, 0), (5, 5, 0)]:
    total += 1; passed += check(f"{a}<{b}", run([(CMPL, 0, 1, 2)], {0: a, 1: b}), exp)

print("=== CMPE (a == b) ===")
for a, b, exp in [(5, 5, 1), (5, 6, 0), (0, 0, 1)]:
    total += 1; passed += check(f"{a}=={b}", run([(CMPE, 0, 1, 2)], {0: a, 1: b}), exp)

print("=== ROUND ===")
for a, exp in [(3.7, 4), (3.2, 3), (-2.6, -3), (0.5, 0)]:
    total += 1; passed += check(f"round({a})", run([(ROUND, 0, 0, 2)], {0: a}), exp)

print("=== RECIP ===")
for a, exp in [(2, 0.5), (4, 0.25), (5, 0.2), (10, 0.1)]:
    total += 1; passed += check(f"1/{a}", run([(RECIP, 0, 0, 2)], {0: a}), exp, tol=0.02)

print("=== MULTI-INSTRUCTION (b²-4ac) ===")
# r3=a*a, r4=b*c, r5=4, r6=r5*r4, r7=r3-r6  → discriminant
prog = [
    (MUL,   1, 1, 3),       # r3 = b²
    (MUL,   0, 2, 4),       # r4 = a*c
    (CONST, 0, 0, 5, 4.0),  # r5 = 4
    (MUL,   5, 4, 6),       # r6 = 4ac
    (SUB,   3, 6, 7),       # r7 = b²-4ac
]
# a=1, b=7, c=6 → 49-24=25
total += 1; passed += check("b²-4ac (1,7,6)", run(prog, {0: 1, 1: 7, 2: 6}, ret_reg=7), 25)

print(f"\n{'='*40}")
print(f"TOTAL: {passed}/{total} {'ALL PASS 🎯' if passed == total else 'FAILURES ❌'}")
