"""Test full C → clang → LLVM IR → transformer pipeline.

Validates: full_compiler_v2.py (with weight_compiler_v2 backend)
Each test: C source → clang -O1 → LLVM IR → analytical weights → exact execution.

Note: GCD (srem-in-loop) has known precision drift with real FFN ROUND/RECIP
when multiple loop iterations compound. Tracked separately.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "lib")))
import sys, time, torch
sys.path.insert(0, '/workspace/autoresearch/lib')
from full_compiler_v2 import FullCompilerV2
from weight_compiler_v2 import make_registers

D = 8
results = []

def test(name, c_code, func, cases, nreg=128, unroll=15):
    compiler = FullCompilerV2(num_registers=nreg, max_unroll=unroll, d_model=D)
    t0 = time.time()
    model, ret = compiler.compile_c(c_code, func_name=func)
    layers = len(model.layers)
    dt = time.time() - t0
    print(f"\n{name} ({layers}L, {dt:.1f}s)")
    for inputs, expected in cases:
        vals = {i: v for i, v in enumerate(inputs)}
        regs = make_registers(D, nreg, vals)
        with torch.no_grad():
            got = model(regs)[0, ret, 0].item()
        ok = abs(got - expected) < 0.5
        results.append(ok)
        print(f"  {'✅' if ok else '❌'} {name}({inputs}) = {got:.1f} (expected {expected})")

# --- Acyclic: branching, select, multi-block ---

test("max", "int max(int a, int b) { return a > b ? a : b; }", "max",
     [([3,7], 7), ([10,5], 10), ([4,4], 4)])

test("clamp", "int clamp(int x, int lo, int hi) { if (x<lo) return lo; if (x>hi) return hi; return x; }", "clamp",
     [([5,0,10], 5), ([-3,0,10], 0), ([15,0,10], 10), ([0,0,10], 0)])

test("abs", "int my_abs(int x) { return x < 0 ? -x : x; }", "my_abs",
     [([5], 5), ([-5], 5), ([0], 0)])

test("manhattan", """
int manhattan(int x1, int y1, int x2, int y2) {
    int dx = x1-x2; int dy = y1-y2;
    if (dx<0) dx=-dx; if (dy<0) dy=-dy; return dx+dy;
}""", "manhattan", [([0,0,3,4], 7), ([1,2,4,6], 7)])

# --- Loops: PHI nodes, bounded unrolling ---

test("fib", """
int fib(int n) {
    int a = 0, b = 1;
    for (int i = 0; i < n; i++) { int t = a+b; a=b; b=t; }
    return a;
}""", "fib", [([1], 1), ([2], 1), ([5], 5), ([7], 13), ([10], 55)])

test("power", """
int power(int x, int n) {
    int r = 1; for (int i = 0; i < n; i++) r *= x; return r;
}""", "power", [([2,3], 8), ([3,2], 9), ([5,3], 125)])

test("sum_to_n", "int sum_to_n(int n) { int s=0; for (int i=1; i<=n; i++) s+=i; return s; }", "sum_to_n",
     [([1], 1), ([5], 15), ([10], 55)])

# --- Division/modulo: RECIP + ROUND + correction ---

test("sdiv", "int my_div(int a, int b) { return a / b; }", "my_div",
     [([12,4], 3), ([15,5], 3), ([7,2], 3), ([100,10], 10), ([-12,4], -3)])

test("srem", "int my_rem(int a, int b) { return a % b; }", "my_rem",
     [([10,3], 1), ([7,4], 3), ([12,6], 0), ([17,5], 2)])

test("collatz_step", """
int collatz_step(int n) {
    if (n%2==0) return n/2; else return 3*n+1;
}""", "collatz_step", [([2], 1), ([3], 10), ([4], 2), ([7], 22), ([16], 8), ([32], 16), ([64], 32)])

# --- Loops with division (known precision issue with multi-iteration srem) ---

test("gcd", """
int gcd(int x, int y) {
    while (y != 0) { int r = x % y; x = y; y = r; } return x;
}""", "gcd", [([12,8], 4), ([15,5], 5), ([17,13], 1), ([48,18], 6), ([100,7], 1), ([36,24], 12)])

# --- Summary ---
p = sum(results)
t = len(results)
print(f"\n{'='*50}")
print(f"TOTAL: {p}/{t} {'ALL PASS 🎯' if p == t else 'FAILURES ❌'}")
if p < t:
    for i, ok in enumerate(results):
        if not ok: print(f"  FAIL at test index {i}")
