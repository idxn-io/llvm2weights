import sys, time
sys.path.insert(0, '/workspace/autoresearch/lib')
import torch
from full_compiler_v2 import FullCompilerV2
from weight_compiler import make_registers

results = []
D_MODEL = 8

def test_c(name, c_code, func_name, cases, num_registers=128, max_unroll=15):
    t0 = time.time()
    compiler = FullCompilerV2(num_registers=num_registers, max_unroll=max_unroll, d_model=D_MODEL)
    model, ret_reg = compiler.compile_c(c_code, func_name=func_name)
    n_layers = len(model.layers)
    dt = time.time() - t0
    print(f"  Compiled: {n_layers}L in {dt:.1f}s")
    for inputs, expected in cases:
        # inputs is a list, positional → register index
        values = {i: v for i, v in enumerate(inputs)}
        regs = make_registers(D_MODEL, num_registers, values)
        with torch.no_grad():
            out = model(regs)
        got = out[0, ret_reg, 0].item()
        ok = abs(got - expected) < 0.5
        status = "✅" if ok else "❌"
        results.append((name, inputs, expected, got, ok))
        print(f"  {status} {name}({inputs}) = {got:.1f} (expected {expected})")

print("=" * 60)
print("FULL REGRESSION — fast SDIV/SREM compiler")
print("=" * 60)

print("\n--- C: fib ---")
test_c("fib", """
int fib(int n) {
    int a = 0, b = 1;
    for (int i = 0; i < n; i++) { int t = a+b; a=b; b=t; }
    return a;
}""", "fib", [
    ([1], 1), ([2], 1), ([5], 5), ([7], 13), ([10], 55)
])

print("\n--- C: power ---")
test_c("power", """
int power(int x, int n) {
    int r = 1; for (int i = 0; i < n; i++) r *= x; return r;
}""", "power", [
    ([2, 3], 8), ([3, 2], 9), ([5, 3], 125), ([2, 10], 1024)
])

print("\n--- C: gcd ---")
test_c("gcd", """
int gcd(int x, int y) {
    while (y != 0) { int r = x % y; x = y; y = r; } return x;
}""", "gcd", [
    ([12, 8], 4), ([15, 5], 5), ([17, 13], 1), ([48, 18], 6)
])

print("\n--- C: max ---")
test_c("max", "int max(int a, int b) { return a > b ? a : b; }", "max", [
    ([3, 7], 7), ([10, 5], 10), ([4, 4], 4)
])

print("\n--- C: clamp ---")
test_c("clamp", "int clamp(int x, int lo, int hi) { if (x<lo) return lo; if (x>hi) return hi; return x; }", "clamp", [
    ([5, 0, 10], 5), ([-3, 0, 10], 0), ([15, 0, 10], 10), ([0, 0, 10], 0)
])

print("\n--- C: abs ---")
test_c("abs", "int my_abs(int x) { return x < 0 ? -x : x; }", "my_abs", [
    ([5], 5), ([-5], 5), ([0], 0)
])

print("\n--- C: manhattan ---")
test_c("manhattan", """
int manhattan(int x1, int y1, int x2, int y2) {
    int dx = x1-x2; int dy = y1-y2;
    if (dx<0) dx=-dx; if (dy<0) dy=-dy; return dx+dy;
}""", "manhattan", [
    ([0, 0, 3, 4], 7), ([1, 2, 4, 6], 7)
])

print("\n--- C: collatz_step ---")
test_c("collatz_step", """
int collatz_step(int n) {
    if (n%2==0) return n/2; else return 3*n+1;
}""", "collatz_step", [
    ([2], 1), ([3], 10), ([4], 2), ([7], 22), ([16], 8)
])

print("\n--- C: sum_to_n ---")
test_c("sum_to_n", "int sum_to_n(int n) { int s=0; for (int i=1; i<=n; i++) s+=i; return s; }", "sum_to_n", [
    ([1], 1), ([5], 15), ([10], 55), ([20], 210)
])

print("\n--- C: sdiv ---")
test_c("sdiv", "int my_div(int a, int b) { return a / b; }", "my_div", [
    ([12, 4], 3), ([15, 5], 3), ([7, 2], 3), ([100, 10], 10),
    ([-12, 4], -3), ([12, -4], -3)
])

print("\n--- C: srem ---")
test_c("srem", "int my_rem(int a, int b) { return a % b; }", "my_rem", [
    ([10, 3], 1), ([7, 4], 3), ([12, 6], 0), ([17, 5], 2)
])

print("\n" + "=" * 60)
passed = sum(1 for r in results if r[4])
total = len(results)
print(f"TOTAL: {passed}/{total} {'ALL PASS 🎯' if passed == total else 'FAILURES ❌'}")
for r in results:
    if not r[4]:
        print(f"  FAIL: {r[0]}({r[1]}) = {r[3]:.4f} (expected {r[2]})")
print("=" * 60)
