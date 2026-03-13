"""Quick test of FullCompilerV2 — skip GCD (slow)."""
import sys, json, torch
from datetime import datetime
sys.path.insert(0, '/workspace/autoresearch/lib')
from full_compiler_v2 import FullCompilerV2
from weight_compiler import make_registers

def run_test(name, model, ret_reg, inputs, expected, num_registers=48, d_model=8):
    values = {i: v for i, v in enumerate(inputs)}
    regs = make_registers(d_model, num_registers, values)
    with torch.no_grad():
        out = model(regs)
    result = out[0, ret_reg, 0].item()
    passed = abs(result - expected) < 0.5
    status = "PASS" if passed else f"FAIL (got {result:.2f}, expected {expected})"
    print(f"  {name}: {status}")
    return passed

results = {}
tp, tt = 0, 0

print("=" * 60)
print("QUICK TEST — FullCompilerV2")
print("=" * 60)

# 1. Fib
print("\n--- fib ---")
fib_ir = """
define i32 @fib(i32 %n) {
entry:
  %cmp = icmp eq i32 %n, 0
  br i1 %cmp, label %done, label %loop
loop:
  %a = phi i32 [ 0, %entry ], [ %b, %loop ]
  %b = phi i32 [ 1, %entry ], [ %temp, %loop ]
  %i = phi i32 [ 1, %entry ], [ %next_i, %loop ]
  %temp = add i32 %a, %b
  %next_i = add i32 %i, 1
  %cont = icmp slt i32 %next_i, %n
  br i1 %cont, label %loop, label %done
done:
  %result = phi i32 [ 0, %entry ], [ %b, %loop ]
  ret i32 %result
}"""
c = FullCompilerV2()
model, ret = c.compile(fib_ir)
p, t = 0, 0
for inp, exp in [([0], 0), ([1], 1), ([2], 1), ([5], 5), ([8], 21), ([10], 55)]:
    if run_test(f"fib({inp})", model, ret, inp, exp): p += 1
    t += 1
results["fib"] = {"pass": p == t, "correct": p, "total": t}
tp += p; tt += t

# 2. Numbered SSA
print("\n--- numbered SSA ---")
c = FullCompilerV2()
model, ret = c.compile("""
define i32 @add3(i32 %0, i32 %1, i32 %2) {
  %4 = add i32 %0, %1
  %5 = add i32 %4, %2
  ret i32 %5
}""")
p, t = 0, 0
for inp, exp in [([1, 2, 3], 6), ([10, 20, 30], 60)]:
    if run_test(f"add3({inp})", model, ret, inp, exp): p += 1
    t += 1
results["numbered_ssa"] = {"pass": p == t, "correct": p, "total": t}
tp += p; tt += t

# 3. @llvm.abs.i32
print("\n--- intrinsic abs ---")
c = FullCompilerV2()
model, ret = c.compile("""
define i32 @myabs(i32 %0) {
  %2 = call i32 @llvm.abs.i32(i32 %0, i1 true)
  ret i32 %2
}""")
p, t = 0, 0
for inp, exp in [([-7], 7), ([0], 0), ([13], 13)]:
    if run_test(f"abs({inp})", model, ret, inp, exp): p += 1
    t += 1
results["intrinsic_abs"] = {"pass": p == t, "correct": p, "total": t}
tp += p; tt += t

# 4. Manhattan (C -> clang)
print("\n--- manhattan (C) ---")
c = FullCompilerV2()
model, ret = c.compile_c("""
int manhattan(int x1, int y1, int x2, int y2) {
    int dx = x1 - x2;
    int dy = y1 - y2;
    int adx = dx < 0 ? -dx : dx;
    int ady = dy < 0 ? -dy : dy;
    return adx + ady;
}
""", "manhattan")
p, t = 0, 0
for inp, exp in [([0, 0, 3, 4], 7), ([1, 1, 1, 1], 0), ([10, 0, 0, 10], 20)]:
    if run_test(f"manhattan({inp})", model, ret, inp, exp): p += 1
    t += 1
results["manhattan_c"] = {"pass": p == t, "correct": p, "total": t}
tp += p; tt += t

# 5. is_even (C -> clang)
print("\n--- is_even (C) ---")
c = FullCompilerV2()
try:
    model, ret = c.compile_c("int is_even(int x) { return (x % 2) == 0; }", "is_even")
    p, t = 0, 0
    for inp, exp in [([0], 1), ([1], 0), ([2], 1), ([3], 0), ([10], 1), ([7], 0)]:
        if run_test(f"is_even({inp})", model, ret, inp, exp): p += 1
        t += 1
    results["is_even_c"] = {"pass": p == t, "correct": p, "total": t}
except Exception as e:
    print(f"  ERROR: {e}")
    results["is_even_c"] = {"pass": False, "error": str(e), "correct": 0, "total": 6}
    p, t = 0, 6
tp += p; tt += t

# 6. classify (C -> clang)
print("\n--- classify (C) ---")
c = FullCompilerV2()
try:
    model, ret = c.compile_c("""
int classify(int x) {
    if (x > 0) return 1;
    if (x < 0) return -1;
    return 0;
}
""", "classify")
    p, t = 0, 0
    for inp, exp in [([5], 1), ([-3], -1), ([0], 0), ([1], 1), ([-1], -1)]:
        if run_test(f"classify({inp})", model, ret, inp, exp): p += 1
        t += 1
    results["classify_c"] = {"pass": p == t, "correct": p, "total": t}
except Exception as e:
    print(f"  ERROR: {e}")
    results["classify_c"] = {"pass": False, "error": str(e), "correct": 0, "total": 5}
    p, t = 0, 5
tp += p; tt += t

# 7. dot3 (C -> clang)
print("\n--- dot3 (C) ---")
c = FullCompilerV2()
try:
    model, ret = c.compile_c("""
int dot3(int a0, int a1, int a2, int b0, int b1, int b2) {
    return a0*b0 + a1*b1 + a2*b2;
}
""", "dot3")
    p, t = 0, 0
    for inp, exp in [([1, 2, 3, 4, 5, 6], 32), ([2, 3, 4, 2, 3, 4], 29)]:
        if run_test(f"dot3({inp})", model, ret, inp, exp): p += 1
        t += 1
    results["dot3_c"] = {"pass": p == t, "correct": p, "total": t}
except Exception as e:
    print(f"  ERROR: {e}")
    results["dot3_c"] = {"pass": False, "error": str(e), "correct": 0, "total": 2}
    p, t = 0, 2
tp += p; tt += t

# 8. srem standalone (NOT in loop)
print("\n--- srem standalone ---")
srem_ir = """
define i32 @mod_test(i32 %a, i32 %b) {
  %r = srem i32 %a, %b
  ret i32 %r
}"""
c = FullCompilerV2()
try:
    model, ret = c.compile(srem_ir)
    p, t = 0, 0
    for inp, exp in [([7, 3], 1), ([10, 5], 0), ([13, 4], 1), ([20, 7], 6), ([-7, 3], -1)]:
        if run_test(f"srem({inp})", model, ret, inp, exp): p += 1
        t += 1
    results["srem"] = {"pass": p == t, "correct": p, "total": t}
except Exception as e:
    print(f"  ERROR: {e}")
    results["srem"] = {"pass": False, "error": str(e), "correct": 0, "total": 5}
    p, t = 0, 5
tp += p; tt += t

print("\n" + "=" * 60)
print(f"TOTAL: {tp}/{tt}")
print("=" * 60)
for name, r in results.items():
    s = "PASS" if r["pass"] else "FAIL"
    print(f"  {name}: {r['correct']}/{r['total']} {s}")
    if "error" in r: print(f"    -> {r['error']}")

log = {
    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
    "compiler": "FullCompilerV2",
    "tests": results,
    "overall_pass": tp == tt,
    "total_pass": tp, "total_tests": tt,
}
ts = log["timestamp"]
with open(f"/workspace/autoresearch/logs/{ts}_v2_quick.json", "w") as f:
    json.dump(log, f, indent=2)
print(f"\nLog: logs/{ts}_v2_quick.json")
