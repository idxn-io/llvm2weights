"""Test FullCompilerV2 - extended LLVM IR features."""
import sys, json, torch
from datetime import datetime
sys.path.insert(0, '/workspace/autoresearch/lib')
from full_compiler_v2 import FullCompilerV2
from weight_compiler import make_registers

def run_test(name, model, ret_reg, inputs, expected, num_registers=256, d_model=8):
    values = {i: v for i, v in enumerate(inputs)}
    regs = make_registers(d_model, num_registers, values)
    with torch.no_grad():
        out = model(regs)
    result = out[0, ret_reg, 0].item()
    passed = abs(result - expected) < 0.5
    status = "PASS" if passed else f"FAIL (got {result}, expected {expected})"
    print(f"  {name}: {status}")
    return passed

results = {}
total_pass = 0
total_tests = 0

print("=" * 60)
print("FULL COMPILER V2 - EXTENDED FEATURES TEST")
print("=" * 60)

# --- Test 1: Regression - fib loop ---
print("\n--- Regression: fib loop ---")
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
for inputs, expected in [([0], 0), ([1], 1), ([2], 1), ([5], 5), ([8], 21), ([10], 55)]:
    if run_test(f"fib({inputs})", model, ret, inputs, expected): p += 1
    t += 1
results["fib_regression"] = {"pass": p == t, "correct": p, "total": t}
total_pass += p; total_tests += t

# --- Test 2: Numbered SSA ---
print("\n--- Numbered SSA variables ---")
numbered_ir = """
define i32 @add3(i32 %0, i32 %1, i32 %2) {
  %4 = add i32 %0, %1
  %5 = add i32 %4, %2
  ret i32 %5
}"""
c = FullCompilerV2()
model, ret = c.compile(numbered_ir)
p, t = 0, 0
for inputs, expected in [([1, 2, 3], 6), ([10, 20, 30], 60), ([-5, 5, 0], 0)]:
    if run_test(f"add3({inputs})", model, ret, inputs, expected): p += 1
    t += 1
results["numbered_ssa"] = {"pass": p == t, "correct": p, "total": t}
total_pass += p; total_tests += t

# --- Test 3: @llvm.abs.i32 intrinsic ---
print("\n--- LLVM intrinsic: @llvm.abs.i32 ---")
abs_ir = """
define i32 @myabs(i32 %0) {
  %2 = call i32 @llvm.abs.i32(i32 %0, i1 true)
  ret i32 %2
}"""
c = FullCompilerV2()
model, ret = c.compile(abs_ir)
p, t = 0, 0
for inputs, expected in [([-7], 7), ([0], 0), ([13], 13), ([-1], 1)]:
    if run_test(f"abs({inputs})", model, ret, inputs, expected): p += 1
    t += 1
results["intrinsic_abs"] = {"pass": p == t, "correct": p, "total": t}
total_pass += p; total_tests += t

# --- Test 4: Manhattan distance (C -> clang -> transformer) ---
print("\n--- Manhattan distance (C -> transformer) ---")
manhattan_c = """
int manhattan(int x1, int y1, int x2, int y2) {
    int dx = x1 - x2;
    int dy = y1 - y2;
    int adx = dx < 0 ? -dx : dx;
    int ady = dy < 0 ? -dy : dy;
    return adx + ady;
}
"""
c = FullCompilerV2()
model, ret = c.compile_c(manhattan_c, "manhattan")
p, t = 0, 0
for inputs, expected in [([0, 0, 3, 4], 7), ([1, 1, 1, 1], 0), ([10, 0, 0, 10], 20), ([-5, -5, 5, 5], 20)]:
    if run_test(f"manhattan({inputs})", model, ret, inputs, expected): p += 1
    t += 1
results["manhattan_c"] = {"pass": p == t, "correct": p, "total": t}
total_pass += p; total_tests += t

# --- Test 5: is_even via bitwise (C -> clang) ---
print("\n--- is_even via bitwise (C -> transformer) ---")
is_even_c = "int is_even(int x) { return (x % 2) == 0; }"
c = FullCompilerV2()
try:
    model, ret = c.compile_c(is_even_c, "is_even")
    p, t = 0, 0
    for inputs, expected in [([0], 1), ([1], 0), ([2], 1), ([3], 0), ([10], 1), ([7], 0)]:
        if run_test(f"is_even({inputs})", model, ret, inputs, expected): p += 1
        t += 1
    results["is_even_c"] = {"pass": p == t, "correct": p, "total": t}
except Exception as e:
    print(f"  COMPILATION ERROR: {e}")
    results["is_even_c"] = {"pass": False, "correct": 0, "total": 6, "error": str(e)}
    p, t = 0, 6
total_pass += p; total_tests += t

# --- Test 6: GCD via srem loop (C -> clang) ---
print("\n--- GCD with srem (C -> transformer) ---")
gcd_c = """
int gcd(int a, int b) {
    while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a;
}
"""
c = FullCompilerV2()
try:
    model, ret = c.compile_c(gcd_c, "gcd")
    p, t = 0, 0
    for inputs, expected in [([12, 8], 4), ([7, 3], 1), ([15, 5], 5), ([20, 12], 4), ([1, 1], 1), ([6, 6], 6)]:
        if run_test(f"gcd({inputs})", model, ret, inputs, expected): p += 1
        t += 1
    results["gcd_c"] = {"pass": p == t, "correct": p, "total": t}
except Exception as e:
    print(f"  COMPILATION ERROR: {e}")
    results["gcd_c"] = {"pass": False, "correct": 0, "total": 6, "error": str(e)}
    p, t = 0, 6
total_pass += p; total_tests += t

# --- Test 7: Classify (C -> clang) ---
print("\n--- classify (C -> transformer) ---")
classify_c = """
int classify(int x) {
    if (x > 0) return 1;
    if (x < 0) return -1;
    return 0;
}
"""
c = FullCompilerV2()
try:
    model, ret = c.compile_c(classify_c, "classify")
    p, t = 0, 0
    for inputs, expected in [([5], 1), ([-3], -1), ([0], 0), ([1], 1), ([-1], -1)]:
        if run_test(f"classify({inputs})", model, ret, inputs, expected): p += 1
        t += 1
    results["classify_c"] = {"pass": p == t, "correct": p, "total": t}
except Exception as e:
    print(f"  COMPILATION ERROR: {e}")
    results["classify_c"] = {"pass": False, "correct": 0, "total": 5, "error": str(e)}
    p, t = 0, 5
total_pass += p; total_tests += t

# --- Test 8: dot product (C -> clang) ---
print("\n--- dot3 (C -> transformer) ---")
dot3_c = """
int dot3(int a0, int a1, int a2, int b0, int b1, int b2) {
    return a0*b0 + a1*b1 + a2*b2;
}
"""
c = FullCompilerV2()
try:
    model, ret = c.compile_c(dot3_c, "dot3")
    p, t = 0, 0
    for inputs, expected in [([1, 2, 3, 4, 5, 6], 32), ([1, 0, 0, 0, 1, 0], 0), ([2, 3, 4, 2, 3, 4], 29)]:
        if run_test(f"dot3({inputs})", model, ret, inputs, expected): p += 1
        t += 1
    results["dot3_c"] = {"pass": p == t, "correct": p, "total": t}
except Exception as e:
    print(f"  COMPILATION ERROR: {e}")
    results["dot3_c"] = {"pass": False, "correct": 0, "total": 3, "error": str(e)}
    p, t = 0, 3
total_pass += p; total_tests += t

# --- Summary ---
print("\n" + "=" * 60)
print(f"TOTAL: {total_pass}/{total_tests}")
print("=" * 60)
for name, r in results.items():
    status = "PASS" if r["pass"] else "FAIL"
    print(f"  {name}: {r['correct']}/{r['total']} {status}")
    if "error" in r:
        print(f"    Error: {r['error']}")

log = {
    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
    "compiler": "FullCompilerV2",
    "features": ["numbered_ssa", "llvm_intrinsics", "bitwise", "srem", "zext_sext_trunc", "c_pipeline"],
    "tests": results,
    "overall_pass": total_pass == total_tests,
    "total_pass": total_pass,
    "total_tests": total_tests,
}
ts = log["timestamp"]
with open(f"/workspace/autoresearch/logs/{ts}_full_compiler_v2.json", "w") as f:
    json.dump(log, f, indent=2)
print(f"\nLog: logs/{ts}_full_compiler_v2.json")
