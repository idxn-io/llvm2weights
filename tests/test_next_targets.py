"""
Next compiler targets:
1. GCD (Euclidean algorithm) - srem in a loop
2. Nested if-in-loop patterns  
3. While loops with complex exit conditions
4. Collatz sequence (if/else in loop + division)
"""
import sys, json, torch
from datetime import datetime

sys.path.insert(0, '/workspace/autoresearch/lib')
from full_compiler_v2 import FullCompilerV2

results = []

def test(name, ir_text, inputs_list, expected_list, func_name=None, num_registers=64):
    """Test a compiled IR program."""
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"{'='*60}")
    
    compiler = FullCompilerV2(num_registers=num_registers, max_unroll=25)
    
    try:
        if func_name:
            program = compiler.compile_function_ir(ir_text, func_name)
        else:
            program = compiler.compile_ir(ir_text)
        
        passes = 0
        fails = 0
        for inputs, expected in zip(inputs_list, expected_list):
            regs = program['init_fn']()
            for i, v in enumerate(inputs):
                regs[0, i] = float(v)
            
            model = program['model']
            with torch.no_grad():
                out = model(regs)
            
            result_reg = program.get('result_reg', program.get('output_reg', 0))
            got = out[0, result_reg].item()
            ok = abs(got - expected) < 0.5
            status = "PASS" if ok else "FAIL"
            if not ok:
                status = f"FAIL (got {got}, expected {expected})"
                fails += 1
            else:
                passes += 1
            print(f"  inputs={inputs} -> {got:.1f} (expected {expected}) [{status}]")
        
        results.append({"test": name, "passes": passes, "fails": fails})
        return passes, fails
        
    except Exception as e:
        print(f"  COMPILE ERROR: {e}")
        import traceback; traceback.print_exc()
        results.append({"test": name, "passes": 0, "fails": 1, "error": str(e)})
        return 0, 1


# ============================================================
# TEST 1: GCD via Euclidean algorithm
# gcd(a, b): while b != 0: a, b = b, a % b; return a
# This needs srem in a loop - the hard case
# ============================================================

gcd_ir = """
define i32 @gcd(i32 %a, i32 %b) {
entry:
  br label %loop

loop:
  %a.phi = phi i32 [ %a, %entry ], [ %b.phi, %loop ]
  %b.phi = phi i32 [ %b, %entry ], [ %rem, %loop ]
  %rem = srem i32 %a.phi, %b.phi
  %done = icmp eq i32 %b.phi, 0
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %a.phi
}
"""

test("GCD (Euclidean)", gcd_ir, 
     [[12, 8], [17, 13], [48, 18], [100, 75], [7, 7], [15, 1]],
     [4, 1, 6, 25, 7, 1],
     func_name="gcd", num_registers=96)


# ============================================================
# TEST 2: Nested if-in-loop: sum of absolute values
# sum_abs(arr of 4): for each element, add abs(x) to sum
# Unrolled as 4 iterations with conditional negate
# ============================================================

sum_abs_ir = """
define i32 @sum_abs(i32 %a, i32 %b, i32 %c, i32 %d) {
entry:
  ; abs(a)
  %neg_a = sub i32 0, %a
  %a_neg = icmp slt i32 %a, 0
  %abs_a = select i1 %a_neg, i32 %neg_a, i32 %a
  ; abs(b)
  %neg_b = sub i32 0, %b
  %b_neg = icmp slt i32 %b, 0
  %abs_b = select i1 %b_neg, i32 %neg_b, i32 %b
  ; abs(c)
  %neg_c = sub i32 0, %c
  %c_neg = icmp slt i32 %c, 0
  %abs_c = select i1 %c_neg, i32 %neg_c, i32 %c
  ; abs(d)
  %neg_d = sub i32 0, %d
  %d_neg = icmp slt i32 %d, 0
  %abs_d = select i1 %d_neg, i32 %neg_d, i32 %d
  ; sum
  %s1 = add i32 %abs_a, %abs_b
  %s2 = add i32 %s1, %abs_c
  %s3 = add i32 %s2, %abs_d
  ret i32 %s3
}
"""

test("Sum of absolutes (4 elements)", sum_abs_ir,
     [[3, -5, 7, -2], [0, 0, 0, 0], [-1, -2, -3, -4], [10, 20, 30, 40]],
     [17, 0, 10, 100],
     func_name="sum_abs")


# ============================================================
# TEST 3: Power function via loop (x^n by repeated multiply)
# power(x, n): result=1; while n>0: result*=x; n-=1
# ============================================================

power_ir = """
define i32 @power(i32 %x, i32 %n) {
entry:
  br label %loop

loop:
  %result = phi i32 [ 1, %entry ], [ %new_result, %loop ]
  %count = phi i32 [ %n, %entry ], [ %new_count, %loop ]
  %new_result = mul i32 %result, %x
  %new_count = sub i32 %count, 1
  %done = icmp eq i32 %new_count, 0
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %new_result
}
"""

test("Power (x^n via loop)", power_ir,
     [[2, 3], [3, 3], [2, 8], [5, 2], [7, 1]],
     [8, 27, 256, 25, 7],
     func_name="power", num_registers=64)


# ============================================================
# TEST 4: Collatz step count
# collatz_steps(n): count=0; while n!=1: if n%2==0: n/=2 else n=3n+1; count++
# This is HARD: if/else inside a loop + division
# We'll simplify: just do the STEP function (one iteration)
# collatz_step(n): if n%2==0 return n/2 else return 3*n+1
# ============================================================

collatz_step_ir = """
define i32 @collatz_step(i32 %n) {
entry:
  %mod2 = srem i32 %n, 2
  %is_even = icmp eq i32 %mod2, 0
  br i1 %is_even, label %even, label %odd

even:
  ; n / 2 - approximate as (n * 16) / 32... no, use srem trick
  ; Actually for div by 2: mul by 0.5 won't work in integer land
  ; Use: n/2 = (n - n%2) / 2 = (n - 0) * ... hmm
  ; Simpler: repeated subtraction of 2, count steps... too many layers
  ; For now: n/2 via sub loop would explode registers
  ; SKIP division for now, test the branch structure
  ; Just return n (placeholder)
  ret i32 %n

odd:
  %triple = mul i32 %n, 3
  %plus1 = add i32 %triple, 1
  ret i32 %plus1
}
"""

# Actually, let's skip collatz_step (division is unsolved) and test something else

# ============================================================
# TEST 4 (revised): min/max/clamp via loop-like structure
# sign(x): returns -1, 0, or 1
# ============================================================

sign_ir = """
define i32 @sign(i32 %x) {
entry:
  %is_neg = icmp slt i32 %x, 0
  br i1 %is_neg, label %neg, label %nonneg

neg:
  br label %done

nonneg:
  %is_pos = icmp slt i32 0, %x
  br i1 %is_pos, label %pos, label %zero

pos:
  br label %done

zero:
  br label %done

done:
  %result = phi i32 [ -1, %neg ], [ 1, %pos ], [ 0, %zero ]
  ret i32 %result
}
"""

test("Sign function (3-way branch + 3-input PHI)", sign_ir,
     [[-5], [0], [7], [-100], [1]],
     [-1, 0, 1, -1, 1],
     func_name="sign")


# ============================================================
# TEST 5: Dot product of 3-vectors (from C via clang)  
# Already passed in v2 but let's regression test
# ============================================================

# ============================================================
# Summary
# ============================================================
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
total_pass = 0
total_fail = 0
for r in results:
    status = "ALL PASS" if r.get('fails', 0) == 0 else f"{r.get('fails',0)} FAILED"
    if 'error' in r:
        status = f"ERROR: {r['error'][:60]}"
    print(f"  {r['test']}: {r.get('passes',0)} pass, {r.get('fails',0)} fail [{status}]")
    total_pass += r.get('passes', 0)
    total_fail += r.get('fails', 0)

print(f"\nTOTAL: {total_pass}/{total_pass+total_fail}")

# Save log
log = {
    "timestamp": datetime.now().isoformat(),
    "results": results,
    "total_pass": total_pass,
    "total_fail": total_fail
}
os.makedirs('/workspace/autoresearch/logs', exist_ok=True)
fname = f"/workspace/autoresearch/logs/{datetime.now().strftime('%Y%m%d_%H%M%S')}_next_targets.json"
with open(fname, 'w') as f:
    json.dump(log, f, indent=2)
print(f"\nLog: {fname}")
