"""Next compiler targets - correct API."""
import sys, os, json, torch
from datetime import datetime

sys.path.insert(0, '/workspace/autoresearch/lib')
from full_compiler_v2 import FullCompilerV2
from weight_compiler import make_registers

results = []

def test(name, ir_text, inputs_list, expected_list, num_registers=64, max_unroll=25, d_model=8):
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"{'='*60}")
    
    compiler = FullCompilerV2(num_registers=num_registers, d_model=d_model, max_unroll=max_unroll)
    
    try:
        model, ret_reg = compiler.compile(ir_text)
        print(f"  Compiled: {len(compiler.instructions)} instructions, ret_reg={ret_reg}")
        
        passes = 0
        fails = 0
        for inputs, expected in zip(inputs_list, expected_list):
            values = {i: v for i, v in enumerate(inputs)}
            regs = make_registers(d_model, num_registers, values)
            
            with torch.no_grad():
                out = model(regs)
            
            got = out[0, ret_reg, 0].item()
            ok = abs(got - expected) < 0.5
            status = "PASS" if ok else f"FAIL (got {got:.4f}, expected {expected})"
            if ok:
                passes += 1
            else:
                fails += 1
            print(f"  inputs={inputs} -> {got:.4f} (expected {expected}) [{status}]")
        
        results.append({"test": name, "passes": passes, "fails": fails})
        
    except Exception as e:
        print(f"  COMPILE ERROR: {e}")
        import traceback; traceback.print_exc()
        results.append({"test": name, "passes": 0, "fails": 1, "error": str(e)})

# ============================================================
# TEST 1: Power function (x^n via loop, MUL in loop)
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
     [[2, 3], [3, 3], [5, 2], [7, 1], [2, 5]],
     [8, 27, 25, 7, 32])

# ============================================================
# TEST 2: Sign function (3-way branch, 3-input PHI)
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
test("Sign function (3-way branch)", sign_ir,
     [[-5], [0], [7], [-100], [1]],
     [-1, 0, 1, -1, 1])

# ============================================================
# TEST 3: Sum of absolutes (select-based)
# ============================================================
sum_abs_ir = """
define i32 @sum_abs(i32 %a, i32 %b, i32 %c, i32 %d) {
entry:
  %neg_a = sub i32 0, %a
  %a_neg = icmp slt i32 %a, 0
  %abs_a = select i1 %a_neg, i32 %neg_a, i32 %a
  %neg_b = sub i32 0, %b
  %b_neg = icmp slt i32 %b, 0
  %abs_b = select i1 %b_neg, i32 %neg_b, i32 %b
  %neg_c = sub i32 0, %c
  %c_neg = icmp slt i32 %c, 0
  %abs_c = select i1 %c_neg, i32 %neg_c, i32 %c
  %neg_d = sub i32 0, %d
  %d_neg = icmp slt i32 %d, 0
  %abs_d = select i1 %d_neg, i32 %neg_d, i32 %d
  %s1 = add i32 %abs_a, %abs_b
  %s2 = add i32 %s1, %abs_c
  %s3 = add i32 %s2, %abs_d
  ret i32 %s3
}
"""
test("Sum of absolutes", sum_abs_ir,
     [[3, -5, 7, -2], [0, 0, 0, 0], [-1, -2, -3, -4], [10, 20, 30, 40]],
     [17, 0, 10, 100])

# ============================================================
# TEST 4: Countdown sum (simple loop regression)
# ============================================================
countdown_ir = """
define i32 @countdown(i32 %n) {
entry:
  br label %loop

loop:
  %val = phi i32 [ %n, %entry ], [ %next, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %sum, %loop ]
  %sum = add i32 %acc, %val
  %next = sub i32 %val, 1
  %done = icmp eq i32 %next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %sum
}
"""
test("Countdown sum (loop)", countdown_ir,
     [[5], [10], [1], [3]],
     [15, 55, 1, 6])

# ============================================================
# TEST 5: GCD (srem in loop - the hard case)
# ============================================================
gcd_ir = """
define i32 @gcd(i32 %a, i32 %b) {
entry:
  br label %loop

loop:
  %x = phi i32 [ %a, %entry ], [ %y, %loop ]
  %y = phi i32 [ %b, %entry ], [ %rem, %loop ]
  %rem = srem i32 %x, %y
  %done = icmp eq i32 %rem, 0
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %y
}
"""
test("GCD (Euclidean)", gcd_ir,
     [[12, 8], [48, 18], [7, 7], [15, 1]],
     [4, 6, 7, 1],
     num_registers=128, max_unroll=15)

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
        status = f"ERROR: {r['error'][:80]}"
    print(f"  {r['test']}: {r.get('passes',0)} pass, {r.get('fails',0)} fail [{status}]")
    total_pass += r.get('passes', 0)
    total_fail += r.get('fails', 0)
print(f"\nTOTAL: {total_pass}/{total_pass+total_fail}")

fname = f"/workspace/autoresearch/logs/{datetime.now().strftime('%Y%m%d_%H%M%S')}_next_targets_v2.json"
os.makedirs('/workspace/autoresearch/logs', exist_ok=True)
with open(fname, 'w') as f:
    json.dump({"timestamp": datetime.now().isoformat(), "results": results,
               "total_pass": total_pass, "total_fail": total_fail}, f, indent=2)
print(f"Log: {fname}")
