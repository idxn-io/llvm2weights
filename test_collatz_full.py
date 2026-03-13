import sys, torch, time
sys.path.insert(0, "/workspace/autoresearch/lib")
from full_compiler_v2 import FullCompilerV2
from weight_compiler import make_registers

ir = """
define i32 @collatz_steps(i32 %n) {
entry:
  br label %loop

loop:
  %val = phi i32 [ %n, %entry ], [ %next, %merge ]
  %count = phi i32 [ 0, %entry ], [ %count1, %merge ]
  %done = icmp eq i32 %val, 1
  br i1 %done, label %exit, label %body

body:
  %rem = srem i32 %val, 2
  %is_even = icmp eq i32 %rem, 0
  br i1 %is_even, label %even, label %odd

even:
  %half = sdiv i32 %val, 2
  br label %merge

odd:
  %triple = mul i32 %val, 3
  %triple1 = add i32 %triple, 1
  br label %merge

merge:
  %next = phi i32 [ %half, %even ], [ %triple1, %odd ]
  %count1 = add i32 %count, 1
  br label %loop

exit:
  ret i32 %count
}
"""

t0 = time.time()
compiler = FullCompilerV2(num_registers=128, d_model=8, max_unroll=25)
model, ret_reg = compiler.compile(ir)
compile_time = time.time() - t0

# Variables stored without % prefix
n_reg = compiler.var_to_reg["n"]
count_reg = compiler.var_to_reg["count"]
print(f"Compiled: {len(compiler.instructions)} instructions, {compiler.next_reg}/{compiler.num_registers} regs")
print(f"Compile time: {compile_time:.1f}s")
print(f"n -> reg {n_reg}, count -> reg {count_reg}, ret -> reg {ret_reg}")
sys.stdout.flush()

test_cases = [
    (1, 0),
    (2, 1),
    (4, 2),
    (8, 3),
    (3, 7),
    (5, 5),
    (6, 8),
    (7, 16),
    (10, 6),
]

passed = 0
failed = 0
for n_val, expected in test_cases:
    t0 = time.time()
    values = {n_reg: float(n_val)}
    regs = make_registers(8, 128, values)
    out = model(regs)
    result = out[0, ret_reg, 0].item()
    elapsed = time.time() - t0
    ok = abs(result - expected) < 0.5
    status = "PASS" if ok else "FAIL"
    if ok: passed += 1
    else: failed += 1
    print(f"collatz_steps({n_val}) = {result:.1f} (expected {expected}) [{status}] ({elapsed:.1f}s)")
    sys.stdout.flush()

print(f"\nTotal: {passed}/{passed+failed} passed")
