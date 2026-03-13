import sys
sys.path.insert(0, 'lib')
from full_compiler_v2 import FullCompilerV2
import torch

# Simpler: just branch_loop(1) with verbose tracing
IR = """
define i32 @branch_loop(i32 %0) {
  %2 = icmp slt i32 %0, 1
  br i1 %2, label %exit, label %header

header:
  %i = phi i32 [ %i_next, %merge ], [ 0, %1 ]
  %sum = phi i32 [ %sum_next, %merge ], [ 0, %1 ]
  %is_even = and i32 %i, 1
  %cond = icmp eq i32 %is_even, 0
  br i1 %cond, label %even, label %odd

even:
  %add_even = add i32 %sum, 2
  br label %merge

odd:
  %add_odd = add i32 %sum, 1
  br label %merge

merge:
  %sum_next = phi i32 [ %add_even, %even ], [ %add_odd, %odd ]
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %0
  br i1 %done, label %exit, label %header

exit:
  %result = phi i32 [ 0, %1 ], [ %sum_next, %merge ]
  ret i32 %result
}
"""

c = FullCompilerV2(num_registers=48, max_unroll=10)
model, ret = c.compile(IR)

# Print register mapping
print("Register mapping:")
for name, reg in sorted(c.var_to_reg.items(), key=lambda x: x[1]):
    print(f"  r{reg}: {name}")
print(f"\nReturn register: r{ret}")

# Run with n=1 and dump all register values
x = torch.zeros(1, 48, 8)
x[0, 0, :] = 1.0  # n=1
with torch.no_grad():
    y = model(x)

print(f"\nAll register values for n=1:")
for name, reg in sorted(c.var_to_reg.items(), key=lambda x: x[1]):
    val = y[0, reg, 0].item()
    if abs(val) > 0.01:
        print(f"  r{reg} ({name}) = {val:.2f}")
