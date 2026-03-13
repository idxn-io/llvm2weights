import sys, time
sys.path.insert(0, 'lib')
from full_compiler_v2 import FullCompilerV2
import torch

# Test collatz first (KNOWN WORKING) to verify no regression
IR_COLLATZ = """
define i32 @collatz_steps(i32 %0) {
  %2 = icmp eq i32 %0, 1
  br i1 %2, label %17, label %3
3:
  %4 = phi i32 [ %15, %13 ], [ 0, %1 ]
  %5 = phi i32 [ %14, %13 ], [ %0, %1 ]
  %6 = and i32 %5, 1
  %7 = icmp eq i32 %6, 0
  br i1 %7, label %8, label %10
8:
  %9 = sdiv i32 %5, 2
  br label %13
10:
  %11 = mul nsw i32 %5, 3
  %12 = add nsw i32 %11, 1
  br label %13
13:
  %14 = phi i32 [ %9, %8 ], [ %12, %10 ]
  %15 = add nsw i32 %4, 1
  %16 = icmp eq i32 %14, 1
  br i1 %16, label %17, label %3
17:
  %18 = phi i32 [ 0, %1 ], [ %15, %13 ]
  ret i32 %18
}
"""

c = FullCompilerV2(num_registers=128, max_unroll=5)
model, ret = c.compile(IR_COLLATZ)
print(f'collatz path_cond: {dict(c.path_cond)}', flush=True)

x = torch.zeros(1, 128, 8)
x[0, 0, :] = 2.0
with torch.no_grad():
    y = model(x)
print(f'collatz_steps(2) = {y[0, ret, 0].item():.2f}', flush=True)

# Check all register values
for name, reg in sorted(c.var_to_reg.items(), key=lambda x: x[1]):
    val = y[0, reg, 0].item()
    if abs(val) > 0.01 or 'run' in name or 'done' in name:
        print(f'  r{reg} ({name}) = {val:.4f}', flush=True)

print('DONE', flush=True)
