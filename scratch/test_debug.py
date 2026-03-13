import sys, time
sys.path.insert(0, 'lib')
from full_compiler_v2 import FullCompilerV2
import torch

# Simplest possible test: collatz_steps with 5 unrolls at 128 regs
# This WORKED before the register reuse patch
IR = """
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

print("Parsing...", flush=True)
t0 = time.time()
c = FullCompilerV2(num_registers=128, max_unroll=5)
c.parse(IR)
print(f"Parsed in {time.time()-t0:.2f}s", flush=True)

print("Detecting loops...", flush=True)
loops, all_lb = c.detect_loops()
print(f"Loops: {loops}", flush=True)

print("Starting compile...", flush=True)
t0 = time.time()
model, ret = c.compile(IR)
t1 = time.time()
print(f"Compiled: {len(c.instructions)} instrs, {c.next_reg} regs, {t1-t0:.1f}s", flush=True)

x = torch.zeros(1, 128, 8)
x[0, 0, :] = 2.0
with torch.no_grad():
    y = model(x)
result = y[0, ret, 0].item()
print(f"collatz_steps(2) = {result:.2f} (expected 1)", flush=True)
