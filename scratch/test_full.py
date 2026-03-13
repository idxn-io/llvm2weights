import sys
sys.path.insert(0, 'lib')
from full_compiler_v2 import FullCompilerV2
import torch

# Quick regression
print('=== REGRESSION ===')
for name, src, func, args, expected in [
    ('fib(5)', 'int fib(int n) { int a=0,b=1; for(int i=0;i<n;i++){int t=a+b;a=b;b=t;} return a; }', 'fib', [5], 5),
    ('fib(10)', 'int fib(int n) { int a=0,b=1; for(int i=0;i<n;i++){int t=a+b;a=b;b=t;} return a; }', 'fib', [10], 55),
    ('max(3,7)', 'int max(int a, int b) { return a > b ? a : b; }', 'max', [3, 7], 7),
    ('abs(-5)', 'int my_abs(int x) { return x < 0 ? -x : x; }', 'my_abs', [-5], 5),
    ('collatz_step(7)', 'int collatz_step(int n) { if (n % 2 == 0) return n / 2; else return 3 * n + 1; }', 'collatz_step', [7], 22),
]:
    c = FullCompilerV2(num_registers=96, max_unroll=15)
    model, ret = c.compile_c(src, func)
    x = torch.zeros(1, 96, 8)
    for i, v in enumerate(args):
        x[0, i, :] = float(v)
    with torch.no_grad():
        y = model(x)
    result = y[0, ret, 0].item()
    status = 'PASS' if abs(result - expected) < 0.5 else 'FAIL'
    print(f'  {name} = {result:.1f} (expected {expected}) [{status}]')

# Collatz steps - the crown jewel
print('\n=== COLLATZ_STEPS (multi-block loop) ===')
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

c = FullCompilerV2(num_registers=128, max_unroll=10)
model, ret_reg = c.compile(IR)
print(f'Instructions: {len(c.instructions)}')

for n, expected in [(1, 0), (2, 1), (4, 2), (8, 3), (3, 7), (5, 5), (6, 8)]:
    x = torch.zeros(1, 128, 8)
    x[0, 0, :] = float(n)
    with torch.no_grad():
        y = model(x)
    result = y[0, ret_reg, 0].item()
    status = 'PASS' if abs(result - expected) < 0.5 else 'FAIL'
    print(f'  collatz_steps({n}) = {result:.2f} (expected {expected}) [{status}]')
