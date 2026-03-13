import sys, time
sys.path.insert(0, 'lib')
from full_compiler_v2 import FullCompilerV2
import torch

# Test 1: Simple multi-block loop (no sdiv) — compile ONCE, test all inputs
print('=== TEST 1: Multi-block loop body ===')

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

t0 = time.time()
c = FullCompilerV2(num_registers=48, max_unroll=10)
model, ret = c.compile(IR)
t1 = time.time()
print(f'  Compiled: {len(c.instructions)} instructions in {t1-t0:.1f}s')

# branch_loop(n): sum where even indices add 2, odd indices add 1
# n=1: i=0(even,+2) = 2
# n=2: i=0(+2)+i=1(+1) = 3
# n=3: 2+1+2 = 5
# n=4: 2+1+2+1 = 6
for n, expected in [(1, 2), (2, 3), (3, 5), (4, 6), (6, 9)]:
    x = torch.zeros(1, 48, 8)
    x[0, 0, :] = float(n)
    with torch.no_grad():
        y = model(x)
    result = y[0, ret, 0].item()
    status = 'PASS' if abs(result - expected) < 0.5 else 'FAIL'
    print(f'  branch_loop({n}) = {result:.1f} (expected {expected}) [{status}]')

# Test 2: Collatz steps (even inputs only — fast path, 1 sdiv per iteration)
print('\n=== TEST 2: Collatz steps (even inputs) ===')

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

t0 = time.time()
c2 = FullCompilerV2(num_registers=96, max_unroll=5)
model2, ret2 = c2.compile(IR_COLLATZ)
t1 = time.time()
print(f'  Compiled: {len(c2.instructions)} instructions in {t1-t0:.1f}s')

for n, expected in [(1, 0), (2, 1), (4, 2), (8, 3), (16, 4)]:
    x = torch.zeros(1, 96, 8)
    x[0, 0, :] = float(n)
    with torch.no_grad():
        y = model2(x)
    result = y[0, ret2, 0].item()
    status = 'PASS' if abs(result - expected) < 0.5 else 'FAIL'
    print(f'  collatz_steps({n}) = {result:.1f} (expected {expected}) [{status}]')

# Test 3: Quick regression
print('\n=== TEST 3: Regression ===')
t0 = time.time()
c3 = FullCompilerV2(num_registers=48, max_unroll=15)
model3, ret3 = c3.compile_c(
    'int fib(int n) { int a=0,b=1; for(int i=0;i<n;i++){int t=a+b;a=b;b=t;} return a; }', 'fib')
t1 = time.time()
print(f'  fib compiled in {t1-t0:.1f}s')
for n, expected in [(5, 5), (10, 55), (14, 377)]:
    x = torch.zeros(1, 48, 8)
    x[0, 0, :] = float(n)
    with torch.no_grad():
        y = model3(x)
    result = y[0, ret3, 0].item()
    status = 'PASS' if abs(result - expected) < 0.5 else 'FAIL'
    print(f'  fib({n}) = {result:.1f} (expected {expected}) [{status}]')

print('\nDONE')
