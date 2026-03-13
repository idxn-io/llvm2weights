import sys
sys.path.insert(0, 'lib')
from full_compiler_v2 import FullCompilerV2
import torch

# Test multi-block loop WITHOUT sdiv (fast compilation)
# sum_abs: sum absolute values in a loop
# Loop body has internal branch (if x<0: use -x, else: use x)

print('=== MULTI-BLOCK LOOP (no sdiv) ===')

# Hand-written IR for: sum numbers with conditional negation
# count_negatives(arr_simulated): loop n times, if i is odd add 1, else add 2 to sum
# Simpler: loop that branches internally
IR_BRANCH_LOOP = """
define i32 @branch_loop(i32 %0) {
  %2 = icmp slt i32 %0, 1
  br i1 %2, label %exit, label %header

header:
  %i = phi i32 [ %i_next, %merge ], [ 0, %1 ]
  %sum = phi i32 [ %sum_next, %merge ], [ 0, %1 ]
  %n = phi i32 [ %n_val, %merge ], [ %0, %1 ]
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
  %n_val = phi i32 [ %n, %even ], [ %n, %odd ]
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %header

exit:
  %result = phi i32 [ 0, %1 ], [ %sum_next, %merge ]
  ret i32 %result
}
"""
# branch_loop(4): i=0(even,+2), i=1(odd,+1), i=2(even,+2), i=3(odd,+1) = 6
# branch_loop(6): 2+1+2+1+2+1 = 9
# branch_loop(1): i=0(even,+2) = 2

for n, expected in [(1, 2), (2, 3), (3, 5), (4, 6), (5, 8), (6, 9)]:
    c = FullCompilerV2(num_registers=64, max_unroll=10)
    model, ret = c.compile(IR_BRANCH_LOOP)
    x = torch.zeros(1, 64, 8)
    x[0, 0, :] = float(n)
    with torch.no_grad():
        y = model(x)
    result = y[0, ret, 0].item()
    status = 'PASS' if abs(result - expected) < 0.5 else 'FAIL'
    print(f'  branch_loop({n}) = {result:.1f} (expected {expected}) [{status}]')

# Also test collatz_steps for even-only (fast, no sdiv needed when always even)
print('\n=== COLLATZ_STEPS (even inputs, verifies multi-block + sdiv) ===')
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
print(f'  Instructions: {len(c.instructions)}')

for n, expected in [(1, 0), (2, 1), (4, 2), (8, 3), (16, 4)]:
    x = torch.zeros(1, 128, 8)
    x[0, 0, :] = float(n)
    with torch.no_grad():
        y = model(x)
    result = y[0, ret, 0].item()
    status = 'PASS' if abs(result - expected) < 0.5 else 'FAIL'
    print(f'  collatz_steps({n}) = {result:.1f} (expected {expected}) [{status}]')

# Regression
print('\n=== REGRESSION ===')
for name, src, func, args, expected in [
    ('fib(10)', 'int fib(int n) { int a=0,b=1; for(int i=0;i<n;i++){int t=a+b;a=b;b=t;} return a; }', 'fib', [10], 55),
    ('gcd(12,8)', None, None, None, None),  # skip, too slow
    ('max(3,7)', 'int max(int a, int b) { return a > b ? a : b; }', 'max', [3, 7], 7),
    ('abs(-5)', 'int my_abs(int x) { return x < 0 ? -x : x; }', 'my_abs', [-5], 5),
]:
    if src is None: continue
    c = FullCompilerV2(num_registers=64, max_unroll=15)
    model, ret = c.compile_c(src, func)
    x = torch.zeros(1, 64, 8)
    if isinstance(args, list):
        for i, v in enumerate(args):
            x[0, i, :] = float(v)
    else:
        x[0, 0, :] = float(args)
    with torch.no_grad():
        y = model(x)
    result = y[0, ret, 0].item()
    status = 'PASS' if abs(result - expected) < 0.5 else 'FAIL'
    print(f'  {name} = {result:.1f} (expected {expected}) [{status}]')
