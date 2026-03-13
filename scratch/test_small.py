import sys, time
sys.path.insert(0, 'lib')
from full_compiler_v2 import FullCompilerV2
import torch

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
c = FullCompilerV2(num_registers=48, max_unroll=3)
model, ret = c.compile(IR)
print(f'Compiled: {len(c.instructions)} instrs, {c.next_reg} regs, {time.time()-t0:.1f}s', flush=True)

for n, expected in [(1, 2), (2, 3)]:
    t0 = time.time()
    x = torch.zeros(1, 48, 8)
    x[0, 0, :] = float(n)
    with torch.no_grad():
        y = model(x)
    result = y[0, ret, 0].item()
    dt = time.time() - t0
    status = 'PASS' if abs(result - expected) < 0.5 else 'FAIL'
    print(f'  branch_loop({n}) = {result:.1f} (expected {expected}) [{status}] ({dt:.1f}s)', flush=True)

print('DONE', flush=True)
