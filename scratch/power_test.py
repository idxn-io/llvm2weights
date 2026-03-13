from lib.full_compiler_v2 import FullCompilerV2
from lib.weight_compiler import compile_program
import torch

ir = '''
define i32 @power(i32 %base, i32 %exp) {
entry:
  br label %loop

loop:
  %result = phi i32 [ 1, %entry ], [ %next, %loop ]
  %i = phi i32 [ 0, %entry ], [ %i_next, %loop ]
  %next = mul i32 %result, %base
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %exp
  br i1 %done, label %exit, label %loop

exit:
  %retval = phi i32 [ %next, %loop ]
  ret i32 %retval
}
'''

compiler = FullCompilerV2(num_registers=48, max_unroll=20)
compiler.compile(ir)
program = compiler.instructions
print(f"Total instructions: {len(program)}")
print(f"Registers used: {compiler.next_reg}")
retval_reg = compiler.var_to_reg['retval']
print(f"retval reg: {retval_reg}")

model = compile_program(program, num_registers=48)

tests = [
    ([2, 1], 2),
    ([2, 2], 4),
    ([2, 3], 8),
    ([2, 5], 32),
    ([3, 4], 81),
    ([2, 10], 1024),
    ([5, 3], 125),
    ([10, 1], 10),
    ([1, 20], 1),
]

for (base, exp), expected in tests:
    x = torch.zeros(1, 48, 8)
    x[0, 0, 0] = base
    x[0, 1, 0] = exp
    with torch.no_grad():
        y = model(x)
    got = y[0, retval_reg, 0].item()
    status = 'PASS' if abs(got - expected) < 0.5 else 'FAIL'
    print(f"power({base},{exp}) = {got:.1f} (expected {expected}) {status}")
