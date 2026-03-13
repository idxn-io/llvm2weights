from lib.full_compiler_v2 import FullCompilerV2
from lib.weight_compiler import compile_program
import torch

# Version 1: via compile_c
compiler1 = FullCompilerV2(num_registers=48)
compiler1.compile_c("int myabs(int x) { return x < 0 ? -x : x; }", "myabs")
print("=== compile_c instructions ===")
for i, instr in enumerate(compiler1.instructions):
    print(f"  {i}: {instr}")
print(f"var_to_reg: {dict(compiler1.var_to_reg)}")

model1 = compile_program(compiler1.instructions, num_registers=48)
x = torch.zeros(1, 48, 8)
x[0, 0, 0] = 5.0
with torch.no_grad():
    y = model1(x)

# Check ALL registers
print("\nAfter forward (input=5):")
for name, reg in sorted(compiler1.var_to_reg.items(), key=lambda x: x[1]):
    val = y[0, reg, 0].item()
    if abs(val) > 0.001:
        print(f"  r{reg} ({name}) = {val:.4f}")

# Check which register has the return value
# In clang IR, the function is @myabs, return is ret i32 %2
# %2 = call i32 @llvm.abs.i32(i32 %0, i1 true)
# So the return value should be in the register for variable "2"
ret_var = compiler1.var_to_reg.get('2', None)
print(f"\nReturn reg for '2': {ret_var}")
if ret_var is not None:
    print(f"Value at r{ret_var}: {y[0, ret_var, 0].item():.4f}")
