from lib.full_compiler_v2 import FullCompilerV2
from lib.weight_compiler import compile_program
import torch

# Compile abs
compiler = FullCompilerV2(num_registers=48)
compiler.compile_c("int myabs(int x) { return x < 0 ? -x : x; }", "myabs")

print("Instructions:")
for i, instr in enumerate(compiler.instructions):
    print(f"  {i}: {instr}")
print()
print("Registers:")
for name, reg in sorted(compiler.var_to_reg.items(), key=lambda x: x[1]):
    print(f"  r{reg} = {name}")

model = compile_program(compiler.instructions, num_registers=48)

# Trace layer by layer
x = torch.zeros(1, 48, 8)
x[0, 0, 0] = 5.0

state = x.clone()
with torch.no_grad():
    for i, layer in enumerate(model.layers):
        prev = state.clone()
        state = layer(state)
        # Find which registers changed
        changes = []
        for r in range(16):
            old_val = prev[0, r, 0].item()
            new_val = state[0, r, 0].item()
            if abs(old_val - new_val) > 0.001:
                name = [n for n, reg in compiler.var_to_reg.items() if reg == r]
                name = name[0] if name else f"r{r}"
                changes.append(f"{name}: {old_val:.2f} -> {new_val:.2f}")
        if changes:
            print(f"Layer {i}: {', '.join(changes)}")

# Final result
ret_reg = None
for name, reg in compiler.var_to_reg.items():
    if 'ret' in name.lower():
        ret_reg = reg
print(f"\nFinal r{ret_reg}: {state[0, ret_reg, 0].item():.4f}")
