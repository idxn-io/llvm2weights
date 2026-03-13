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

# Test with debug: trace register values per iteration
compiler = FullCompilerV2(num_registers=48, max_unroll=20)
compiler.compile(ir)
program = compiler.instructions

# Print instruction list to see what's happening
print("=== Key registers ===")
for name, reg in sorted(compiler.var_to_reg.items(), key=lambda x: x[1]):
    print(f"  r{reg} = {name}")

print(f"\nTotal instructions: {len(program)}")

# Run with tracing: dump register state after each layer
model = compile_program(program, num_registers=48)

x = torch.zeros(1, 48, 8)
x[0, 0, 0] = 2.0   # base
x[0, 1, 0] = 10.0   # exp

# Manual layer-by-layer execution to trace
state = x.clone()
result_reg = compiler.var_to_reg['result']
i_reg = compiler.var_to_reg['i']
next_reg = compiler.var_to_reg['next']
i_next_reg = compiler.var_to_reg['i_next']
done_reg = compiler.var_to_reg['done']
retval_reg = compiler.var_to_reg['retval']

# Check which regs are running/snapshot related
print("\n=== All registers ===")
for name, reg in sorted(compiler.var_to_reg.items(), key=lambda x: x[1]):
    print(f"  r{reg} = {name}")

# Find the "running" register
running_regs = [(n,r) for n,r in compiler.var_to_reg.items() if 'running' in n or 'run' in n]
print(f"\nRunning-related regs: {running_regs}")

# Execute and sample state periodically
with torch.no_grad():
    for layer_idx, layer in enumerate(model.layers):
        state = layer(state)
        if layer_idx % 10 == 9:  # every 10th layer
            r = state[0, result_reg, 0].item()
            i_val = state[0, i_reg, 0].item()
            n = state[0, next_reg, 0].item()
            i_n = state[0, i_next_reg, 0].item()
            d = state[0, done_reg, 0].item()
            rv = state[0, retval_reg, 0].item()
            print(f"After layer {layer_idx}: result={r:.1f} i={i_val:.1f} next={n:.1f} i_next={i_n:.1f} done={d:.2f} retval={rv:.1f}")

# Final
rv = state[0, retval_reg, 0].item()
print(f"\nFinal retval: {rv:.4f}")
