from lib.weight_compiler import compile_program, PWL_N
import torch

print(f"PWL_N = {PWL_N}")

# Test CMPL directly: is 5 < 0?
CMPL = 7
program = [
    (4, 0, 0, 2, 0.0),   # r2 = 0.0 (constant)
    (CMPL, 0, 2, 3),      # r3 = (r0 < r2) = (5 < 0) = 0
]
model = compile_program(program, num_registers=8)

x = torch.zeros(1, 8, 8)
x[0, 0, 0] = 5.0
with torch.no_grad():
    y = model(x)
print(f"CMPL(5, 0) = {y[0, 3, 0].item():.4f} (expected 0)")

x[0, 0, 0] = -5.0
with torch.no_grad():
    y = model(x)
print(f"CMPL(-5, 0) = {y[0, 3, 0].item():.4f} (expected 1)")

x[0, 0, 0] = 0.0
with torch.no_grad():
    y = model(x)
print(f"CMPL(0, 0) = {y[0, 3, 0].item():.4f} (expected 0)")

# Also test predicated MOV
print()
# full abs sequence manually
program2 = [
    (4, 0, 0, 2, 0.0),     # r2 = 0
    (CMPL, 0, 2, 3),        # r3 = (r0 < 0)
    (3, 0, 0, 1),           # r1 = r0 (MOV)
    (2, 2, 0, 4),           # r4 = 0 - r0 = -r0 (SUB)
    (3, 4, 0, 1, 0, 3),    # r1 = r4 IF r3 (predicated MOV)
]
model2 = compile_program(program2, num_registers=8)

for val in [5, -5, 0, 100, -100]:
    x = torch.zeros(1, 8, 8)
    x[0, 0, 0] = val
    with torch.no_grad():
        y = model2(x)
    print(f"abs({val}) = {y[0, 1, 0].item():.4f} (expected {abs(val)})")
