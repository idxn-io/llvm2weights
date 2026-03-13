from lib.weight_compiler import compile_program
import torch

# Check current PWL_N
import lib.weight_compiler as wc
print(f"Current PWL_N: {wc.PWL_N}")
print(f"Current HIDDEN: {wc.HIDDEN}")

# Test: what is 128 * 2 with current settings?
from lib.weight_compiler import make_mul_layer
layer = make_mul_layer(0, 1, 2, num_registers=48)
x = torch.zeros(1, 48, 8)
x[0, 0, 0] = 128.0
x[0, 1, 0] = 2.0
with torch.no_grad():
    y = layer(x)
print(f"128 * 2 = {y[0, 2, 0].item():.4f} (expected 256)")

x[0, 0, 0] = 64.0
x[0, 1, 0] = 2.0
with torch.no_grad():
    y = layer(x)
print(f"64 * 2 = {y[0, 2, 0].item():.4f} (expected 128)")
