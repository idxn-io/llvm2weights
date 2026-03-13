from lib.weight_compiler import make_mul_layer, PWL_N
import torch

print(f"PWL_N = {PWL_N}")

# Test multiplications in the power chain
tests = [
    (2, 2, 4),
    (4, 2, 8),
    (8, 2, 16),
    (16, 2, 32),
    (32, 2, 64),
    (64, 2, 128),
    (128, 2, 256),
    (256, 2, 512),
    (512, 2, 1024),
]

layer = make_mul_layer(0, 1, 2, num_registers=16)
for a, b, expected in tests:
    x = torch.zeros(1, 16, 8)
    x[0, 0, 0] = a
    x[0, 1, 0] = b
    with torch.no_grad():
        y = layer(x)
    got = y[0, 2, 0].item()
    status = 'PASS' if abs(got - expected) < 0.5 else 'FAIL'
    # Show intermediate: a+b and a-b (inputs to square)
    print(f"{a} * {b} = {got:.2f} (expected {expected}) {status}  [a+b={a+b}, a-b={a-b}]")
