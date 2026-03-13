from lib.weight_compiler import mul_via_squares, PWL_N
import torch

print(f"PWL_N = {PWL_N}")

# Direct MUL tests
tests = [
    (64, 2),
    (128, 2),
    (256, 2),
    (512, 2),
    (130, 1),  # just to check edge
    (255, 1),
    (256, 1),
    (257, 1),
]

for a, b in tests:
    expected = a * b
    got = mul_via_squares(torch.tensor(float(a)), torch.tensor(float(b))).item()
    status = 'PASS' if abs(got - expected) < 0.5 else 'FAIL'
    print(f"{a} * {b} = {got:.2f} (expected {expected}) {status}")
