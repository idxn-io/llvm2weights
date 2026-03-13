"""
MUL Fix v2 — Correct PWL x² decomposition

The correct identity for x² via ReLU:
  x² = 2·Σ_{k=1}^{N} ReLU(x - k) + ReLU(x)

Proof for x = n (positive integer):
  ReLU(n) = n
  Σ_{k=1}^{n} ReLU(n-k) = (n-1) + (n-2) + ... + 0 = n(n-1)/2
  2 · n(n-1)/2 + n = n² - n + n = n²  ✓

For negative x, we use x² = |x|² = same formula on |x|.
|x| = ReLU(x) + ReLU(-x)

So: x² = 2·Σ_{k=1}^{N} ReLU(|x| - k) + |x|
       = 2·Σ_{k=1}^{N} [ReLU(ReLU(x)+ReLU(-x) - k)] + ReLU(x) + ReLU(-x)

But ReLU(ReLU(x)+ReLU(-x)-k) isn't a single ReLU unit — it's a composition.
We can't nest ReLU in one FFN layer.

Alternative: Since x² = (-x)², and we need both positive and negative handling,
use the identity directly for the COMBINED expression:

a·b = ((a+b)² - (a-b)²) / 4

Where for the squared terms, we only need to handle non-negative values
if we use the formulation:

For s = a+b: s² = 2·Σ ReLU(s-k) + ReLU(s) [if s ≥ 0]
For s = a+b: s² = 2·Σ ReLU(-s-k) + ReLU(-s) [if s < 0]

Combining: s² = 2·Σ [ReLU(s-k) + ReLU(-s-k)] + ReLU(s) + ReLU(-s)

Let me verify: for s = 3:
  ReLU(3) + ReLU(-3) = 3 + 0 = 3
  k=1: ReLU(2) + ReLU(-4) = 2 + 0 = 2
  k=2: ReLU(1) + ReLU(-5) = 1 + 0 = 1
  k=3: ReLU(0) + ReLU(-6) = 0 + 0 = 0
  Total: 3 + 2·(2+1) = 3 + 6 = 9 = 3² ✓

For s = -3:
  ReLU(-3) + ReLU(3) = 0 + 3 = 3
  k=1: ReLU(-4) + ReLU(2) = 0 + 2 = 2
  k=2: ReLU(-5) + ReLU(1) = 0 + 1 = 1
  Total: 3 + 2·(2+1) = 9 ✓

For s = 2:
  ReLU(2) + ReLU(-2) = 2
  k=1: ReLU(1) + ReLU(-3) = 1
  k=2: ReLU(0) + ReLU(-4) = 0
  Total: 2 + 2·1 = 4 = 2² ✓
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import os
from datetime import datetime


def pwl_square(x: torch.Tensor, N: int = 32) -> torch.Tensor:
    """
    Compute x² using the correct ReLU decomposition:
    x² = ReLU(x) + ReLU(-x) + 2·Σ_{k=1}^{N} [ReLU(x-k) + ReLU(-x-k)]
    """
    # |x| term
    result = F.relu(x) + F.relu(-x)
    # Summation terms
    for k in range(1, N):
        result = result + 2.0 * (F.relu(x - k) + F.relu(-x - k))
    return result


def mul_via_squares(a: torch.Tensor, b: torch.Tensor, N: int = 32) -> torch.Tensor:
    """a * b = ((a+b)² - (a-b)²) / 4"""
    return (pwl_square(a + b, N) - pwl_square(a - b, N)) / 4.0


class CompiledMulFFN(nn.Module):
    """
    Single FFN layer that computes a * b via compiled weights.
    
    Hidden units:
      - 2 units for |a+b| (the k=0 / base term)
      - 2 units for |a-b|
      - 2*(N-1) units for Σ ReLU((a+b)-k) + ReLU(-(a+b)-k), k=1..N-1
      - 2*(N-1) units for Σ ReLU((a-b)-k) + ReLU(-(a-b)-k), k=1..N-1
    Total: 4 + 4*(N-1) = 4*N hidden units
    """
    
    def __init__(self, d_model: int, src_a: int, src_b: int, dst: int, N: int = 32):
        super().__init__()
        d_hidden = 4 * N
        
        self.W1 = nn.Parameter(torch.zeros(d_hidden, d_model), requires_grad=False)
        self.b1 = nn.Parameter(torch.zeros(d_hidden), requires_grad=False)
        self.W2 = nn.Parameter(torch.zeros(d_model, d_hidden), requires_grad=False)
        self.b2 = nn.Parameter(torch.zeros(d_model), requires_grad=False)
        
        h = 0
        
        # --- (a+b)² terms ---
        # k=0: coeff = 1, contributes 1/4 to final result
        # ReLU(a+b)
        self.W1[h, src_a] = 1.0
        self.W1[h, src_b] = 1.0
        self.W2[dst, h] = 1.0 / 4.0
        h += 1
        # ReLU(-(a+b))
        self.W1[h, src_a] = -1.0
        self.W1[h, src_b] = -1.0
        self.W2[dst, h] = 1.0 / 4.0
        h += 1
        
        # k=1..N-1: coeff = 2, contributes 2/4 = 0.5 to final result
        for k in range(1, N):
            # ReLU((a+b) - k)
            self.W1[h, src_a] = 1.0
            self.W1[h, src_b] = 1.0
            self.b1[h] = -float(k)
            self.W2[dst, h] = 2.0 / 4.0
            h += 1
            # ReLU(-(a+b) - k)
            self.W1[h, src_a] = -1.0
            self.W1[h, src_b] = -1.0
            self.b1[h] = -float(k)
            self.W2[dst, h] = 2.0 / 4.0
            h += 1
        
        # --- -(a-b)² terms (subtracted) ---
        # k=0
        self.W1[h, src_a] = 1.0
        self.W1[h, src_b] = -1.0
        self.W2[dst, h] = -1.0 / 4.0
        h += 1
        self.W1[h, src_a] = -1.0
        self.W1[h, src_b] = 1.0
        self.W2[dst, h] = -1.0 / 4.0
        h += 1
        
        # k=1..N-1
        for k in range(1, N):
            self.W1[h, src_a] = 1.0
            self.W1[h, src_b] = -1.0
            self.b1[h] = -float(k)
            self.W2[dst, h] = -2.0 / 4.0
            h += 1
            self.W1[h, src_a] = -1.0
            self.W1[h, src_b] = 1.0
            self.b1[h] = -float(k)
            self.W2[dst, h] = -2.0 / 4.0
            h += 1
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(x @ self.W1.T + self.b1)
        return h @ self.W2.T + self.b2


def run_experiments():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = '/workspace/autoresearch/logs'
    os.makedirs(log_dir, exist_ok=True)
    
    print("=" * 60)
    print("EXPERIMENT: MUL v2 — Correct PWL x²")
    print("=" * 60)
    
    results = {'timestamp': timestamp, 'tests': {}}
    
    # Test 1: PWL square verification
    print("\n[Test 1] PWL x² for integers -15 to 15...")
    all_correct = True
    for x_val in range(-15, 16):
        computed = pwl_square(torch.tensor(float(x_val)), N=32).item()
        expected = x_val ** 2
        err = abs(computed - expected)
        if err > 0.01:
            print(f"  ✗ {x_val}² = {computed} (expected {expected}, err={err})")
            all_correct = False
    if all_correct:
        print("  ✓ All 31 values exact")
    results['tests']['pwl_square'] = {'pass': all_correct}
    
    # Test 2: MUL function
    print("\n[Test 2] Multiplication via difference of squares...")
    mul_cases = [
        (3, 5, 15), (0, 7, 0), (1, 1, 1), (4, 4, 16),
        (7, 8, 56), (2, 15, 30), (10, 10, 100), (15, 15, 225),
        (6, 9, 54), (0, 0, 0),
        (-3, 5, -15), (3, -5, -15), (-3, -5, 15),
        (1, -1, -1), (-7, -8, 56), (12, -3, -36),
    ]
    
    fn_results = []
    for a, b, expected in mul_cases:
        computed = mul_via_squares(torch.tensor(float(a)), torch.tensor(float(b)), N=32).item()
        err = abs(computed - expected)
        sym = '✓' if err < 0.01 else '✗'
        print(f"  {sym} {a} × {b} = {round(computed, 4)} (expected {expected}, err={round(err, 6)})")
        fn_results.append({'correct': err < 0.01})
    
    fn_pass = all(r['correct'] for r in fn_results)
    results['tests']['mul_function'] = {'pass': fn_pass, 'correct': sum(1 for r in fn_results if r['correct']), 'total': len(fn_results)}
    
    # Test 3: Compiled FFN
    print("\n[Test 3] Compiled MUL FFN...")
    d_model = 8
    ffn = CompiledMulFFN(d_model=d_model, src_a=0, src_b=1, dst=2, N=32)
    
    ffn_results = []
    for a, b, expected in mul_cases:
        x = torch.zeros(1, d_model)
        x[0, 0] = float(a)
        x[0, 1] = float(b)
        out = ffn(x)
        computed = out[0, 2].item()
        err = abs(computed - expected)
        sym = '✓' if err < 0.01 else '✗'
        print(f"  {sym} {a} × {b} = {round(computed, 4)} (expected {expected}, err={round(err, 6)})")
        ffn_results.append({'correct': err < 0.01})
    
    ffn_pass = all(r['correct'] for r in ffn_results)
    results['tests']['mul_ffn'] = {'pass': ffn_pass, 'correct': sum(1 for r in ffn_results if r['correct']), 'total': len(ffn_results)}
    
    # Test 4: Batch
    print("\n[Test 4] Batched 4×8 sequence...")
    x_batch = torch.zeros(4, 8, d_model)
    expected_all = []
    for bi in range(4):
        for si in range(8):
            a = (bi * 8 + si) % 13
            bv = (bi + si * 3) % 11
            x_batch[bi, si, 0] = float(a)
            x_batch[bi, si, 1] = float(bv)
            expected_all.append(a * bv)
    
    out_batch = ffn(x_batch)
    batch_ok = 0
    max_err = 0
    for idx, expected in enumerate(expected_all):
        bi, si = idx // 8, idx % 8
        got = out_batch[bi, si, 2].item()
        err = abs(got - expected)
        max_err = max(max_err, err)
        if err < 0.01:
            batch_ok += 1
    
    print(f"  {batch_ok}/{len(expected_all)} correct, max error: {round(max_err, 6)}")
    results['tests']['batched'] = {'pass': batch_ok == len(expected_all), 'correct': batch_ok, 'total': len(expected_all)}
    
    # Test 5: 17 × 23 = 391 (the LLaDA test!)
    print("\n[Test 5] The LLaDA benchmark: 17 × 23...")
    x = torch.zeros(1, d_model)
    x[0, 0] = 17.0
    x[0, 1] = 23.0
    ffn_big = CompiledMulFFN(d_model=d_model, src_a=0, src_b=1, dst=2, N=48)  # Need N > 17+23=40
    out = ffn_big(x)
    computed = out[0, 2].item()
    err = abs(computed - 391)
    print(f"  {'✓' if err < 0.01 else '✗'} 17 × 23 = {round(computed, 4)} (expected 391, err={round(err, 6)})")
    results['tests']['llada_benchmark'] = {'pass': err < 0.01, 'computed': round(computed, 4), 'expected': 391}
    
    # Summary
    print("\n" + "=" * 60)
    overall = all(t['pass'] for t in results['tests'].values())
    print(f"OVERALL: {'ALL MUL TESTS VALIDATED ✓' if overall else 'SOME TESTS FAILED'}")
    print("=" * 60)
    
    results['overall_pass'] = overall
    log_path = f"{log_dir}/{timestamp}_mul_v2.json"
    with open(log_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {log_path}")


if __name__ == '__main__':
    run_experiments()
