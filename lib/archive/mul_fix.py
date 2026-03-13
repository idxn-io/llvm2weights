"""
Fix for MUL: Piecewise-linear x² via ReLU

The identity: a*b = ((a+b)² - (a-b)²) / 4

For x² via ReLU, the correct decomposition is:
  x² = Σ_{k=0}^{N-1} (2k+1) · ReLU(x - k)  for x ≥ 0

This works because:
  For integer x=n: Σ_{k=0}^{n-1} (2k+1) = n²

For general x (possibly negative):
  x² = Σ_{k=0}^{N-1} (2k+1) · [ReLU(x - k) + ReLU(-x - k)]

Let's verify this is correct before using it in the full compiler.

Bug in v1: The (a-b)² terms were wrong. Let me rewrite from scratch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import os
from datetime import datetime


def pwl_square(x: torch.Tensor, N: int = 32) -> torch.Tensor:
    """
    Compute x² using piecewise-linear ReLU decomposition.
    
    x² = Σ_{k=0}^{N-1} (2k+1) · [ReLU(x - k) + ReLU(-x - k)]
    
    Exact for integer |x| < N.
    """
    result = torch.zeros_like(x)
    for k in range(N):
        coeff = 2 * k + 1
        result = result + coeff * (F.relu(x - k) + F.relu(-x - k))
    return result


def mul_via_squares(a: torch.Tensor, b: torch.Tensor, N: int = 32) -> torch.Tensor:
    """
    Compute a * b = ((a+b)² - (a-b)²) / 4
    using piecewise-linear x² approximation.
    """
    sq_plus = pwl_square(a + b, N)
    sq_minus = pwl_square(a - b, N)
    return (sq_plus - sq_minus) / 4.0


class CompiledMulFFN(nn.Module):
    """
    FFN that computes a * b via compiled weights.
    
    Uses 4*N hidden units:
      - N units for (a+b)² positive part
      - N units for (a+b)² negative part  
      - N units for (a-b)² positive part
      - N units for (a-b)² negative part
    
    where each unit computes (2k+1) · ReLU(±(a±b) - k)
    """
    
    def __init__(self, d_model: int, src_a: int, src_b: int, dst: int, N: int = 32):
        super().__init__()
        d_hidden = 4 * N
        
        self.W1 = nn.Parameter(torch.zeros(d_hidden, d_model), requires_grad=False)
        self.b1 = nn.Parameter(torch.zeros(d_hidden), requires_grad=False)
        self.W2 = nn.Parameter(torch.zeros(d_model, d_hidden), requires_grad=False)
        self.b2 = nn.Parameter(torch.zeros(d_model), requires_grad=False)
        
        h = 0
        for k in range(N):
            coeff = (2 * k + 1) / 4.0  # Pre-divide by 4
            
            # (a+b)² positive part: ReLU(a + b - k)
            self.W1[h, src_a] = 1.0
            self.W1[h, src_b] = 1.0
            self.b1[h] = -float(k)
            self.W2[dst, h] = coeff
            h += 1
            
            # (a+b)² negative part: ReLU(-(a+b) - k) = ReLU(-a - b - k)
            self.W1[h, src_a] = -1.0
            self.W1[h, src_b] = -1.0
            self.b1[h] = -float(k)
            self.W2[dst, h] = coeff
            h += 1
            
            # -(a-b)² positive part: ReLU(a - b - k) with NEGATIVE coeff
            self.W1[h, src_a] = 1.0
            self.W1[h, src_b] = -1.0
            self.b1[h] = -float(k)
            self.W2[dst, h] = -coeff
            h += 1
            
            # -(a-b)² negative part: ReLU(-(a-b) - k) = ReLU(-a + b - k) with NEGATIVE coeff
            self.W1[h, src_a] = -1.0
            self.W1[h, src_b] = 1.0
            self.b1[h] = -float(k)
            self.W2[dst, h] = -coeff
            h += 1
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(x @ self.W1.T + self.b1)
        return h @ self.W2.T + self.b2


def run_experiments():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = '/workspace/autoresearch/logs'
    os.makedirs(log_dir, exist_ok=True)
    
    print("=" * 60)
    print("EXPERIMENT: MUL via Piecewise-Linear x² (Fixed)")
    print("=" * 60)
    
    results = {'timestamp': timestamp, 'tests': {}}
    
    # Test 1: Verify pwl_square function directly
    print("\n[Test 1] PWL x² verification...")
    sq_results = []
    for x_val in range(-15, 16):
        computed = pwl_square(torch.tensor(float(x_val)), N=32).item()
        expected = x_val ** 2
        err = abs(computed - expected)
        sq_results.append({'x': x_val, 'expected': expected, 'got': round(computed, 4), 'error': round(err, 6)})
        if err > 0.01:
            print(f"  ✗ {x_val}² = {round(computed, 4)} (expected {expected})")
    
    sq_pass = all(r['error'] < 0.01 for r in sq_results)
    print(f"  {'✓ All 31 squares exact' if sq_pass else '✗ Some squares wrong'}")
    results['tests']['pwl_square'] = {'pass': sq_pass, 'details': sq_results}
    
    # Test 2: mul_via_squares function
    print("\n[Test 2] MUL via difference of squares...")
    mul_cases = [
        (3, 5), (0, 7), (1, 1), (4, 4), (7, 8), (2, 15),
        (10, 10), (15, 15), (6, 9), (0, 0),
        (-3, 5), (3, -5), (-3, -5),  # Signed
        (1, -1), (-7, -8), (12, -3),
    ]
    
    mul_results = []
    for a, b in mul_cases:
        computed = mul_via_squares(torch.tensor(float(a)), torch.tensor(float(b)), N=32).item()
        expected = a * b
        err = abs(computed - expected)
        sym = '✓' if err < 0.01 else '✗'
        print(f"  {sym} {a} × {b} = {round(computed, 4)} (expected {expected}, err={round(err, 6)})")
        mul_results.append({'a': a, 'b': b, 'expected': expected, 'got': round(computed, 4), 'error': round(err, 6), 'correct': err < 0.01})
    
    mul_pass = all(r['correct'] for r in mul_results)
    results['tests']['mul_function'] = {'pass': mul_pass, 'correct': sum(1 for r in mul_results if r['correct']), 'total': len(mul_results)}
    
    # Test 3: Compiled FFN version
    print("\n[Test 3] Compiled MUL FFN...")
    d_model = 8
    ffn = CompiledMulFFN(d_model=d_model, src_a=0, src_b=1, dst=2, N=32)
    
    ffn_results = []
    for a, b in mul_cases:
        x = torch.zeros(1, d_model)
        x[0, 0] = float(a)
        x[0, 1] = float(b)
        out = ffn(x)
        computed = out[0, 2].item()
        expected = a * b
        err = abs(computed - expected)
        sym = '✓' if err < 0.01 else '✗'
        print(f"  {sym} {a} × {b} = {round(computed, 4)} (expected {expected}, err={round(err, 6)})")
        ffn_results.append({'a': a, 'b': b, 'expected': expected, 'got': round(computed, 4), 'error': round(err, 6), 'correct': err < 0.01})
    
    ffn_pass = all(r['correct'] for r in ffn_results)
    results['tests']['mul_ffn'] = {'pass': ffn_pass, 'correct': sum(1 for r in ffn_results if r['correct']), 'total': len(ffn_results)}
    
    # Test 4: Hidden unit count / efficiency
    print("\n[Test 4] Efficiency analysis...")
    for N in [8, 16, 32]:
        units = 4 * N
        max_exact = N - 1
        print(f"  N={N}: {units} hidden units, exact for |inputs| < {max_exact}")
    
    # Test 5: Batch + sequence dimension
    print("\n[Test 5] Batched sequence execution...")
    batch_size = 4
    seq_len = 8
    x_batch = torch.zeros(batch_size, seq_len, d_model)
    
    # Fill with different multiplication problems per position
    expected_results = []
    for b_idx in range(batch_size):
        for s_idx in range(seq_len):
            a = (b_idx * seq_len + s_idx) % 13
            b_val = (b_idx + s_idx * 3) % 11
            x_batch[b_idx, s_idx, 0] = float(a)
            x_batch[b_idx, s_idx, 1] = float(b_val)
            expected_results.append((b_idx, s_idx, a, b_val, a * b_val))
    
    out_batch = ffn(x_batch)
    
    batch_correct = 0
    batch_total = len(expected_results)
    max_err = 0
    for b_idx, s_idx, a, b_val, expected in expected_results:
        got = out_batch[b_idx, s_idx, 2].item()
        err = abs(got - expected)
        max_err = max(max_err, err)
        if err < 0.01:
            batch_correct += 1
    
    print(f"  {batch_correct}/{batch_total} correct (max error: {round(max_err, 6)})")
    results['tests']['batched'] = {'correct': batch_correct, 'total': batch_total, 'max_error': round(max_err, 6), 'pass': batch_correct == batch_total}
    
    # Summary
    print("\n" + "=" * 60)
    overall = all(t['pass'] for t in results['tests'].values())
    print(f"OVERALL: {'ALL MUL TESTS VALIDATED ✓' if overall else 'SOME TESTS FAILED'}")
    print("=" * 60)
    
    results['overall_pass'] = overall
    
    log_path = f"{log_dir}/{timestamp}_mul_fix.json"
    with open(log_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {log_path}")


if __name__ == '__main__':
    run_experiments()
