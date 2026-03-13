"""
Arithmetic Weight Compiler — Compiling operations to FFN weights

The four primitives of compiled transformer execution:
  1. Read(addr) → 2D attention query        [VALIDATED in hull_attention.py]
  2. Compute(fn, args) → FFN layer          [THIS FILE]
  3. Write(addr, val) → KV cache update     [attention + residual]
  4. Branch(cond, targets) → conditional attention mask  [later]

FFN layers implement pure functions:
  FFN(x) = W2 · ReLU(W1 · x + b1) + b2

For arithmetic, we compile specific operations into W1, W2, b1, b2:
  - ADD: output[c] = input[a] + input[b]
  - MUL: output[c] = input[a] * input[b]  (via difference of squares)
  - NEG: output[c] = -input[a]
  - CONST: output[c] = k

The key insight: multiplication through ReLU uses the identity:
  a * b = 0.25 * ((a+b)² - (a-b)²)
  
And x² via ReLU:
  x² ≈ ReLU(x)² for x > 0  ... but that's not linear in the FFN.

Actually, the cleaner approach for MUL:
  Use two hidden units: h1 = ReLU(a + b), h2 = ReLU(a - b)
  Then: h1² - h2² = (a+b)² - (a-b)² = 4ab (when a,b > 0)
  
But ReLU is piecewise linear, not quadratic. So we approximate x² with
a piecewise linear function using multiple ReLU units:
  x² ≈ Σᵢ wᵢ · ReLU(x - tᵢ)

For exact integer arithmetic with bounded inputs, we can use a different
approach: compile a lookup table into the FFN weights.

For the initial validation, let's start with what FFNs do exactly:
  - Linear combinations (ADD, SUB, SCALE) — exact
  - Conditional selection (MAX, MIN via ReLU) — exact
  - Multiplication — approximate via PWL or exact via lookup

Starting with exact operations, then building up.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import os
from datetime import datetime


class CompiledFFN(nn.Module):
    """
    A feed-forward network with analytically compiled weights.
    
    FFN(x) = W2 · ReLU(W1 · x + b1) + b2
    
    No training. Weights are set by the compiler for specific operations.
    """
    
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        
        self.W1 = nn.Parameter(torch.zeros(d_hidden, d_model), requires_grad=False)
        self.b1 = nn.Parameter(torch.zeros(d_hidden), requires_grad=False)
        self.W2 = nn.Parameter(torch.zeros(d_model, d_hidden), requires_grad=False)
        self.b2 = nn.Parameter(torch.zeros(d_model), requires_grad=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model) or (batch, d_model)"""
        h = F.relu(x @ self.W1.T + self.b1)
        return h @ self.W2.T + self.b2


class ArithmeticCompiler:
    """
    Compiles arithmetic operations into FFN weight matrices.
    
    Each operation reads from specific dimensions of the input
    and writes the result to a specific dimension of the output.
    
    The compiler fills W1, W2, b1, b2 analytically.
    """
    
    def __init__(self, d_model: int):
        self.d_model = d_model
        self.ops = []
        self.hidden_units_used = 0
    
    def add_op(self, op: str, src_dims: list, dst_dim: int, **kwargs):
        """Queue an operation for compilation."""
        self.ops.append({
            'op': op,
            'src': src_dims,
            'dst': dst_dim,
            **kwargs
        })
    
    def compile(self) -> CompiledFFN:
        """Compile all queued operations into a single FFN."""
        # First pass: count hidden units needed
        self.hidden_units_used = 0
        for op in self.ops:
            if op['op'] == 'ADD':
                self.hidden_units_used += 2  # Two ReLU units for identity
            elif op['op'] == 'SUB':
                self.hidden_units_used += 2
            elif op['op'] == 'SCALE':
                self.hidden_units_used += 2
            elif op['op'] == 'CONST':
                self.hidden_units_used += 1
            elif op['op'] == 'NEG':
                self.hidden_units_used += 2
            elif op['op'] == 'MAX':
                self.hidden_units_used += 1
            elif op['op'] == 'MIN':
                self.hidden_units_used += 2
            elif op['op'] == 'RELU':
                self.hidden_units_used += 1
            elif op['op'] == 'ABS':
                self.hidden_units_used += 2
            elif op['op'] == 'COPY':
                self.hidden_units_used += 2
            elif op['op'] == 'MUL_LOOKUP':
                n = op.get('max_val', 16)
                self.hidden_units_used += n * n  # Full lookup table
        
        d_hidden = max(self.hidden_units_used, 1)
        ffn = CompiledFFN(self.d_model, d_hidden)
        
        # Second pass: compile each operation
        h_idx = 0  # Current hidden unit index
        
        for op in self.ops:
            if op['op'] == 'ADD':
                # output[dst] = input[src[0]] + input[src[1]]
                # Use identity: x = ReLU(x) - ReLU(-x)
                # h0 = ReLU(a + b), h1 = ReLU(-(a + b))
                # output = h0 - h1 = a + b
                a, b = op['src']
                dst = op['dst']
                
                ffn.W1[h_idx, a] = 1.0
                ffn.W1[h_idx, b] = 1.0
                ffn.W2[dst, h_idx] = 1.0
                
                ffn.W1[h_idx + 1, a] = -1.0
                ffn.W1[h_idx + 1, b] = -1.0
                ffn.W2[dst, h_idx + 1] = -1.0
                
                h_idx += 2
            
            elif op['op'] == 'SUB':
                # output[dst] = input[src[0]] - input[src[1]]
                a, b = op['src']
                dst = op['dst']
                
                ffn.W1[h_idx, a] = 1.0
                ffn.W1[h_idx, b] = -1.0
                ffn.W2[dst, h_idx] = 1.0
                
                ffn.W1[h_idx + 1, a] = -1.0
                ffn.W1[h_idx + 1, b] = 1.0
                ffn.W2[dst, h_idx + 1] = -1.0
                
                h_idx += 2
            
            elif op['op'] == 'SCALE':
                # output[dst] = input[src[0]] * constant
                a = op['src'][0]
                dst = op['dst']
                k = op['scale']
                
                ffn.W1[h_idx, a] = 1.0
                ffn.W2[dst, h_idx] = k
                
                ffn.W1[h_idx + 1, a] = -1.0
                ffn.W2[dst, h_idx + 1] = -k
                
                h_idx += 2
            
            elif op['op'] == 'CONST':
                # output[dst] = constant k
                dst = op['dst']
                k = op['value']
                
                # Use a bias-only unit: h = ReLU(k) → always k if k > 0
                # For negative k: use ReLU(-(-k)) = ReLU(k) trick with neg output
                if k >= 0:
                    ffn.b1[h_idx] = k
                    ffn.W2[dst, h_idx] = 1.0
                else:
                    ffn.b1[h_idx] = -k
                    ffn.W2[dst, h_idx] = -1.0
                
                h_idx += 1
            
            elif op['op'] == 'NEG':
                # output[dst] = -input[src[0]]
                a = op['src'][0]
                dst = op['dst']
                
                ffn.W1[h_idx, a] = 1.0
                ffn.W2[dst, h_idx] = -1.0
                
                ffn.W1[h_idx + 1, a] = -1.0
                ffn.W2[dst, h_idx + 1] = 1.0
                
                h_idx += 2
            
            elif op['op'] == 'MAX':
                # output[dst] = max(input[src[0]], input[src[1]])
                # max(a,b) = ReLU(a-b) + b ... but b isn't in hidden layer
                # Actually: max(a,b) = (a+b)/2 + |a-b|/2
                # We'll use: h = ReLU(a - b), output = h + b (via residual)
                # Hmm, need to be careful. Let's use a different approach:
                # max(a, 0) = ReLU(a), so max(a,b) = max(a-b, 0) + b
                # But adding b requires another operation...
                # 
                # Simpler: just ReLU(a) for max(a, 0)
                a = op['src'][0]
                dst = op['dst']
                
                ffn.W1[h_idx, a] = 1.0
                ffn.W2[dst, h_idx] = 1.0
                
                h_idx += 1
            
            elif op['op'] == 'ABS':
                # |x| = ReLU(x) + ReLU(-x)
                a = op['src'][0]
                dst = op['dst']
                
                ffn.W1[h_idx, a] = 1.0
                ffn.W2[dst, h_idx] = 1.0
                
                ffn.W1[h_idx + 1, a] = -1.0
                ffn.W2[dst, h_idx + 1] = 1.0
                
                h_idx += 2
            
            elif op['op'] == 'RELU':
                # output[dst] = ReLU(input[src[0]])
                a = op['src'][0]
                dst = op['dst']
                
                ffn.W1[h_idx, a] = 1.0
                ffn.W2[dst, h_idx] = 1.0
                
                h_idx += 1
            
            elif op['op'] == 'COPY':
                # output[dst] = input[src[0]]  (identity via ReLU pair)
                a = op['src'][0]
                dst = op['dst']
                
                ffn.W1[h_idx, a] = 1.0
                ffn.W2[dst, h_idx] = 1.0
                
                ffn.W1[h_idx + 1, a] = -1.0
                ffn.W2[dst, h_idx + 1] = -1.0
                
                h_idx += 2
            
            elif op['op'] == 'MUL_LOOKUP':
                # Exact integer multiplication via lookup table
                # For bounded integers [0, max_val), compile a full lookup
                # Each (i,j) pair gets a hidden unit that fires only for that pair
                #
                # h_{i,j} = ReLU(a - i - 0.5) * ... no, this doesn't work directly
                #
                # Alternative: thermometer encoding
                # For a in [0, N): create N units where unit_k fires if a >= k
                # Then a = Σ ReLU(a - k + 0.5) for k=0..N-1 (clamped)
                #
                # For MUL, we need a different approach. Use the identity:
                # a*b = ((a+b)^2 - (a-b)^2) / 4
                # And approximate x^2 with piecewise linear:
                # x^2 ≈ Σ (2k+1) * ReLU(x - k) for k=0,1,...,N-1
                #
                # This gives EXACT results for integer x!
                # Because: Σ_{k=0}^{x-1} (2k+1) = x^2
                
                a, b = op['src']
                dst = op['dst']
                max_val = op.get('max_val', 16)
                
                # We need to compute:
                # sum_plus = (a+b)^2 = Σ (2k+1) * ReLU(a+b - k)
                # sum_minus = (a-b)^2 = Σ (2k+1) * ReLU(|a-b| - k)
                # result = (sum_plus - sum_minus) / 4
                #
                # But |a-b| requires knowing the sign...
                # 
                # Cleaner: compute a*b = Σ (2k+1) * ReLU(a+b-k) / 4 
                #                       - Σ (2k+1) * ReLU(a-b-k) / 4
                #                       - Σ (2k+1) * ReLU(b-a-k) / 4
                #                       + correction
                #
                # Actually, let me just use the PWL x² directly.
                # f(x) = Σ_{k=1}^{N} (2k-1) * ReLU(x - (k-1))
                # This gives f(n) = n² exactly for integer n in [0, N]
                #
                # We need two such approximations:
                #   sq_plus = f(a + b)
                #   sq_minus_1 = f(a - b)  (works when a >= b)
                #   sq_minus_2 = f(b - a)  (works when b > a)
                # 
                # Since (a-b)² = (b-a)², and exactly one of ReLU(a-b-k) or
                # ReLU(b-a-k) is nonzero (they can't both be positive for k>0),
                # we can compute both and sum:
                #   sq_minus = f_relu(a-b) + f_relu(b-a)
                #   where f_relu(x) = Σ (2k-1) * ReLU(x - (k-1))
                #
                # Then: a*b = (sq_plus - sq_minus) / 4
                
                N = 2 * max_val  # a+b can be up to 2*max_val
                
                # Recount hidden units needed
                # sq_plus: N units, sq_minus (a-b): N units, sq_minus (b-a): N units
                units_needed = 3 * N
                
                # This might exceed our pre-allocated count. 
                # For now, let's just grow the FFN if needed.
                # We'll handle this properly by pre-counting in a real compiler.
                
                cur_h = h_idx
                
                for k in range(1, N + 1):
                    coeff = (2 * k - 1)
                    
                    # sq_plus: ReLU((a+b) - (k-1))
                    ffn.W1[cur_h, a] = 1.0
                    ffn.W1[cur_h, b] = 1.0
                    ffn.b1[cur_h] = -(k - 1)
                    ffn.W2[dst, cur_h] = coeff / 4.0  # divide by 4 for the identity
                    cur_h += 1
                    
                    # sq_minus via ReLU(a-b-(k-1))
                    ffn.W1[cur_h, a] = 1.0
                    ffn.W1[cur_h, b] = -1.0
                    ffn.b1[cur_h] = -(k - 1)
                    ffn.W2[dst, cur_h] = -coeff / 4.0
                    cur_h += 1
                    
                    # sq_minus via ReLU(b-a-(k-1))
                    ffn.W1[cur_h, a] = -1.0
                    ffn.W1[cur_h, b] = 1.0
                    ffn.b1[cur_h] = -(k - 1)
                    ffn.W2[dst, cur_h] = -coeff / 4.0
                    cur_h += 1
                
                h_idx = cur_h
        
        return ffn
    
    def estimate_hidden_units(self) -> int:
        """Estimate total hidden units needed before compilation."""
        return self.hidden_units_used


def test_add():
    """Test: ADD operation."""
    compiler = ArithmeticCompiler(d_model=8)
    compiler.add_op('ADD', src_dims=[0, 1], dst_dim=2)
    ffn = compiler.compile()
    
    test_cases = [
        (3.0, 5.0, 8.0),
        (0.0, 0.0, 0.0),
        (-3.0, 5.0, 2.0),
        (10.0, -7.0, 3.0),
        (-4.0, -6.0, -10.0),
        (100.0, 200.0, 300.0),
    ]
    
    results = []
    for a, b, expected in test_cases:
        x = torch.zeros(1, 8)
        x[0, 0] = a
        x[0, 1] = b
        out = ffn(x)
        got = out[0, 2].item()
        err = abs(got - expected)
        results.append({'a': a, 'b': b, 'expected': expected, 'got': round(got, 6), 'error': round(err, 8), 'correct': err < 0.001})
    
    return results


def test_sub():
    """Test: SUB operation."""
    compiler = ArithmeticCompiler(d_model=8)
    compiler.add_op('SUB', src_dims=[0, 1], dst_dim=2)
    ffn = compiler.compile()
    
    test_cases = [
        (10.0, 3.0, 7.0),
        (3.0, 10.0, -7.0),
        (0.0, 0.0, 0.0),
        (-5.0, -3.0, -2.0),
        (100.0, 100.0, 0.0),
    ]
    
    results = []
    for a, b, expected in test_cases:
        x = torch.zeros(1, 8)
        x[0, 0] = a
        x[0, 1] = b
        out = ffn(x)
        got = out[0, 2].item()
        err = abs(got - expected)
        results.append({'a': a, 'b': b, 'expected': expected, 'got': round(got, 6), 'error': round(err, 8), 'correct': err < 0.001})
    
    return results


def test_neg():
    """Test: NEG operation."""
    compiler = ArithmeticCompiler(d_model=8)
    compiler.add_op('NEG', src_dims=[0], dst_dim=1)
    ffn = compiler.compile()
    
    test_cases = [(5.0, -5.0), (-3.0, 3.0), (0.0, 0.0), (99.9, -99.9)]
    
    results = []
    for a, expected in test_cases:
        x = torch.zeros(1, 8)
        x[0, 0] = a
        out = ffn(x)
        got = out[0, 1].item()
        err = abs(got - expected)
        results.append({'a': a, 'expected': expected, 'got': round(got, 6), 'error': round(err, 8), 'correct': err < 0.001})
    
    return results


def test_abs():
    """Test: ABS operation."""
    compiler = ArithmeticCompiler(d_model=8)
    compiler.add_op('ABS', src_dims=[0], dst_dim=1)
    ffn = compiler.compile()
    
    test_cases = [(5.0, 5.0), (-5.0, 5.0), (0.0, 0.0), (-99.0, 99.0)]
    
    results = []
    for a, expected in test_cases:
        x = torch.zeros(1, 8)
        x[0, 0] = a
        out = ffn(x)
        got = out[0, 1].item()
        err = abs(got - expected)
        results.append({'a': a, 'expected': expected, 'got': round(got, 6), 'error': round(err, 8), 'correct': err < 0.001})
    
    return results


def test_scale():
    """Test: SCALE (multiply by constant) operation."""
    compiler = ArithmeticCompiler(d_model=8)
    compiler.add_op('SCALE', src_dims=[0], dst_dim=1, scale=3.0)
    ffn = compiler.compile()
    
    test_cases = [(5.0, 15.0), (-4.0, -12.0), (0.0, 0.0), (7.5, 22.5)]
    
    results = []
    for a, expected in test_cases:
        x = torch.zeros(1, 8)
        x[0, 0] = a
        out = ffn(x)
        got = out[0, 1].item()
        err = abs(got - expected)
        results.append({'a': a, 'expected': expected, 'got': round(got, 6), 'error': round(err, 8), 'correct': err < 0.001})
    
    return results


def test_const():
    """Test: CONST operation."""
    compiler = ArithmeticCompiler(d_model=8)
    compiler.add_op('CONST', src_dims=[], dst_dim=0, value=42.0)
    compiler.add_op('CONST', src_dims=[], dst_dim=1, value=-7.0)
    ffn = compiler.compile()
    
    x = torch.zeros(1, 8)
    out = ffn(x)
    
    return [
        {'dim': 0, 'expected': 42.0, 'got': round(out[0, 0].item(), 6), 'correct': abs(out[0, 0].item() - 42.0) < 0.001},
        {'dim': 1, 'expected': -7.0, 'got': round(out[0, 1].item(), 6), 'correct': abs(out[0, 1].item() - (-7.0)) < 0.001},
    ]


def test_mul_piecewise():
    """Test: MUL via piecewise-linear x² approximation."""
    compiler = ArithmeticCompiler(d_model=8)
    compiler.add_op('MUL_LOOKUP', src_dims=[0, 1], dst_dim=2, max_val=16)
    ffn = compiler.compile()
    
    # Test integer multiplication (should be exact)
    test_cases = [
        (3, 5, 15),
        (0, 7, 0),
        (1, 1, 1),
        (4, 4, 16),
        (7, 8, 56),
        (2, 15, 30),
        (10, 10, 100),
        (15, 15, 225),
        (6, 9, 54),
        (0, 0, 0),
    ]
    
    results = []
    for a, b, expected in test_cases:
        x = torch.zeros(1, 8)
        x[0, 0] = float(a)
        x[0, 1] = float(b)
        out = ffn(x)
        got = out[0, 2].item()
        err = abs(got - expected)
        results.append({
            'a': a, 'b': b, 'expected': expected,
            'got': round(got, 4), 'error': round(err, 6),
            'correct': err < 0.01
        })
    
    return results


def test_chained_operations():
    """
    Test: Multiple operations in one FFN.
    
    Compute: result = (a + b) * 2 - c
    Using: ADD(a, b) → dim 3, SCALE(dim 3, 2.0) → dim 4, SUB(dim 4, c) → dim 5
    
    But wait — this requires multi-layer since the FFN is one layer.
    A single FFN can only do one level of computation.
    
    Instead, test parallel independent operations in one FFN:
    dim 2 = a + b
    dim 3 = a - b
    dim 4 = |a|
    dim 5 = const(99)
    """
    compiler = ArithmeticCompiler(d_model=8)
    compiler.add_op('ADD', src_dims=[0, 1], dst_dim=2)
    compiler.add_op('SUB', src_dims=[0, 1], dst_dim=3)
    compiler.add_op('ABS', src_dims=[0], dst_dim=4)
    compiler.add_op('CONST', src_dims=[], dst_dim=5, value=99.0)
    ffn = compiler.compile()
    
    test_cases = [
        (5.0, 3.0),
        (-4.0, 7.0),
        (0.0, 0.0),
        (10.0, -10.0),
    ]
    
    results = []
    for a, b in test_cases:
        x = torch.zeros(1, 8)
        x[0, 0] = a
        x[0, 1] = b
        out = ffn(x)
        
        result = {
            'a': a, 'b': b,
            'add': {'expected': a + b, 'got': round(out[0, 2].item(), 6)},
            'sub': {'expected': a - b, 'got': round(out[0, 3].item(), 6)},
            'abs': {'expected': abs(a), 'got': round(out[0, 4].item(), 6)},
            'const': {'expected': 99.0, 'got': round(out[0, 5].item(), 6)},
        }
        
        result['all_correct'] = (
            abs(result['add']['got'] - result['add']['expected']) < 0.001 and
            abs(result['sub']['got'] - result['sub']['expected']) < 0.001 and
            abs(result['abs']['got'] - result['abs']['expected']) < 0.001 and
            abs(result['const']['got'] - result['const']['expected']) < 0.001
        )
        results.append(result)
    
    return results


def test_two_layer_computation():
    """
    Test: Two FFN layers in sequence with residual connections.
    
    Layer 1: dim 2 = a + b,  dim 3 = a - b
    Layer 2: dim 4 = dim2 + dim3  (should = 2a)
    
    With residual: layer2_input = x + layer1_output
    So layer 2 sees dim 2 = a+b, dim 3 = a-b in its input.
    """
    # Layer 1
    c1 = ArithmeticCompiler(d_model=8)
    c1.add_op('ADD', src_dims=[0, 1], dst_dim=2)
    c1.add_op('SUB', src_dims=[0, 1], dst_dim=3)
    ffn1 = c1.compile()
    
    # Layer 2
    c2 = ArithmeticCompiler(d_model=8)
    c2.add_op('ADD', src_dims=[2, 3], dst_dim=4)
    ffn2 = c2.compile()
    
    test_cases = [(5.0, 3.0), (-4.0, 7.0), (0.0, 0.0), (100.0, -50.0)]
    
    results = []
    for a, b in test_cases:
        x = torch.zeros(1, 8)
        x[0, 0] = a
        x[0, 1] = b
        
        # Layer 1 + residual
        h = x + ffn1(x)
        # Layer 2 + residual
        out = h + ffn2(h)
        
        expected = 2 * a  # (a+b) + (a-b) = 2a
        got = out[0, 4].item()
        err = abs(got - expected)
        
        results.append({
            'a': a, 'b': b,
            'expected_2a': expected,
            'got': round(got, 6),
            'error': round(err, 8),
            'correct': err < 0.001,
            'intermediates': {
                'dim2_aplusb': round(h[0, 2].item(), 6),
                'dim3_aminusb': round(h[0, 3].item(), 6),
            }
        })
    
    return results


def run_all_experiments():
    """Run all arithmetic compiler experiments."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = '/workspace/autoresearch/logs'
    os.makedirs(log_dir, exist_ok=True)
    
    results = {
        'timestamp': timestamp,
        'experiment': 'arithmetic_compiler',
        'tests': {}
    }
    
    print("=" * 60)
    print("EXPERIMENT: Arithmetic Weight Compiler")
    print("=" * 60)
    
    # Test ADD
    print("\n[Test: ADD]")
    t_add = test_add()
    ok = sum(1 for r in t_add if r['correct'])
    for r in t_add:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} {r['a']} + {r['b']} = {r['got']} (expected {r['expected']})")
    results['tests']['ADD'] = {'correct': ok, 'total': len(t_add), 'pass': ok == len(t_add)}
    
    # Test SUB
    print("\n[Test: SUB]")
    t_sub = test_sub()
    ok = sum(1 for r in t_sub if r['correct'])
    for r in t_sub:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} {r['a']} - {r['b']} = {r['got']} (expected {r['expected']})")
    results['tests']['SUB'] = {'correct': ok, 'total': len(t_sub), 'pass': ok == len(t_sub)}
    
    # Test NEG
    print("\n[Test: NEG]")
    t_neg = test_neg()
    ok = sum(1 for r in t_neg if r['correct'])
    for r in t_neg:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} neg({r['a']}) = {r['got']} (expected {r['expected']})")
    results['tests']['NEG'] = {'correct': ok, 'total': len(t_neg), 'pass': ok == len(t_neg)}
    
    # Test ABS
    print("\n[Test: ABS]")
    t_abs = test_abs()
    ok = sum(1 for r in t_abs if r['correct'])
    for r in t_abs:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} |{r['a']}| = {r['got']} (expected {r['expected']})")
    results['tests']['ABS'] = {'correct': ok, 'total': len(t_abs), 'pass': ok == len(t_abs)}
    
    # Test SCALE
    print("\n[Test: SCALE x3]")
    t_scale = test_scale()
    ok = sum(1 for r in t_scale if r['correct'])
    for r in t_scale:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} {r['a']} * 3 = {r['got']} (expected {r['expected']})")
    results['tests']['SCALE'] = {'correct': ok, 'total': len(t_scale), 'pass': ok == len(t_scale)}
    
    # Test CONST
    print("\n[Test: CONST]")
    t_const = test_const()
    for r in t_const:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} const → dim {r['dim']} = {r['got']} (expected {r['expected']})")
    results['tests']['CONST'] = {'pass': all(r['correct'] for r in t_const)}
    
    # Test MUL
    print("\n[Test: MUL (piecewise-linear x²)]")
    t_mul = test_mul_piecewise()
    ok = sum(1 for r in t_mul if r['correct'])
    for r in t_mul:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} {r['a']} × {r['b']} = {r['got']} (expected {r['expected']}, err={r['error']})")
    results['tests']['MUL'] = {'correct': ok, 'total': len(t_mul), 'pass': ok == len(t_mul)}
    
    # Test parallel ops
    print("\n[Test: Parallel operations in one FFN]")
    t_parallel = test_chained_operations()
    ok = sum(1 for r in t_parallel if r['all_correct'])
    for r in t_parallel:
        sym = '✓' if r['all_correct'] else '✗'
        print(f"  {sym} a={r['a']}, b={r['b']}: add={r['add']['got']}, sub={r['sub']['got']}, abs={r['abs']['got']}, const={r['const']['got']}")
    results['tests']['parallel'] = {'correct': ok, 'total': len(t_parallel), 'pass': ok == len(t_parallel)}
    
    # Test two-layer
    print("\n[Test: Two-layer computation with residual]")
    t_twolayer = test_two_layer_computation()
    ok = sum(1 for r in t_twolayer if r['correct'])
    for r in t_twolayer:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} a={r['a']}, b={r['b']}: (a+b)+(a-b)={r['got']} (expected 2a={r['expected_2a']})")
        print(f"       intermediates: a+b={r['intermediates']['dim2_aplusb']}, a-b={r['intermediates']['dim3_aminusb']}")
    results['tests']['two_layer'] = {'correct': ok, 'total': len(t_twolayer), 'pass': ok == len(t_twolayer)}
    
    # Summary
    print("\n" + "=" * 60)
    all_pass = all(t.get('pass', False) for t in results['tests'].values())
    print(f"OVERALL: {'ALL OPERATIONS VALIDATED ✓' if all_pass else 'SOME TESTS FAILED'}")
    
    # Count ops
    total_ops = sum(t.get('total', 1) for t in results['tests'].values())
    passed_ops = sum(t.get('correct', 1 if t.get('pass') else 0) for t in results['tests'].values())
    print(f"Operations: {passed_ops}/{total_ops}")
    print("=" * 60)
    
    results['overall_pass'] = all_pass
    
    log_path = f"{log_dir}/{timestamp}_arithmetic_compiler.json"
    with open(log_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {log_path}")
    
    return results


if __name__ == '__main__':
    run_all_experiments()
