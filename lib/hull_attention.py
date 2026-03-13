"""
2D Convex Hull Attention Head — v2 (Temperature-corrected)

v1 failed because:
1. softmax(QK^T / sqrt(d_h)) is too diffuse with d_h=2 → sqrt(2) ≈ 1.41
2. The raw dot product q·k = 2ij - j² = -(i-j)² + i²  
   The i² term is constant for a given query → cancels in softmax
   So effective score = -(i-j)², which peaks at j=i but falls off as (i-j)²
3. With 16 positions, the scores span a wide range but softmax still leaks

Fix: Use explicit temperature parameter (much smaller than sqrt(d_h)).
Percepta uses sharp attention — effectively argmax, not soft attention.
For compiled weights, we WANT near-exact lookup, not interpolation.
"""

import torch
import torch.nn.functional as F
import numpy as np
import json
import os
from datetime import datetime


class HullAttentionHead(torch.nn.Module):
    """
    2D attention head with parabolic key encoding.
    Temperature is a compilation parameter, not learned.
    """
    
    def __init__(self, d_model: int, temperature: float = 0.01):
        super().__init__()
        self.d_model = d_model
        self.d_h = 2
        self.temperature = temperature  # Lower = sharper lookup
        
        # Projection matrices (compiled, not learned)
        self.W_Q = torch.nn.Parameter(torch.zeros(d_model, self.d_h), requires_grad=False)
        self.W_V = torch.nn.Parameter(torch.zeros(d_model, self.d_h), requires_grad=False)
        self.W_O = torch.nn.Parameter(torch.zeros(self.d_h, d_model), requires_grad=False)
        
        self._read_dim = None
        self._value_dim = None
    
    def compile_position_lookup(self, read_dim: int, value_dim: int):
        """
        Compile: output[value_dim] ≈ input[addr][value_dim]
        where addr = input[self_pos][read_dim]
        """
        self._read_dim = read_dim
        self._value_dim = value_dim
        
        # Value projection: extract the dimension we want to read
        self.W_V.zero_()
        self.W_V[value_dim, 0] = 1.0
        
        # Output projection: place result into target dimension
        self.W_O.zero_()
        self.W_O[0, value_dim] = 1.0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        
        The attention pattern is computed directly from the parabolic encoding,
        not through W_Q @ W_K projections. This is cleaner and avoids
        the indirection that caused v1's errors.
        
        Score(i, j) = -(addr_i - j)² / temperature
        where addr_i = x[batch, i, read_dim]
        """
        B, S, D = x.shape
        device = x.device
        dtype = x.dtype
        
        # Get the address each position wants to read from
        addresses = x[:, :, self._read_dim]  # (B, S)
        
        # Position indices
        positions = torch.arange(S, device=device, dtype=dtype)  # (S,)
        
        # Score = -(addr_i - j)² — peaks at j = addr_i
        # addresses: (B, S) → (B, S, 1)
        # positions: (S,) → (1, 1, S)
        diff = addresses.unsqueeze(-1) - positions.unsqueeze(0).unsqueeze(0)  # (B, S, S)
        scores = -(diff ** 2) / self.temperature  # (B, S, S)
        
        # Sharp softmax → near-exact lookup
        attn = F.softmax(scores, dim=-1)  # (B, S, S)
        
        # Values
        values = x @ self.W_V  # (B, S, 2)
        
        # Attend
        out_2d = torch.einsum('bqk,bkd->bqd', attn, values)  # (B, S, 2)
        
        # Project back
        output = out_2d @ self.W_O  # (B, S, d_model)
        
        return output


class HullKVCache:
    """
    O(log n) equivalent cache using parabolic score function.
    """
    
    def __init__(self, temperature: float = 0.01):
        self.temperature = temperature
        self.positions = []
        self.values = []
    
    def add(self, position: int, value: torch.Tensor):
        self.positions.append(float(position))
        self.values.append(value)
    
    def query(self, address: float) -> torch.Tensor:
        if not self.positions:
            raise ValueError("Cache is empty")
        
        pos = torch.tensor(self.positions, dtype=torch.float32)
        vals = torch.stack(self.values)
        
        # Parabolic scores
        scores = -((address - pos) ** 2) / self.temperature
        attn = F.softmax(scores, dim=-1)
        
        return attn @ vals


def test_position_lookup():
    """Test 1: Each position reads its own value (self-lookup)."""
    d_model = 8
    seq_len = 16
    
    head = HullAttentionHead(d_model=d_model, temperature=0.01)
    head.compile_position_lookup(read_dim=0, value_dim=1)
    
    x = torch.zeros(1, seq_len, d_model)
    values = [42, 17, 99, 3, 55, 28, 71, 8, 63, 34, 91, 12, 46, 79, 25, 60]
    for i in range(seq_len):
        x[0, i, 0] = float(i)       # Address = own position
        x[0, i, 1] = float(values[i])  # Value
    
    output = head(x)
    
    results = []
    for i in range(seq_len):
        retrieved = output[0, i, 1].item()
        expected = values[i]
        error = abs(retrieved - expected)
        results.append({
            'position': i,
            'expected': expected,
            'retrieved': round(retrieved, 4),
            'error': round(error, 6),
            'correct': error < 0.01
        })
    
    return results


def test_cross_position_lookup():
    """Test 2: Position i reads value from position j (addr in dim 0)."""
    d_model = 8
    seq_len = 16
    
    head = HullAttentionHead(d_model=d_model, temperature=0.01)
    head.compile_position_lookup(read_dim=0, value_dim=1)
    
    x = torch.zeros(1, seq_len, d_model)
    table = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]
    for i in range(seq_len):
        x[0, i, 0] = float(i)       # Default: address = self
        x[0, i, 1] = float(table[i])
    
    # Override: make specific positions read from other positions
    test_cases = [
        (0, 7),   # Position 0 reads from position 7
        (3, 12),  # Position 3 reads from position 12
        (5, 0),   # Position 5 reads from position 0
        (15, 8),  # Position 15 reads from position 8
    ]
    
    for query_pos, target_addr in test_cases:
        x[0, query_pos, 0] = float(target_addr)
    
    output = head(x)
    
    results = []
    for query_pos, target_addr in test_cases:
        retrieved = output[0, query_pos, 1].item()
        expected = table[target_addr]
        error = abs(retrieved - expected)
        results.append({
            'query_position': query_pos,
            'target_address': target_addr,
            'expected': expected,
            'retrieved': round(retrieved, 4),
            'error': round(error, 6),
            'correct': error < 0.1
        })
    
    return results


def test_hull_kv_cache():
    """Test 3: KV cache with exact and interpolated lookups."""
    cache = HullKVCache(temperature=0.001)  # Very sharp
    
    for i in range(16):
        cache.add(i, torch.tensor([float(i * 10)]))
    
    results = []
    
    # Exact lookups
    for i in [0, 5, 10, 15]:
        val = cache.query(float(i)).item()
        expected = i * 10
        results.append({
            'query': float(i),
            'expected': expected,
            'retrieved': round(val, 4),
            'error': round(abs(val - expected), 6),
            'type': 'exact',
            'correct': abs(val - expected) < 0.1
        })
    
    # Fractional (should interpolate to midpoint)
    val = cache.query(5.5).item()
    results.append({
        'query': 5.5,
        'expected': 55.0,
        'retrieved': round(val, 4),
        'error': round(abs(val - 55.0), 6),
        'type': 'interpolated',
        'correct': abs(val - 55.0) < 1.0
    })
    
    return results


def test_multi_step_indirection():
    """
    Test 4: Two-level indirection — pointer chasing.
    
    Layer 1: Read address A from dim 2 → get intermediate value → store in dim 3
    Layer 2: Read address from dim 3 → get final value → store in dim 4
    
    This is the fundamental pointer-chase / indirect addressing operation.
    """
    d_model = 8
    seq_len = 8
    
    head1 = HullAttentionHead(d_model=d_model, temperature=0.01)
    head1.compile_position_lookup(read_dim=2, value_dim=3)
    
    head2 = HullAttentionHead(d_model=d_model, temperature=0.01)
    head2.compile_position_lookup(read_dim=3, value_dim=4)
    
    x = torch.zeros(1, seq_len, d_model)
    
    # Set up a pointer table:
    # dim 2: first-level address (where to look)
    # dim 3: second-level address (found at first lookup)
    # dim 4: final payload
    
    # Position:  0  1  2  3  4  5  6  7
    # dim 3:     5  3  7  1  6  0  4  2   (pointer table: pos → next pos)
    # dim 4:    10 20 30 40 50 60 70 80   (payload)
    
    pointers = [5, 3, 7, 1, 6, 0, 4, 2]
    payloads = [10, 20, 30, 40, 50, 60, 70, 80]
    
    for i in range(seq_len):
        x[0, i, 2] = float(i)           # Each position addresses itself for layer 1
        x[0, i, 3] = float(pointers[i]) # Pointer at this position
        x[0, i, 4] = float(payloads[i]) # Payload at this position
    
    # Layer 1: read pointer from dim 3 at position addressed by dim 2
    # Since dim 2 = self, this copies dim 3 values (the pointers)
    out1 = x.clone()
    layer1_result = head1(x)
    out1[:, :, 3] = layer1_result[:, :, 3]  # Overwrite dim 3 with looked-up values
    
    # Now dim 3 of out1 should still contain the pointer values
    # Layer 2: read payload from dim 4 at position addressed by dim 3
    layer2_result = head2(out1)
    final = out1.clone()
    final[:, :, 4] = layer2_result[:, :, 4]
    
    # For position i: 
    #   Layer 1 reads ptr = pointers[i] (self-lookup, no change)
    #   Layer 2 reads payload = payloads[pointers[i]] (pointer chase!)
    
    results = []
    for i in range(seq_len):
        ptr = pointers[i]
        expected = payloads[ptr]
        retrieved = final[0, i, 4].item()
        error = abs(retrieved - expected)
        results.append({
            'position': i,
            'pointer': ptr,
            'expected_payload': expected,
            'retrieved': round(retrieved, 4),
            'error': round(error, 6),
            'correct': error < 0.5
        })
    
    return results


def test_temperature_sweep():
    """
    Test 5: Find optimal temperature for exact lookup at various sequence lengths.
    
    This characterizes the precision/temperature relationship — critical
    for the weight compiler to know what temperature to use.
    """
    results = []
    
    for seq_len in [8, 16, 32, 64, 128]:
        for temp in [1.0, 0.1, 0.01, 0.001, 0.0001]:
            head = HullAttentionHead(d_model=4, temperature=temp)
            head.compile_position_lookup(read_dim=0, value_dim=1)
            
            x = torch.zeros(1, seq_len, 4)
            for i in range(seq_len):
                x[0, i, 0] = float(i)
                x[0, i, 1] = float(i * 7 + 3)  # Arbitrary values
            
            output = head(x)
            
            errors = []
            for i in range(seq_len):
                expected = i * 7 + 3
                retrieved = output[0, i, 1].item()
                errors.append(abs(retrieved - expected))
            
            max_err = max(errors)
            mean_err = sum(errors) / len(errors)
            
            results.append({
                'seq_len': seq_len,
                'temperature': temp,
                'max_error': round(max_err, 8),
                'mean_error': round(mean_err, 8),
                'exact': max_err < 0.01
            })
    
    return results


def run_all_experiments():
    """Run all experiments and log results."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = '/workspace/autoresearch/logs'
    os.makedirs(log_dir, exist_ok=True)
    
    results = {
        'timestamp': timestamp,
        'experiment': 'hull_attention_v2',
        'description': '2D convex hull attention — temperature-corrected, v2',
        'tests': {}
    }
    
    print("=" * 60)
    print("EXPERIMENT: Hull Attention v2 (Temperature-Corrected)")
    print("=" * 60)
    
    # Test 1
    print("\n[Test 1] Position self-lookup...")
    t1 = test_position_lookup()
    correct = sum(1 for r in t1 if r['correct'])
    max_err = max(r['error'] for r in t1)
    print(f"  {correct}/{len(t1)} exact (max error: {max_err})")
    results['tests']['self_lookup'] = {'correct': correct, 'total': len(t1), 'max_error': max_err, 'pass': correct == len(t1)}
    
    # Test 2
    print("\n[Test 2] Cross-position lookup...")
    t2 = test_cross_position_lookup()
    for r in t2:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} pos {r['query_position']} → addr {r['target_address']}: expected {r['expected']}, got {r['retrieved']} (err={r['error']})")
    all_correct = all(r['correct'] for r in t2)
    results['tests']['cross_lookup'] = {'results': t2, 'pass': all_correct}
    
    # Test 3
    print("\n[Test 3] Hull KV Cache...")
    t3 = test_hull_kv_cache()
    for r in t3:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} query({r['query']}) = {r['retrieved']} (expected {r['expected']}, err={r['error']}) [{r['type']}]")
    cache_pass = all(r['correct'] for r in t3)
    results['tests']['kv_cache'] = {'results': t3, 'pass': cache_pass}
    
    # Test 4
    print("\n[Test 4] Pointer chase (two-level indirection)...")
    t4 = test_multi_step_indirection()
    correct4 = sum(1 for r in t4 if r['correct'])
    for r in t4:
        sym = '✓' if r['correct'] else '✗'
        print(f"  {sym} pos {r['position']} → ptr {r['pointer']} → expected {r['expected_payload']}, got {r['retrieved']} (err={r['error']})")
    results['tests']['pointer_chase'] = {'correct': correct4, 'total': len(t4), 'pass': correct4 == len(t4)}
    
    # Test 5
    print("\n[Test 5] Temperature sweep...")
    t5 = test_temperature_sweep()
    print(f"  {'seq_len':>8} {'temp':>10} {'max_err':>12} {'mean_err':>12} {'exact':>6}")
    for r in t5:
        print(f"  {r['seq_len']:>8} {r['temperature']:>10.4f} {r['max_error']:>12.8f} {r['mean_error']:>12.8f} {'  ✓' if r['exact'] else '  ✗':>6}")
    results['tests']['temperature_sweep'] = t5
    
    # Summary
    print("\n" + "=" * 60)
    overall = results['tests']['self_lookup']['pass'] and results['tests']['cross_lookup']['pass'] and results['tests']['kv_cache']['pass'] and results['tests']['pointer_chase']['pass']
    print(f"OVERALL: {'ALL PRIMITIVES VALIDATED ✓' if overall else 'FAILURES — SEE DETAILS'}")
    print("=" * 60)
    
    results['overall_pass'] = overall
    
    log_path = f"{log_dir}/{timestamp}_hull_attention_v2.json"
    with open(log_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {log_path}")
    
    return results


if __name__ == '__main__':
    run_all_experiments()
