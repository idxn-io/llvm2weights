"""
Compiled Transformer Layer v3 — N=64 for full operand range
Temperature=0.05, PWL N=64 (256 hidden units per MUL)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from datetime import datetime

COMPILED_TEMPERATURE = 0.05
PWL_N = 64  # Supports operands where |a+b| <= 64 and |a-b| <= 64

class CompiledAttentionHead(nn.Module):
    def __init__(self, seq_len, temperature=COMPILED_TEMPERATURE):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, values, query_positions):
        batch, seq_len, d = values.shape
        positions = torch.arange(seq_len, dtype=torch.float32, device=values.device)
        q = query_positions.unsqueeze(-1)
        k = positions.unsqueeze(0).unsqueeze(0)
        scores = -((q - k) ** 2) / self.temperature
        attn = F.softmax(scores, dim=-1)
        return torch.bmm(attn, values)

def pwl_square(x, N=PWL_N):
    result = F.relu(x) + F.relu(-x)
    for k in range(1, N):
        result = result + 2.0 * (F.relu(x - k) + F.relu(-x - k))
    return result

def mul_via_squares(a, b, N=PWL_N):
    return (pwl_square(a + b, N) - pwl_square(a - b, N)) / 4.0

class CompiledDispatchLayer(nn.Module):
    def __init__(self, d_model, seq_len, temperature=COMPILED_TEMPERATURE):
        super().__init__()
        self.attn_a = CompiledAttentionHead(seq_len, temperature)
        self.attn_b = CompiledAttentionHead(seq_len, temperature)
    
    def forward(self, x):
        batch, seq_len, d = x.shape
        opcode = x[:, 0, 0]
        addr_a = x[:, 0, 1]
        addr_b = x[:, 0, 2]
        
        self_query = torch.arange(seq_len, dtype=torch.float32, device=x.device).unsqueeze(0).expand(batch, -1)
        query_a = self_query.clone(); query_a[:, 0] = addr_a
        query_b = self_query.clone(); query_b[:, 0] = addr_b
        
        val_a = self.attn_a(x, query_a)[:, 0, 0]
        val_b = self.attn_b(x, query_b)[:, 0, 0]
        
        add_result = val_a + val_b
        mul_result = mul_via_squares(val_a, val_b)
        sub_result = val_a - val_b
        neg_result = -val_a
        abs_result = torch.abs(val_a)
        
        is_add = (1.0 - torch.abs(opcode - 0.0)).clamp(0, 1)
        is_mul = (1.0 - torch.abs(opcode - 1.0)).clamp(0, 1)
        is_sub = (1.0 - torch.abs(opcode - 2.0)).clamp(0, 1)
        is_neg = (1.0 - torch.abs(opcode - 3.0)).clamp(0, 1)
        is_abs = (1.0 - torch.abs(opcode - 4.0)).clamp(0, 1)
        
        result = (is_add * add_result + is_mul * mul_result + is_sub * sub_result 
                  + is_neg * neg_result + is_abs * abs_result)
        
        output = x.clone()
        output[:, 0, 3] = result
        return output

def run_all():
    d_model = 8
    seq_len = 16
    layer = CompiledDispatchLayer(d_model, seq_len)
    
    all_results = {}
    all_passed = True
    
    # Test 1: Read + Multiply (the previously failing cases)
    print("=" * 60)
    print(f"TEST 1: Read + Multiply (temp={COMPILED_TEMPERATURE}, N={PWL_N})")
    print("=" * 60)
    
    mul_cases = [
        (3, 5.0, 7, 4.0, 20.0),
        (5, 3.0, 10, 6.0, 18.0),
        (1, 7.0, 2, 8.0, 56.0),
        (4, -3.0, 8, 5.0, -15.0),
        (6, 12.0, 9, 11.0, 132.0),
        (3, 17.0, 7, 23.0, 391.0),     # THE benchmark
        (2, 0.0, 5, 99.0, 0.0),
        (4, 1.0, 8, 42.0, 42.0),        # Was failing
        (3, -4.0, 7, -5.0, 20.0),
        (5, 15.0, 10, 15.0, 225.0),
        (3, 25.0, 7, 25.0, 625.0),      # Was failing
        (4, 30.0, 8, 10.0, 300.0),      # Was failing
        (3, 31.0, 7, 31.0, 961.0),      # Near limit
        (4, 2.0, 8, 31.0, 62.0),        # a+b=33
    ]
    
    r = []
    for aa, va, ab, vb, expected in mul_cases:
        x = torch.zeros(1, seq_len, d_model)
        x[0, 0, 0] = 1; x[0, 0, 1] = aa; x[0, 0, 2] = ab
        x[0, int(aa), 0] = va; x[0, int(ab), 0] = vb
        out = layer(x)
        computed = out[0, 0, 3].item()
        error = abs(computed - expected)
        passed = error < 0.5
        if not passed: all_passed = False
        r.append(passed)
        print(f"  {'✓' if passed else '✗'} {va} × {vb} = {round(computed, 2)} (expected {expected}, err={round(error, 4)})")
    all_results["read_multiply"] = {"correct": sum(r), "total": len(r), "pass": all(r)}
    
    # Test 2: Full dispatch
    print(f"\n{'='*60}")
    print("TEST 2: Full 5-opcode dispatch")
    print("=" * 60)
    
    dispatch = [
        (0, 3, 10.0, 7, 5.0, 15.0, "ADD"),
        (0, 4, -8.0, 8, 3.0, -5.0, "ADD neg"),
        (1, 3, 4.0, 7, 6.0, 24.0, "MUL"),
        (1, 4, 17.0, 8, 23.0, 391.0, "MUL 17×23"),
        (1, 3, 25.0, 7, 25.0, 625.0, "MUL 25²"),
        (2, 3, 20.0, 7, 8.0, 12.0, "SUB"),
        (2, 5, 5.0, 9, 12.0, -7.0, "SUB neg"),
        (3, 3, 7.0, 7, 0.0, -7.0, "NEG"),
        (3, 4, -15.0, 8, 0.0, 15.0, "NEG neg"),
        (4, 3, -9.0, 7, 0.0, 9.0, "ABS neg"),
        (4, 5, 13.0, 9, 0.0, 13.0, "ABS pos"),
    ]
    
    r = []
    for opcode, aa, va, ab, vb, expected, name in dispatch:
        x = torch.zeros(1, seq_len, d_model)
        x[0, 0, 0] = opcode; x[0, 0, 1] = aa; x[0, 0, 2] = ab
        x[0, int(aa), 0] = va; x[0, int(ab), 0] = vb
        out = layer(x)
        computed = out[0, 0, 3].item()
        error = abs(computed - expected)
        passed = error < 0.5
        if not passed: all_passed = False
        r.append(passed)
        print(f"  {'✓' if passed else '✗'} {name} = {round(computed, 2)} (expected {expected})")
    all_results["dispatch"] = {"correct": sum(r), "total": len(r), "pass": all(r)}
    
    # Test 3: Batched mixed ops
    print(f"\n{'='*60}")
    print("TEST 3: Batched mixed programs")
    print("=" * 60)
    
    batch_size = 8
    x = torch.zeros(batch_size, seq_len, d_model)
    programs = [
        (0, 3, 10.0, 7, 5.0, 15.0, "ADD"),
        (1, 4, 17.0, 8, 23.0, 391.0, "MUL"),
        (2, 5, 20.0, 9, 8.0, 12.0, "SUB"),
        (3, 3, 7.0, 7, 0.0, -7.0, "NEG"),
        (4, 6, -25.0, 10, 0.0, 25.0, "ABS"),
        (1, 2, 12.0, 11, 12.0, 144.0, "MUL sq"),
        (1, 3, 30.0, 7, 10.0, 300.0, "MUL 30×10"),
        (0, 4, 31.0, 8, 31.0, 62.0, "ADD big"),
    ]
    
    for i, (op, aa, va, ab, vb, exp, name) in enumerate(programs):
        x[i, 0, 0] = op; x[i, 0, 1] = aa; x[i, 0, 2] = ab
        x[i, int(aa), 0] = va; x[i, int(ab), 0] = vb
    
    out = layer(x)
    r = []
    for i, (_, _, _, _, _, exp, name) in enumerate(programs):
        computed = out[i, 0, 3].item()
        error = abs(computed - exp)
        passed = error < 0.5
        if not passed: all_passed = False
        r.append(passed)
        print(f"  {'✓' if passed else '✗'} {name}: {round(computed, 2)} (expected {exp})")
    all_results["batched"] = {"correct": sum(r), "total": len(r), "pass": all(r)}
    
    # Test 4: Edge cases
    print(f"\n{'='*60}")
    print("TEST 4: Edge cases")
    print("=" * 60)
    
    edges = [
        (1, 3, 0.0, 7, 0.0, 0.0, "0×0"),
        (1, 3, 1.0, 7, 1.0, 1.0, "1×1"),
        (1, 3, -1.0, 7, -1.0, 1.0, "-1×-1"),
        (0, 3, 30.0, 7, -30.0, 0.0, "cancel"),
        (1, 3, 2.0, 7, 16.0, 32.0, "2^5"),
        (1, 3, 3.0, 7, 3.0, 9.0, "3²"),
        (2, 3, 1.0, 7, 1.0, 0.0, "1-1"),
        (1, 3, -7.0, 7, 7.0, -49.0, "-7×7"),
    ]
    
    r = []
    for opcode, aa, va, ab, vb, expected, name in edges:
        x = torch.zeros(1, seq_len, d_model)
        x[0, 0, 0] = opcode; x[0, 0, 1] = aa; x[0, 0, 2] = ab
        x[0, int(aa), 0] = va; x[0, int(ab), 0] = vb
        out = layer(x)
        computed = out[0, 0, 3].item()
        error = abs(computed - expected)
        passed = error < 0.5
        if not passed: all_passed = False
        r.append(passed)
        print(f"  {'✓' if passed else '✗'} {name} = {round(computed, 2)} (expected {expected})")
    all_results["edge_cases"] = {"correct": sum(r), "total": len(r), "pass": all(r)}
    
    # Test 5: Two-layer chains
    print(f"\n{'='*60}")
    print("TEST 5: Two-layer chains")
    print("=" * 60)
    
    layer2 = CompiledDispatchLayer(d_model, seq_len)
    chains = [
        (1, 3, 3.0, 7, 5.0, 0, 12, 7.0, 22.0, "(3×5)+7"),
        (0, 3, 10.0, 7, 20.0, 1, 12, 2.0, 60.0, "(10+20)×2"),
        (2, 3, 50.0, 7, 30.0, 1, 12, 3.0, 60.0, "(50-30)×3"),
        (1, 3, 5.0, 7, 5.0, 0, 12, 25.0, 50.0, "(5×5)+25"),
        (1, 3, 17.0, 7, 23.0, 2, 12, 100.0, 291.0, "(17×23)-100"),
    ]
    
    r = []
    for l1_op, l1_aa, l1_va, l1_ab, l1_vb, l2_op, l2_ab, l2_vb, final_exp, name in chains:
        x = torch.zeros(1, seq_len, d_model)
        x[0, 0, 0] = l1_op; x[0, 0, 1] = l1_aa; x[0, 0, 2] = l1_ab
        x[0, int(l1_aa), 0] = l1_va; x[0, int(l1_ab), 0] = l1_vb
        
        out1 = layer(x)
        l1_result = out1[0, 0, 3].item()
        
        x2 = torch.zeros(1, seq_len, d_model)
        x2[0, 0, 0] = l2_op; x2[0, 0, 1] = 5; x2[0, 0, 2] = l2_ab
        x2[0, 5, 0] = l1_result
        x2[0, int(l2_ab), 0] = l2_vb
        
        out2 = layer2(x2)
        final = out2[0, 0, 3].item()
        error = abs(final - final_exp)
        passed = error < 0.5
        if not passed: all_passed = False
        r.append(passed)
        print(f"  {'✓' if passed else '✗'} {name}: L1={round(l1_result, 2)}, final={round(final, 2)} (expected {final_exp})")
    all_results["chained"] = {"correct": sum(r), "total": len(r), "pass": all(r)}
    
    # Summary
    total = sum(v["total"] for v in all_results.values())
    correct = sum(v["correct"] for v in all_results.values())
    
    print(f"\n{'='*60}")
    print(f"OVERALL: {'ALL PASSED ✓' if all_passed else 'SOME FAILED ✗'} ({correct}/{total})")
    for name, v in all_results.items():
        print(f"  {name}: {v['correct']}/{v['total']}")
    print(f"  Compiler params: temperature={COMPILED_TEMPERATURE}, PWL_N={PWL_N}")
    print(f"  Hidden units per MUL: {4*PWL_N}")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "compiler_params": {"temperature": COMPILED_TEMPERATURE, "pwl_n": PWL_N, "mul_hidden_units": 4*PWL_N},
        "tests": all_results,
        "overall_pass": all_passed,
        "total_correct": correct,
        "total_tests": total
    }
    
    path = f"/workspace/autoresearch/logs/{log['timestamp']}_compiled_layer_v3.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {path}")

if __name__ == "__main__":
    run_all()
