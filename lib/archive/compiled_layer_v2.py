"""
Compiled Transformer Layer v2 — Temperature fix (0.05)
All validated primitives composed into a single transformer layer.
Read(addr) + Compute(op, a, b) + Write(result) + Dispatch(opcode)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from datetime import datetime

COMPILED_TEMPERATURE = 0.05  # Validated safe threshold for exact integer reads

class CompiledAttentionHead(nn.Module):
    def __init__(self, seq_len: int, temperature: float = COMPILED_TEMPERATURE):
        super().__init__()
        self.seq_len = seq_len
        self.temperature = temperature
    
    def forward(self, values, query_positions):
        batch, seq_len, d = values.shape
        positions = torch.arange(seq_len, dtype=torch.float32, device=values.device)
        q = query_positions.unsqueeze(-1)
        k = positions.unsqueeze(0).unsqueeze(0)
        scores = -((q - k) ** 2) / self.temperature
        attn = F.softmax(scores, dim=-1)
        return torch.bmm(attn, values)


def pwl_square(x, N=32):
    result = F.relu(x) + F.relu(-x)
    for k in range(1, N):
        result = result + 2.0 * (F.relu(x - k) + F.relu(-x - k))
    return result

def mul_via_squares(a, b, N=32):
    return (pwl_square(a + b, N) - pwl_square(a - b, N)) / 4.0


class CompiledDispatchLayer(nn.Module):
    """
    Full instruction dispatch layer.
    Opcode at pos 0, dim 0. Addresses at dims 1, 2. Result to dim 3.
    Opcodes: 0=ADD, 1=MUL, 2=SUB, 3=NEG(a), 4=ABS(a)
    """
    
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
        
        # Compute all operations in parallel
        add_result = val_a + val_b
        mul_result = mul_via_squares(val_a, val_b)
        sub_result = val_a - val_b
        neg_result = -val_a
        abs_result = torch.abs(val_a)
        
        # Select by opcode — hard gating for integer opcodes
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


# ==================== Comprehensive Test Suite ====================

def run_tests():
    d_model = 8
    seq_len = 16
    layer = CompiledDispatchLayer(d_model, seq_len)
    
    tests = {
        "read_multiply": [],
        "instruction_dispatch": [],
        "batched": [],
        "edge_cases": [],
        "chained": [],
    }
    
    # --- Read + Multiply ---
    print("=" * 60)
    print("TEST 1: Read + Multiply (temperature=0.05)")
    print("=" * 60)
    mul_cases = [
        (1, 3, 5.0, 7, 4.0, 20.0),
        (1, 5, 3.0, 10, 6.0, 18.0),
        (1, 1, 7.0, 2, 8.0, 56.0),
        (1, 4, -3.0, 8, 5.0, -15.0),
        (1, 6, 12.0, 9, 11.0, 132.0),
        (1, 3, 17.0, 7, 23.0, 391.0),  # The benchmark
        (1, 2, 0.0, 5, 99.0, 0.0),
        (1, 4, 1.0, 8, 42.0, 42.0),
        (1, 3, -4.0, 7, -5.0, 20.0),
        (1, 5, 15.0, 10, 15.0, 225.0),
        (1, 3, 25.0, 7, 25.0, 625.0),
        (1, 4, 30.0, 8, 10.0, 300.0),
    ]
    
    for opcode, aa, va, ab, vb, expected in mul_cases:
        x = torch.zeros(1, seq_len, d_model)
        x[0, 0, 0] = opcode; x[0, 0, 1] = aa; x[0, 0, 2] = ab
        x[0, int(aa), 0] = va; x[0, int(ab), 0] = vb
        out = layer(x)
        computed = out[0, 0, 3].item()
        error = abs(computed - expected)
        passed = error < 0.5
        tests["read_multiply"].append({"test": f"{va}*{vb}", "expected": expected, "computed": round(computed, 2), "pass": passed})
        print(f"  {'✓' if passed else '✗'} {va} × {vb} = {round(computed, 2)} (expected {expected}, err={round(error, 4)})")
    
    # --- Full instruction dispatch ---
    print("\n" + "=" * 60)
    print("TEST 2: Instruction Dispatch (5 opcodes)")
    print("=" * 60)
    dispatch_cases = [
        (0, 3, 10.0, 7, 5.0, 15.0, "ADD 10+5"),
        (0, 4, -8.0, 8, 3.0, -5.0, "ADD -8+3"),
        (1, 3, 4.0, 7, 6.0, 24.0, "MUL 4×6"),
        (1, 4, 17.0, 8, 23.0, 391.0, "MUL 17×23"),
        (2, 3, 20.0, 7, 8.0, 12.0, "SUB 20-8"),
        (2, 5, 5.0, 9, 12.0, -7.0, "SUB 5-12"),
        (3, 3, 7.0, 7, 0.0, -7.0, "NEG 7"),
        (3, 4, -15.0, 8, 0.0, 15.0, "NEG -15"),
        (4, 3, -9.0, 7, 0.0, 9.0, "ABS -9"),
        (4, 5, 13.0, 9, 0.0, 13.0, "ABS 13"),
    ]
    
    for opcode, aa, va, ab, vb, expected, name in dispatch_cases:
        x = torch.zeros(1, seq_len, d_model)
        x[0, 0, 0] = opcode; x[0, 0, 1] = aa; x[0, 0, 2] = ab
        x[0, int(aa), 0] = va; x[0, int(ab), 0] = vb
        out = layer(x)
        computed = out[0, 0, 3].item()
        error = abs(computed - expected)
        passed = error < 0.5
        tests["instruction_dispatch"].append({"test": name, "expected": expected, "computed": round(computed, 2), "pass": passed})
        print(f"  {'✓' if passed else '✗'} {name} = {round(computed, 2)} (expected {expected})")
    
    # --- Batched different programs ---
    print("\n" + "=" * 60)
    print("TEST 3: Batched Mixed Programs")
    print("=" * 60)
    
    batch_size = 6
    x = torch.zeros(batch_size, seq_len, d_model)
    expected_batch = []
    
    programs = [
        (0, 3, 10.0, 7, 5.0, 15.0, "ADD"),
        (1, 4, 17.0, 8, 23.0, 391.0, "MUL"),
        (2, 5, 20.0, 9, 8.0, 12.0, "SUB"),
        (3, 3, 7.0, 7, 0.0, -7.0, "NEG"),
        (4, 6, -25.0, 10, 0.0, 25.0, "ABS"),
        (1, 2, 12.0, 11, 12.0, 144.0, "MUL sq"),
    ]
    
    for i, (opcode, aa, va, ab, vb, exp, name) in enumerate(programs):
        x[i, 0, 0] = opcode; x[i, 0, 1] = aa; x[i, 0, 2] = ab
        x[i, int(aa), 0] = va; x[i, int(ab), 0] = vb
        expected_batch.append((exp, name))
    
    out = layer(x)
    for i, (exp, name) in enumerate(expected_batch):
        computed = out[i, 0, 3].item()
        error = abs(computed - exp)
        passed = error < 0.5
        tests["batched"].append({"test": name, "expected": exp, "computed": round(computed, 2), "pass": passed})
        print(f"  {'✓' if passed else '✗'} Program {i} ({name}): {round(computed, 2)} (expected {exp})")
    
    # --- Edge cases ---
    print("\n" + "=" * 60)
    print("TEST 4: Edge Cases")
    print("=" * 60)
    edge_cases = [
        (1, 3, 0.0, 7, 0.0, 0.0, "0×0"),
        (0, 3, 0.0, 7, 0.0, 0.0, "0+0"),
        (2, 3, 0.0, 7, 0.0, 0.0, "0-0"),
        (1, 3, 1.0, 7, 1.0, 1.0, "1×1"),
        (1, 3, -1.0, 7, -1.0, 1.0, "-1×-1"),
        (0, 3, 30.0, 7, -30.0, 0.0, "30+(-30)"),
        (1, 3, 2.0, 7, 16.0, 32.0, "2×16"),
        (1, 3, 3.0, 7, 3.0, 9.0, "3²"),
    ]
    
    for opcode, aa, va, ab, vb, expected, name in edge_cases:
        x = torch.zeros(1, seq_len, d_model)
        x[0, 0, 0] = opcode; x[0, 0, 1] = aa; x[0, 0, 2] = ab
        x[0, int(aa), 0] = va; x[0, int(ab), 0] = vb
        out = layer(x)
        computed = out[0, 0, 3].item()
        error = abs(computed - expected)
        passed = error < 0.5
        tests["edge_cases"].append({"test": name, "expected": expected, "computed": round(computed, 2), "pass": passed})
        print(f"  {'✓' if passed else '✗'} {name} = {round(computed, 2)} (expected {expected})")
    
    # --- Two-layer chained execution ---
    print("\n" + "=" * 60)
    print("TEST 5: Two-Layer Chain (compute, then use result)")
    print("=" * 60)
    
    # Layer 1: MUL 3 * 5 = 15, stored at pos 0 dim 3
    # Layer 2: ADD result(15) + value(7) = 22
    # We need result from layer 1 accessible to layer 2
    
    layer2 = CompiledDispatchLayer(d_model, seq_len)
    
    chain_cases = [
        # (l1_op, l1_aa, l1_va, l1_ab, l1_vb, l1_exp, l2_op, l2_ab2, l2_vb2, final_exp, name)
        (1, 3, 3.0, 7, 5.0, 15.0, 0, 12, 7.0, 22.0, "(3×5)+7"),
        (0, 3, 10.0, 7, 20.0, 30.0, 1, 12, 2.0, 60.0, "(10+20)×2"),
        (2, 3, 50.0, 7, 30.0, 20.0, 1, 12, 3.0, 60.0, "(50-30)×3"),
    ]
    
    for l1_op, l1_aa, l1_va, l1_ab, l1_vb, l1_exp, l2_op, l2_ab, l2_vb, final_exp, name in chain_cases:
        # Layer 1
        x = torch.zeros(1, seq_len, d_model)
        x[0, 0, 0] = l1_op; x[0, 0, 1] = l1_aa; x[0, 0, 2] = l1_ab
        x[0, int(l1_aa), 0] = l1_va; x[0, int(l1_ab), 0] = l1_vb
        
        out1 = layer(x)
        l1_result = out1[0, 0, 3].item()
        
        # Layer 2: result from L1 is at pos 0 dim 3, copy to pos 0 dim 0 of a register
        # For layer 2, put L1 result at some position and second operand elsewhere
        x2 = torch.zeros(1, seq_len, d_model)
        x2[0, 0, 0] = l2_op
        x2[0, 0, 1] = 5   # addr of L1 result
        x2[0, 0, 2] = l2_ab  # addr of second operand
        x2[0, 5, 0] = l1_result  # L1 result stored at pos 5
        x2[0, int(l2_ab), 0] = l2_vb
        
        out2 = layer2(x2)
        final = out2[0, 0, 3].item()
        error = abs(final - final_exp)
        passed = error < 0.5
        tests["chained"].append({"test": name, "l1": round(l1_result, 2), "final": round(final, 2), "expected": final_exp, "pass": passed})
        print(f"  {'✓' if passed else '✗'} {name}: L1={round(l1_result, 2)}, final={round(final, 2)} (expected {final_exp})")
    
    # Summary
    all_pass = all(r["pass"] for cat in tests.values() for r in cat)
    total = sum(len(cat) for cat in tests.values())
    correct = sum(1 for cat in tests.values() for r in cat if r["pass"])
    
    print("\n" + "=" * 60)
    print(f"OVERALL: {'ALL PASSED ✓' if all_pass else 'SOME FAILED ✗'} ({correct}/{total})")
    for name, cat in tests.items():
        c = sum(1 for r in cat if r["pass"])
        print(f"  {name}: {c}/{len(cat)}")
    print(f"  Temperature: {COMPILED_TEMPERATURE}")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "temperature": COMPILED_TEMPERATURE,
        "tests": {k: {"pass": all(r["pass"] for r in v), "correct": sum(1 for r in v if r["pass"]), "total": len(v)} for k, v in tests.items()},
        "overall_pass": all_pass,
        "total_correct": correct,
        "total_tests": total
    }
    
    log_path = f"/workspace/autoresearch/logs/{log['timestamp']}_compiled_layer_v2.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {log_path}")

if __name__ == "__main__":
    run_tests()
