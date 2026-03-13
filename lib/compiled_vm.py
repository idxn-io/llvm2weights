"""
Compiled VM — Multi-instruction programs in a transformer

Memory layout:
  Positions 0-7:  Registers (r0-r7)
  Positions 8-15: Instruction memory (up to 8 instructions)

Each instruction at position p (8 <= p <= 15):
  dim 0: opcode (0=ADD, 1=MUL, 2=SUB, 3=MOV, 4=CONST)
  dim 1: src_a (register index 0-7)
  dim 2: src_b (register index 0-7) 
  dim 3: dst (register index 0-7)
  dim 4: immediate value (for CONST)

Execution model:
  Each transformer layer executes ONE instruction.
  Program counter = layer index.
  Layer N reads instruction from position 8+N, 
  fetches operands from registers, computes, writes result.

This is wavefront execution: each layer is one instruction cycle.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from datetime import datetime

COMPILED_TEMPERATURE = 0.05
PWL_N = 64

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


class InstructionLayer(nn.Module):
    """
    One transformer layer = one instruction cycle.
    Reads instruction from a fixed position, executes it.
    """
    
    def __init__(self, d_model, seq_len, instruction_pos, temperature=COMPILED_TEMPERATURE):
        super().__init__()
        self.instruction_pos = instruction_pos
        self.attn_a = CompiledAttentionHead(seq_len, temperature)
        self.attn_b = CompiledAttentionHead(seq_len, temperature)
        self.d_model = d_model
        self.seq_len = seq_len
    
    def forward(self, x):
        batch, seq_len, d = x.shape
        ip = self.instruction_pos
        
        # Decode instruction
        opcode = x[:, ip, 0]
        src_a  = x[:, ip, 1]   # register index for operand A
        src_b  = x[:, ip, 2]   # register index for operand B
        dst    = x[:, ip, 3]   # destination register index
        imm    = x[:, ip, 4]   # immediate value (for CONST)
        
        # Read operands from register file (positions 0-7)
        # Use attention to read from src_a and src_b positions
        self_query = torch.arange(seq_len, dtype=torch.float32, device=x.device).unsqueeze(0).expand(batch, -1)
        
        # We read into a scratch position (use instruction_pos as scratch)
        query_a = self_query.clone()
        query_a[:, ip] = src_a  # instruction pos reads from src_a register
        query_b = self_query.clone()
        query_b[:, ip] = src_b
        
        val_a_full = self.attn_a(x, query_a)
        val_b_full = self.attn_b(x, query_b)
        
        # Extract the scalar values (dim 0 of registers holds the value)
        val_a = val_a_full[:, ip, 0]
        val_b = val_b_full[:, ip, 0]
        
        # Compute all operations
        add_result = val_a + val_b
        mul_result = mul_via_squares(val_a, val_b)
        sub_result = val_a - val_b
        mov_result = val_a  # MOV just copies src_a to dst
        const_result = imm  # CONST loads immediate to dst
        
        # Select by opcode
        is_add   = (1.0 - torch.abs(opcode - 0.0)).clamp(0, 1)
        is_mul   = (1.0 - torch.abs(opcode - 1.0)).clamp(0, 1)
        is_sub   = (1.0 - torch.abs(opcode - 2.0)).clamp(0, 1)
        is_mov   = (1.0 - torch.abs(opcode - 3.0)).clamp(0, 1)
        is_const = (1.0 - torch.abs(opcode - 4.0)).clamp(0, 1)
        
        result = (is_add * add_result + is_mul * mul_result + is_sub * sub_result 
                  + is_mov * mov_result + is_const * const_result)
        
        # Write result to destination register
        # Need to write to position dst, dim 0
        # Use scatter: for each batch element, write result to x[b, dst[b], 0]
        output = x.clone()
        dst_int = dst.long()
        for b in range(batch):
            output[b, dst_int[b], 0] = result[b]
        
        return output


class CompiledVM(nn.Module):
    """
    Stack of instruction layers = multi-instruction program.
    Each layer executes one instruction from instruction memory.
    """
    
    def __init__(self, d_model, seq_len, num_instructions, temperature=COMPILED_TEMPERATURE):
        super().__init__()
        self.layers = nn.ModuleList([
            InstructionLayer(d_model, seq_len, instruction_pos=8+i, temperature=temperature)
            for i in range(num_instructions)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def encode_program(d_model, seq_len, registers, instructions):
    """
    Build a program tensor.
    registers: dict {reg_idx: value}
    instructions: list of (opcode, src_a, src_b, dst, imm)
    """
    x = torch.zeros(1, seq_len, d_model)
    
    # Load initial register values
    for reg, val in registers.items():
        x[0, reg, 0] = val
    
    # Encode instructions at positions 8+
    for i, (opcode, src_a, src_b, dst, imm) in enumerate(instructions):
        pos = 8 + i
        x[0, pos, 0] = opcode
        x[0, pos, 1] = src_a
        x[0, pos, 2] = src_b
        x[0, pos, 3] = dst
        x[0, pos, 4] = imm
    
    return x


# ==================== Test Programs ====================

def run_tests():
    d_model = 8
    seq_len = 16
    
    all_results = {}
    all_passed = True
    
    # Program 1: r2 = r0 + r1 (single instruction)
    print("=" * 60)
    print("PROGRAM 1: r2 = r0 + r1")
    print("=" * 60)
    
    vm = CompiledVM(d_model, seq_len, num_instructions=1)
    x = encode_program(d_model, seq_len,
        registers={0: 10.0, 1: 5.0},
        instructions=[(0, 0, 1, 2, 0)])  # ADD r0, r1 -> r2
    
    out = vm(x)
    result = out[0, 2, 0].item()
    passed = abs(result - 15.0) < 0.5
    if not passed: all_passed = False
    print(f"  {'✓' if passed else '✗'} r0=10, r1=5, r2=r0+r1 = {round(result, 2)} (expected 15)")
    all_results["single_add"] = {"pass": passed, "result": round(result, 2)}
    
    # Program 2: r2 = r0 * r1 (single MUL)
    print(f"\n{'='*60}")
    print("PROGRAM 2: r2 = r0 * r1 (17 × 23)")
    print("=" * 60)
    
    vm = CompiledVM(d_model, seq_len, num_instructions=1)
    x = encode_program(d_model, seq_len,
        registers={0: 17.0, 1: 23.0},
        instructions=[(1, 0, 1, 2, 0)])  # MUL r0, r1 -> r2
    
    out = vm(x)
    result = out[0, 2, 0].item()
    passed = abs(result - 391.0) < 0.5
    if not passed: all_passed = False
    print(f"  {'✓' if passed else '✗'} r0=17, r1=23, r2=r0*r1 = {round(result, 2)} (expected 391)")
    all_results["single_mul"] = {"pass": passed, "result": round(result, 2)}
    
    # Program 3: Two-instruction sequence
    # r2 = r0 + r1
    # r3 = r2 * r0
    # (10 + 5) * 10 = 150
    print(f"\n{'='*60}")
    print("PROGRAM 3: r2 = r0+r1, r3 = r2*r0  →  (10+5)*10 = 150")
    print("=" * 60)
    
    vm = CompiledVM(d_model, seq_len, num_instructions=2)
    x = encode_program(d_model, seq_len,
        registers={0: 10.0, 1: 5.0},
        instructions=[
            (0, 0, 1, 2, 0),  # ADD r0, r1 -> r2
            (1, 2, 0, 3, 0),  # MUL r2, r0 -> r3
        ])
    
    out = vm(x)
    r2 = out[0, 2, 0].item()
    r3 = out[0, 3, 0].item()
    p2 = abs(r2 - 15.0) < 0.5
    p3 = abs(r3 - 150.0) < 0.5
    passed = p2 and p3
    if not passed: all_passed = False
    print(f"  {'✓' if p2 else '✗'} r2 = 10 + 5 = {round(r2, 2)} (expected 15)")
    print(f"  {'✓' if p3 else '✗'} r3 = 15 * 10 = {round(r3, 2)} (expected 150)")
    all_results["two_step"] = {"pass": passed, "r2": round(r2, 2), "r3": round(r3, 2)}
    
    # Program 4: Three-instruction arithmetic expression
    # Compute: (a * b) + (c - d) where a=3, b=7, c=20, d=8
    # r4 = r0 * r1  (3 * 7 = 21)
    # r5 = r2 - r3  (20 - 8 = 12)
    # r6 = r4 + r5  (21 + 12 = 33)
    print(f"\n{'='*60}")
    print("PROGRAM 4: r6 = (r0*r1) + (r2-r3)  →  (3×7)+(20-8) = 33")
    print("=" * 60)
    
    vm = CompiledVM(d_model, seq_len, num_instructions=3)
    x = encode_program(d_model, seq_len,
        registers={0: 3.0, 1: 7.0, 2: 20.0, 3: 8.0},
        instructions=[
            (1, 0, 1, 4, 0),  # MUL r0, r1 -> r4  (3*7=21)
            (2, 2, 3, 5, 0),  # SUB r2, r3 -> r5  (20-8=12)
            (0, 4, 5, 6, 0),  # ADD r4, r5 -> r6  (21+12=33)
        ])
    
    out = vm(x)
    r4 = out[0, 4, 0].item()
    r5 = out[0, 5, 0].item()
    r6 = out[0, 6, 0].item()
    p4 = abs(r4 - 21.0) < 0.5
    p5 = abs(r5 - 12.0) < 0.5
    p6 = abs(r6 - 33.0) < 0.5
    passed = p4 and p5 and p6
    if not passed: all_passed = False
    print(f"  {'✓' if p4 else '✗'} r4 = 3 * 7 = {round(r4, 2)} (expected 21)")
    print(f"  {'✓' if p5 else '✗'} r5 = 20 - 8 = {round(r5, 2)} (expected 12)")
    print(f"  {'✓' if p6 else '✗'} r6 = 21 + 12 = {round(r6, 2)} (expected 33)")
    all_results["three_step_expr"] = {"pass": passed, "r4": round(r4, 2), "r5": round(r5, 2), "r6": round(r6, 2)}
    
    # Program 5: Quadratic formula components
    # Compute b² - 4ac where a=2, b=7, c=3
    # r4 = r1 * r1  (7² = 49)
    # r5 = CONST 4 -> r5
    # r6 = r0 * r2  (2*3 = 6)
    # r7 = r5 * r6  (4*6 = 24)
    # r4 = r4 - r7  (49 - 24 = 25) -- discriminant!
    print(f"\n{'='*60}")
    print("PROGRAM 5: b²-4ac where a=2, b=7, c=3  →  49-24 = 25")
    print("=" * 60)
    
    vm = CompiledVM(d_model, seq_len, num_instructions=5)
    x = encode_program(d_model, seq_len,
        registers={0: 2.0, 1: 7.0, 2: 3.0},
        instructions=[
            (1, 1, 1, 4, 0),    # MUL r1, r1 -> r4  (b²=49)
            (4, 0, 0, 5, 4.0),  # CONST 4 -> r5
            (1, 0, 2, 6, 0),    # MUL r0, r2 -> r6  (a*c=6)
            (1, 5, 6, 7, 0),    # MUL r5, r6 -> r7  (4*ac=24)
            (2, 4, 7, 4, 0),    # SUB r4, r7 -> r4  (b²-4ac=25)
        ])
    
    out = vm(x)
    r4_bsq = out[0, 4, 0].item()
    r5_four = out[0, 5, 0].item()
    r6_ac = out[0, 6, 0].item()
    r7_4ac = out[0, 7, 0].item()
    
    p_bsq = abs(r4_bsq - 25.0) < 0.5
    passed = p_bsq
    if not passed: all_passed = False
    print(f"  r4 (b²) after step 1: should be 49")
    print(f"  r5 (const 4): {round(r5_four, 2)}")
    print(f"  r6 (a*c=6): {round(r6_ac, 2)}")
    print(f"  r7 (4ac=24): {round(r7_4ac, 2)}")
    print(f"  {'✓' if p_bsq else '✗'} r4 (discriminant) = {round(r4_bsq, 2)} (expected 25)")
    all_results["quadratic_discriminant"] = {"pass": passed, "discriminant": round(r4_bsq, 2)}
    
    # Program 6: Batched — different programs in parallel
    print(f"\n{'='*60}")
    print("PROGRAM 6: Batched — 3 different programs simultaneously")
    print("=" * 60)
    
    vm = CompiledVM(d_model, seq_len, num_instructions=2)
    x = torch.zeros(3, seq_len, d_model)
    
    # Prog 0: (5+3)*2 = 16
    x[0, 0, 0] = 5.0; x[0, 1, 0] = 3.0
    x[0, 8, :5] = torch.tensor([0, 0, 1, 2, 0])  # ADD r0,r1->r2
    x[0, 9, :5] = torch.tensor([1, 2, 0, 3, 0])  # but wait, r0=5 not 2
    # Actually: r2=r0+r1=8, then r3=r2*2... we need 2 in a register
    # Let me put 2 in r3 first
    x[0, 0, 0] = 5.0; x[0, 1, 0] = 3.0; x[0, 3, 0] = 2.0
    x[0, 8, :5] = torch.tensor([0, 0, 1, 2, 0])  # ADD r0,r1->r2 (5+3=8)
    x[0, 9, :5] = torch.tensor([1, 2, 3, 4, 0])  # MUL r2,r3->r4 (8*2=16)
    
    # Prog 1: 17*23-100 = 291
    x[1, 0, 0] = 17.0; x[1, 1, 0] = 23.0; x[1, 3, 0] = 100.0
    x[1, 8, :5] = torch.tensor([1, 0, 1, 2, 0])  # MUL r0,r1->r2 (17*23=391)
    x[1, 9, :5] = torch.tensor([2, 2, 3, 4, 0])  # SUB r2,r3->r4 (391-100=291)
    
    # Prog 2: (10-3)*(10+3) = 7*13 = 91
    x[2, 0, 0] = 10.0; x[2, 1, 0] = 3.0
    x[2, 8, :5] = torch.tensor([2, 0, 1, 2, 0])  # SUB r0,r1->r2 (10-3=7)
    x[2, 9, :5] = torch.tensor([0, 0, 1, 3, 0])  # ADD r0,r1->r3 (10+3=13)
    # Hmm, need 3 instructions for this. Let me simplify:
    # Prog 2: 10*3 + 10 = 40  (two instructions)
    x[2, 8, :5] = torch.tensor([1, 0, 1, 2, 0])  # MUL r0,r1->r2 (10*3=30)
    x[2, 9, :5] = torch.tensor([0, 2, 0, 3, 0])  # ADD r2,r0->r3 (30+10=40)
    
    expected = [16.0, 291.0, 40.0]
    dst_regs = [4, 4, 3]
    names = ["(5+3)*2", "17*23-100", "10*3+10"]
    
    out = vm(x)
    r = []
    for i in range(3):
        computed = out[i, dst_regs[i], 0].item()
        error = abs(computed - expected[i])
        passed = error < 0.5
        if not passed: all_passed = False
        r.append(passed)
        print(f"  {'✓' if passed else '✗'} {names[i]} = {round(computed, 2)} (expected {expected[i]})")
    all_results["batched_programs"] = {"pass": all(r), "correct": sum(r), "total": len(r)}
    
    # Summary
    total = len(all_results)
    correct = sum(1 for v in all_results.values() if v["pass"])
    
    print(f"\n{'='*60}")
    print(f"OVERALL: {'ALL PASSED ✓' if all_passed else 'SOME FAILED ✗'} ({correct}/{total} programs)")
    for name, v in all_results.items():
        print(f"  {'✓' if v['pass'] else '✗'} {name}")
    print(f"  Architecture: {d_model}d × {seq_len}seq, 8 registers, 8 instruction slots")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "architecture": {"d_model": d_model, "seq_len": seq_len, "registers": 8, "instruction_slots": 8},
        "compiler_params": {"temperature": COMPILED_TEMPERATURE, "pwl_n": PWL_N},
        "tests": {k: {"pass": v["pass"]} for k, v in all_results.items()},
        "overall_pass": all_passed,
        "programs_correct": correct,
        "programs_total": total
    }
    
    path = f"/workspace/autoresearch/logs/{log['timestamp']}_compiled_vm.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {path}")

if __name__ == "__main__":
    run_tests()
