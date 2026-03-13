"""
Compiled VM v2 — With conditional execution (Branch primitive)

New opcodes:
  5 = BEQ  (Branch if Equal to zero): if reg[src_a] == 0, skip next instruction
  6 = BNE  (Branch if Not Equal): if reg[src_a] != 0, skip next instruction
  7 = CMPL (Compare Less): reg[dst] = 1 if reg[src_a] < reg[src_b] else 0
  8 = CMPE (Compare Equal): reg[dst] = 1 if reg[src_a] == reg[src_b] else 0

Branching model: Instead of PC manipulation (complex), we use conditional execution.
Each instruction has a "guard register" in dim 5. If guard_reg's value == 0, 
instruction is skipped (NOP). Default guard = -1 (always execute).

This is predicated execution — same as ARM conditional instructions or GPU warp masking.
Every instruction runs, but results are gated by the condition.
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


class PredicatedInstructionLayer(nn.Module):
    """
    One instruction cycle with predicated execution.
    
    Instruction encoding at position instruction_pos:
      dim 0: opcode
      dim 1: src_a (register index)
      dim 2: src_b (register index)
      dim 3: dst (register index)
      dim 4: immediate value
      dim 5: guard register (-1 = always execute, 0-7 = execute if reg[guard] != 0)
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
        
        opcode = x[:, ip, 0]
        src_a  = x[:, ip, 1]
        src_b  = x[:, ip, 2]
        dst    = x[:, ip, 3]
        imm    = x[:, ip, 4]
        guard  = x[:, ip, 5]   # guard register (-1 = always)
        
        # Read guard register value
        # If guard >= 0, read reg[guard]. If guard < 0, always execute.
        guard_val = torch.ones(batch, device=x.device)  # default: execute
        for b in range(batch):
            g = int(guard[b].item())
            if g >= 0 and g < 8:
                guard_val[b] = x[b, g, 0]
        
        # Execution mask: 1 if guard != 0 (or guard == -1), 0 if guard == 0
        exec_mask = (guard_val.abs() > 0.01).float()  # small epsilon for float comparison
        
        # Read operands
        self_query = torch.arange(seq_len, dtype=torch.float32, device=x.device).unsqueeze(0).expand(batch, -1)
        query_a = self_query.clone(); query_a[:, ip] = src_a
        query_b = self_query.clone(); query_b[:, ip] = src_b
        
        val_a = self.attn_a(x, query_a)[:, ip, 0]
        val_b = self.attn_b(x, query_b)[:, ip, 0]
        
        # Compute all operations
        add_result = val_a + val_b
        mul_result = mul_via_squares(val_a, val_b)
        sub_result = val_a - val_b
        mov_result = val_a
        const_result = imm
        
        # Compare operations (output 1.0 or 0.0)
        # CMPL: 1 if a < b
        cmpl_result = (val_a < val_b - 0.01).float()
        # CMPE: 1 if |a - b| < epsilon
        cmpe_result = (torch.abs(val_a - val_b) < 0.01).float()
        
        # Select by opcode
        is_add   = (1.0 - torch.abs(opcode - 0.0)).clamp(0, 1)
        is_mul   = (1.0 - torch.abs(opcode - 1.0)).clamp(0, 1)
        is_sub   = (1.0 - torch.abs(opcode - 2.0)).clamp(0, 1)
        is_mov   = (1.0 - torch.abs(opcode - 3.0)).clamp(0, 1)
        is_const = (1.0 - torch.abs(opcode - 4.0)).clamp(0, 1)
        # Skip 5, 6 — BEQ/BNE not needed with predication
        is_cmpl  = (1.0 - torch.abs(opcode - 7.0)).clamp(0, 1)
        is_cmpe  = (1.0 - torch.abs(opcode - 8.0)).clamp(0, 1)
        
        result = (is_add * add_result + is_mul * mul_result + is_sub * sub_result 
                  + is_mov * mov_result + is_const * const_result
                  + is_cmpl * cmpl_result + is_cmpe * cmpe_result)
        
        # Apply execution mask: if guard is 0, don't write (keep old value)
        output = x.clone()
        dst_int = dst.long()
        for b in range(batch):
            if exec_mask[b] > 0.5:
                output[b, dst_int[b], 0] = result[b]
        
        return output


class CompiledVMv2(nn.Module):
    def __init__(self, d_model, seq_len, num_instructions, temperature=COMPILED_TEMPERATURE):
        super().__init__()
        self.layers = nn.ModuleList([
            PredicatedInstructionLayer(d_model, seq_len, instruction_pos=8+i, temperature=temperature)
            for i in range(num_instructions)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def encode_program(d_model, seq_len, registers, instructions):
    """
    instructions: list of (opcode, src_a, src_b, dst, imm, guard)
    guard=-1 means always execute
    """
    x = torch.zeros(1, seq_len, d_model)
    for reg, val in registers.items():
        x[0, reg, 0] = val
    for i, instr in enumerate(instructions):
        pos = 8 + i
        opcode, src_a, src_b, dst, imm = instr[:5]
        guard = instr[5] if len(instr) > 5 else -1
        x[0, pos, 0] = opcode
        x[0, pos, 1] = src_a
        x[0, pos, 2] = src_b
        x[0, pos, 3] = dst
        x[0, pos, 4] = imm
        x[0, pos, 5] = guard
    return x


def run_tests():
    d_model = 8
    seq_len = 16
    all_results = {}
    all_passed = True
    
    # Test 1: Unconditional programs still work
    print("=" * 60)
    print("TEST 1: Backwards compatibility (no guards)")
    print("=" * 60)
    
    vm = CompiledVMv2(d_model, seq_len, num_instructions=5)
    x = encode_program(d_model, seq_len,
        registers={0: 2.0, 1: 7.0, 2: 3.0},
        instructions=[
            (1, 1, 1, 4, 0),    # MUL r1,r1->r4 (49)
            (4, 0, 0, 5, 4.0),  # CONST 4->r5
            (1, 0, 2, 6, 0),    # MUL r0,r2->r6 (6)
            (1, 5, 6, 7, 0),    # MUL r5,r6->r7 (24)
            (2, 4, 7, 4, 0),    # SUB r4,r7->r4 (25)
        ])
    
    out = vm(x)
    disc = out[0, 4, 0].item()
    passed = abs(disc - 25.0) < 0.5
    if not passed: all_passed = False
    print(f"  {'✓' if passed else '✗'} b²-4ac discriminant = {round(disc, 2)} (expected 25)")
    all_results["backwards_compat"] = {"pass": passed}
    
    # Test 2: Compare Less Than
    print(f"\n{'='*60}")
    print("TEST 2: CMPL (Compare Less Than)")
    print("=" * 60)
    
    vm = CompiledVMv2(d_model, seq_len, num_instructions=3)
    
    # r2 = (r0 < r1) where r0=3, r1=7 → should be 1
    x = encode_program(d_model, seq_len,
        registers={0: 3.0, 1: 7.0},
        instructions=[(7, 0, 1, 2, 0)])  # CMPL r0,r1->r2
    out = vm(x)
    r2 = out[0, 2, 0].item()
    p1 = abs(r2 - 1.0) < 0.5
    print(f"  {'✓' if p1 else '✗'} 3 < 7 → {round(r2, 2)} (expected 1)")
    
    # r2 = (r0 < r1) where r0=10, r1=5 → should be 0
    x = encode_program(d_model, seq_len,
        registers={0: 10.0, 1: 5.0},
        instructions=[(7, 0, 1, 2, 0)])
    out = vm(x)
    r2 = out[0, 2, 0].item()
    p2 = abs(r2 - 0.0) < 0.5
    print(f"  {'✓' if p2 else '✗'} 10 < 5 → {round(r2, 2)} (expected 0)")
    
    passed = p1 and p2
    if not passed: all_passed = False
    all_results["compare_less"] = {"pass": passed}
    
    # Test 3: Compare Equal
    print(f"\n{'='*60}")
    print("TEST 3: CMPE (Compare Equal)")
    print("=" * 60)
    
    x = encode_program(d_model, seq_len,
        registers={0: 5.0, 1: 5.0},
        instructions=[(8, 0, 1, 2, 0)])
    out = vm(x)
    r2 = out[0, 2, 0].item()
    p1 = abs(r2 - 1.0) < 0.5
    print(f"  {'✓' if p1 else '✗'} 5 == 5 → {round(r2, 2)} (expected 1)")
    
    x = encode_program(d_model, seq_len,
        registers={0: 5.0, 1: 7.0},
        instructions=[(8, 0, 1, 2, 0)])
    out = vm(x)
    r2 = out[0, 2, 0].item()
    p2 = abs(r2 - 0.0) < 0.5
    print(f"  {'✓' if p2 else '✗'} 5 == 7 → {round(r2, 2)} (expected 0)")
    
    passed = p1 and p2
    if not passed: all_passed = False
    all_results["compare_equal"] = {"pass": passed}
    
    # Test 4: Predicated execution — conditional move
    # if (a < b) then r3 = a + b else r3 stays unchanged
    print(f"\n{'='*60}")
    print("TEST 4: Predicated execution (conditional ADD)")
    print("=" * 60)
    
    vm = CompiledVMv2(d_model, seq_len, num_instructions=2)
    
    # Case A: condition TRUE (3 < 7), guard passes
    x = encode_program(d_model, seq_len,
        registers={0: 3.0, 1: 7.0, 3: 99.0},  # r3=99 (sentinel)
        instructions=[
            (7, 0, 1, 2, 0),          # CMPL r0,r1->r2 (3<7 → r2=1)
            (0, 0, 1, 3, 0, 2),       # ADD r0,r1->r3 IF r2!=0 (guarded by r2)
        ])
    out = vm(x)
    r3_true = out[0, 3, 0].item()
    p1 = abs(r3_true - 10.0) < 0.5  # 3+7=10 because guard r2=1
    print(f"  {'✓' if p1 else '✗'} 3<7 is TRUE → ADD executes: r3={round(r3_true, 2)} (expected 10)")
    
    # Case B: condition FALSE (10 < 5), guard blocks
    x = encode_program(d_model, seq_len,
        registers={0: 10.0, 1: 5.0, 3: 99.0},
        instructions=[
            (7, 0, 1, 2, 0),          # CMPL r0,r1->r2 (10<5 → r2=0)
            (0, 0, 1, 3, 0, 2),       # ADD r0,r1->r3 IF r2!=0 (guarded, r2=0 → SKIP)
        ])
    out = vm(x)
    r3_false = out[0, 3, 0].item()
    p2 = abs(r3_false - 99.0) < 0.5  # r3 should stay 99 because guard r2=0
    print(f"  {'✓' if p2 else '✗'} 10<5 is FALSE → ADD skipped: r3={round(r3_false, 2)} (expected 99)")
    
    passed = p1 and p2
    if not passed: all_passed = False
    all_results["predicated_exec"] = {"pass": passed}
    
    # Test 5: If-then-else — max(a, b) via predicated execution
    # r2 = (a < b)  → 1 or 0
    # r3 = b  IF r2 != 0 (a < b case → max is b)
    # r4 = (1 - r2)  → invert condition
    # r3 = a  IF r4 != 0 (a >= b case → max is a)
    print(f"\n{'='*60}")
    print("TEST 5: max(a,b) via predicated execution")
    print("=" * 60)
    
    vm = CompiledVMv2(d_model, seq_len, num_instructions=5)
    
    # max(3, 7) = 7
    x = encode_program(d_model, seq_len,
        registers={0: 3.0, 1: 7.0, 5: 1.0},  # r5=1 for inversion
        instructions=[
            (7, 0, 1, 2, 0),          # CMPL r0,r1->r2 (3<7 → 1)
            (3, 1, 0, 3, 0, 2),       # MOV r1->r3 IF r2 (true branch: r3=b=7)
            (2, 5, 2, 4, 0),          # SUB r5,r2->r4 (r4 = 1-r2 = invert)
            (3, 0, 0, 3, 0, 4),       # MOV r0->r3 IF r4 (false branch: r3=a=3)
            (4, 0, 0, 7, 0),          # NOP (padding)
        ])
    out = vm(x)
    r3 = out[0, 3, 0].item()
    p1 = abs(r3 - 7.0) < 0.5
    print(f"  {'✓' if p1 else '✗'} max(3, 7) = {round(r3, 2)} (expected 7)")
    
    # max(10, 5) = 10
    x = encode_program(d_model, seq_len,
        registers={0: 10.0, 1: 5.0, 5: 1.0},
        instructions=[
            (7, 0, 1, 2, 0),          # CMPL r0,r1->r2 (10<5 → 0)
            (3, 1, 0, 3, 0, 2),       # MOV r1->r3 IF r2 (false: skip)
            (2, 5, 2, 4, 0),          # SUB r5,r2->r4 (r4=1-0=1)
            (3, 0, 0, 3, 0, 4),       # MOV r0->r3 IF r4 (true: r3=10)
            (4, 0, 0, 7, 0),
        ])
    out = vm(x)
    r3 = out[0, 3, 0].item()
    p2 = abs(r3 - 10.0) < 0.5
    print(f"  {'✓' if p2 else '✗'} max(10, 5) = {round(r3, 2)} (expected 10)")
    
    # max(-3, -8) = -3
    x = encode_program(d_model, seq_len,
        registers={0: -3.0, 1: -8.0, 5: 1.0},
        instructions=[
            (7, 0, 1, 2, 0),          # CMPL r0,r1->r2 (-3<-8 → 0)
            (3, 1, 0, 3, 0, 2),       # MOV r1->r3 IF r2 (skip)
            (2, 5, 2, 4, 0),          # SUB r5,r2->r4 (1)
            (3, 0, 0, 3, 0, 4),       # MOV r0->r3 IF r4 (r3=-3)
            (4, 0, 0, 7, 0),
        ])
    out = vm(x)
    r3 = out[0, 3, 0].item()
    p3 = abs(r3 - (-3.0)) < 0.5
    print(f"  {'✓' if p3 else '✗'} max(-3, -8) = {round(r3, 2)} (expected -3)")
    
    passed = p1 and p2 and p3
    if not passed: all_passed = False
    all_results["max_function"] = {"pass": passed}
    
    # Test 6: Absolute value via predicated execution
    # abs(x) = x if x >= 0, else -x
    print(f"\n{'='*60}")
    print("TEST 6: abs(x) via compare + predicated NEG")
    print("=" * 60)
    
    vm = CompiledVMv2(d_model, seq_len, num_instructions=4)
    
    for val, expected in [(5.0, 5.0), (-7.0, 7.0), (0.0, 0.0), (-1.0, 1.0)]:
        x = encode_program(d_model, seq_len,
            registers={0: val, 1: 0.0, 5: 1.0},
            instructions=[
                (7, 0, 1, 2, 0),          # CMPL r0,0->r2 (r0<0 → 1 or 0)
                (3, 0, 0, 3, 0),           # MOV r0->r3 (always, default = x)
                (2, 1, 0, 4, 0, 2),       # SUB 0,r0->r4 IF r2 (negate if negative)
                (3, 4, 0, 3, 0, 2),       # MOV r4->r3 IF r2 (overwrite with -x if neg)
            ])
        out = vm(x)
        r3 = out[0, 3, 0].item()
        p = abs(r3 - expected) < 0.5
        if not p: all_passed = False
        print(f"  {'✓' if p else '✗'} abs({val}) = {round(r3, 2)} (expected {expected})")
    
    all_results["abs_via_predication"] = {"pass": all_passed}
    
    # Test 7: Batched conditional — different conditions per batch element
    print(f"\n{'='*60}")
    print("TEST 7: Batched with different conditions")
    print("=" * 60)
    
    vm = CompiledVMv2(d_model, seq_len, num_instructions=2)
    
    batch_size = 4
    x = torch.zeros(batch_size, seq_len, d_model)
    
    # All same program: CMPL r0<r1, then ADD r0+r1 IF condition
    for b in range(batch_size):
        x[b, 8, :6] = torch.tensor([7, 0, 1, 2, 0, -1])  # CMPL r0,r1->r2
        x[b, 9, :6] = torch.tensor([0, 0, 1, 3, 0, 2])    # ADD r0,r1->r3 IF r2
    
    # Different register values:
    cases = [(3.0, 7.0, 10.0), (10.0, 5.0, 99.0), (1.0, 2.0, 3.0), (8.0, 8.0, 99.0)]
    for b, (a, bv, exp) in enumerate(cases):
        x[b, 0, 0] = a
        x[b, 1, 0] = bv
        x[b, 3, 0] = 99.0  # sentinel
    
    out = vm(x)
    r = []
    for b, (a, bv, exp) in enumerate(cases):
        r3 = out[b, 3, 0].item()
        passed = abs(r3 - exp) < 0.5
        r.append(passed)
        cond = "TRUE" if a < bv else "FALSE"
        print(f"  {'✓' if passed else '✗'} {a}<{bv} is {cond} → r3={round(r3, 2)} (expected {exp})")
    
    bp = all(r)
    if not bp: all_passed = False
    all_results["batched_conditional"] = {"pass": bp, "correct": sum(r), "total": len(r)}
    
    # Summary
    total = len(all_results)
    correct = sum(1 for v in all_results.values() if v["pass"])
    
    print(f"\n{'='*60}")
    print(f"OVERALL: {'ALL PASSED ✓' if all_passed else 'SOME FAILED ✗'} ({correct}/{total} test groups)")
    for name, v in all_results.items():
        print(f"  {'✓' if v['pass'] else '✗'} {name}")
    print(f"  Opcodes: ADD(0) MUL(1) SUB(2) MOV(3) CONST(4) CMPL(7) CMPE(8)")
    print(f"  Features: predicated execution, guard registers")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "opcodes": ["ADD", "MUL", "SUB", "MOV", "CONST", "CMPL", "CMPE"],
        "features": ["predicated_execution", "guard_registers", "batched_conditional"],
        "tests": {k: {"pass": v["pass"]} for k, v in all_results.items()},
        "overall_pass": all_passed,
    }
    
    path = f"/workspace/autoresearch/logs/{log['timestamp']}_compiled_vm_v2.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {path}")

if __name__ == "__main__":
    run_tests()
