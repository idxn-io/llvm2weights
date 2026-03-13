"""
LLVM IR → Weight Compiler Bridge

Parses a subset of LLVM IR basic blocks and compiles them
to transformer weights via the weight compiler.

Supported LLVM IR instructions:
  %dst = add i32 %src_a, %src_b
  %dst = mul i32 %src_a, %src_b
  %dst = sub i32 %src_a, %src_b
  %dst = icmp slt i32 %src_a, %src_b  (signed less than)
  %dst = icmp eq i32 %src_a, %src_b   (equal)
  %dst = select i1 %cond, i32 %true_val, i32 %false_val

Integer constants are also supported as operands.
"""

import re
import torch
import json
from datetime import datetime

# Import from weight compiler
import sys
sys.path.insert(0, '/workspace/autoresearch/lib')
from weight_compiler import (
    compile_program, make_registers, 
    ADD, MUL, SUB, MOV, CONST, CMPL, CMPE, NOP
)

class LLVMBasicBlockCompiler:
    """Compiles a single LLVM IR basic block to transformer weights."""
    
    def __init__(self, num_registers=8, d_model=8):
        self.num_registers = num_registers
        self.d_model = d_model
        self.var_to_reg = {}  # %name -> register index
        self.next_reg = 0
        self.instructions = []
        self.input_vars = []  # function arguments
    
    def alloc_reg(self, var_name):
        """Allocate a register for an SSA variable."""
        if var_name in self.var_to_reg:
            return self.var_to_reg[var_name]
        reg = self.next_reg
        if reg >= self.num_registers:
            raise RuntimeError(f"Register overflow: need reg {reg}, only have {self.num_registers}")
        self.var_to_reg[var_name] = reg
        self.next_reg = reg + 1
        return reg
    
    def resolve_operand(self, operand):
        """
        Resolve an operand to a register index.
        If it's a variable (%name), return its register.
        If it's a constant (integer), emit a CONST instruction and return the register.
        """
        operand = operand.strip()
        if operand.startswith('%'):
            name = operand[1:]
            if name not in self.var_to_reg:
                raise RuntimeError(f"Undefined variable: %{name}")
            return self.var_to_reg[name]
        else:
            # Integer constant
            val = float(operand)
            # Allocate a register and emit CONST
            reg = self.alloc_reg(f"__const_{val}_{len(self.instructions)}")
            self.instructions.append((CONST, 0, 0, reg, val))
            return reg
    
    def define_input(self, var_name):
        """Define a function argument (pre-allocated register)."""
        reg = self.alloc_reg(var_name)
        self.input_vars.append((var_name, reg))
        return reg
    
    def parse_instruction(self, line):
        """Parse one LLVM IR instruction and emit compiled instruction(s)."""
        line = line.strip()
        if not line or line.startswith(';') or line.startswith('define') or line.startswith('}'):
            return
        
        # Pattern: %dst = op type %src_a, %src_b
        # Also: %dst = op type %src_a, constant
        
        # Match: %var = add/mul/sub i32 operand, operand
        m = re.match(r'%(\w+)\s*=\s*(add|mul|sub)\s+i32\s+(.+),\s*(.+)', line)
        if m:
            dst_name = m.group(1)
            op = m.group(2)
            src_a = m.group(3).strip()
            src_b = m.group(4).strip()
            
            reg_a = self.resolve_operand(src_a)
            reg_b = self.resolve_operand(src_b)
            reg_dst = self.alloc_reg(dst_name)
            
            opcode = {'add': ADD, 'mul': MUL, 'sub': SUB}[op]
            self.instructions.append((opcode, reg_a, reg_b, reg_dst))
            return
        
        # Match: %var = icmp slt/eq i32 operand, operand
        m = re.match(r'%(\w+)\s*=\s*icmp\s+(slt|eq)\s+i32\s+(.+),\s*(.+)', line)
        if m:
            dst_name = m.group(1)
            cmp_type = m.group(2)
            src_a = m.group(3).strip()
            src_b = m.group(4).strip()
            
            reg_a = self.resolve_operand(src_a)
            reg_b = self.resolve_operand(src_b)
            reg_dst = self.alloc_reg(dst_name)
            
            opcode = CMPL if cmp_type == 'slt' else CMPE
            self.instructions.append((opcode, reg_a, reg_b, reg_dst))
            return
        
        # Match: %var = select i1 %cond, i32 %true, i32 %false
        m = re.match(r'%(\w+)\s*=\s*select\s+i1\s+(.+),\s*i32\s+(.+),\s*i32\s+(.+)', line)
        if m:
            dst_name = m.group(1)
            cond = m.group(2).strip()
            true_val = m.group(3).strip()
            false_val = m.group(4).strip()
            
            reg_cond = self.resolve_operand(cond)
            reg_true = self.resolve_operand(true_val)
            reg_false = self.resolve_operand(false_val)
            reg_dst = self.alloc_reg(dst_name)
            
            # select = cond ? true : false
            # Implementation: 
            #   MOV true -> dst IF cond
            #   invert = 1 - cond (need a const 1)
            #   MOV false -> dst IF invert
            
            # First: unconditional MOV false -> dst (default)
            self.instructions.append((MOV, reg_false, 0, reg_dst))
            # Then: conditional MOV true -> dst IF cond
            self.instructions.append((MOV, reg_true, 0, reg_dst, 0, reg_cond))
            return
        
        # If we get here, unknown instruction
        print(f"  [SKIP] Unrecognized: {line}")
    
    def compile(self, ir_text):
        """
        Compile LLVM IR basic block text to a transformer program.
        Returns (model, register_map).
        """
        for line in ir_text.strip().split('\n'):
            self.parse_instruction(line)
        
        model = compile_program(self.instructions, 
                               num_registers=self.num_registers, 
                               d_model=self.d_model)
        
        return model, dict(self.var_to_reg)
    
    def summary(self):
        """Print compilation summary."""
        print(f"  Registers used: {self.next_reg}/{self.num_registers}")
        print(f"  Instructions emitted: {len(self.instructions)}")
        print(f"  Register map: {self.var_to_reg}")


# ==================== Tests ====================

def run_tests():
    all_results = {}
    all_passed = True
    d_model = 8
    num_regs = 8
    
    print("=" * 60)
    print("LLVM IR → Transformer Weight Compiler — Tests")
    print("=" * 60)
    
    # Test 1: Simple addition
    print("\n--- Test 1: %c = add i32 %a, %b ---")
    compiler = LLVMBasicBlockCompiler(num_registers=num_regs, d_model=d_model)
    compiler.define_input('a')  # r0
    compiler.define_input('b')  # r1
    
    model, regs = compiler.compile("""
        %c = add i32 %a, %b
    """)
    compiler.summary()
    print(f"Disassembly:\n{model.disassemble()}")
    
    x = make_registers(d_model, num_regs, {regs['a']: 10.0, regs['b']: 5.0})
    out = model(x)
    r = out[0, regs['c'], 0].item()
    p = abs(r - 15.0) < 0.5
    if not p: all_passed = False
    print(f"  {'✓' if p else '✗'} %c = {round(r, 2)} (expected 15)")
    all_results["ir_add"] = {"pass": p}
    
    # Test 2: Multiply with constant
    print("\n--- Test 2: %c = mul i32 %a, 23 ---")
    compiler = LLVMBasicBlockCompiler(num_registers=num_regs, d_model=d_model)
    compiler.define_input('a')
    
    model, regs = compiler.compile("""
        %c = mul i32 %a, 23
    """)
    compiler.summary()
    print(f"Disassembly:\n{model.disassemble()}")
    
    x = make_registers(d_model, num_regs, {regs['a']: 17.0})
    out = model(x)
    r = out[0, regs['c'], 0].item()
    p = abs(r - 391.0) < 0.5
    if not p: all_passed = False
    print(f"  {'✓' if p else '✗'} 17 * 23 = {round(r, 2)} (expected 391)")
    all_results["ir_mul_const"] = {"pass": p}
    
    # Test 3: Multi-instruction — quadratic discriminant
    print("\n--- Test 3: b²-4ac via LLVM IR ---")
    compiler = LLVMBasicBlockCompiler(num_registers=num_regs, d_model=d_model)
    compiler.define_input('a')  # r0
    compiler.define_input('b')  # r1
    compiler.define_input('c')  # r2
    
    model, regs = compiler.compile("""
        %bsq = mul i32 %b, %b
        %ac = mul i32 %a, %c
        %four_ac = mul i32 %ac, 4
        %disc = sub i32 %bsq, %four_ac
    """)
    compiler.summary()
    print(f"Disassembly:\n{model.disassemble()}")
    
    x = make_registers(d_model, num_regs, {regs['a']: 2.0, regs['b']: 7.0, regs['c']: 3.0})
    out = model(x)
    r = out[0, regs['disc'], 0].item()
    p = abs(r - 25.0) < 0.5
    if not p: all_passed = False
    print(f"  {'✓' if p else '✗'} discriminant = {round(r, 2)} (expected 25)")
    all_results["ir_discriminant"] = {"pass": p}
    
    # Test 4: icmp + select (max function)
    print("\n--- Test 4: max(a,b) via icmp + select ---")
    compiler = LLVMBasicBlockCompiler(num_registers=num_regs, d_model=d_model)
    compiler.define_input('a')
    compiler.define_input('b')
    
    model, regs = compiler.compile("""
        %cmp = icmp slt i32 %a, %b
        %max = select i1 %cmp, i32 %b, i32 %a
    """)
    compiler.summary()
    print(f"Disassembly:\n{model.disassemble()}")
    
    # max(3, 7) = 7
    x = make_registers(d_model, num_regs, {regs['a']: 3.0, regs['b']: 7.0})
    out = model(x)
    r = out[0, regs['max'], 0].item()
    p1 = abs(r - 7.0) < 0.5
    print(f"  {'✓' if p1 else '✗'} max(3, 7) = {round(r, 2)} (expected 7)")
    
    # max(10, 5) = 10
    x = make_registers(d_model, num_regs, {regs['a']: 10.0, regs['b']: 5.0})
    out = model(x)
    r = out[0, regs['max'], 0].item()
    p2 = abs(r - 10.0) < 0.5
    print(f"  {'✓' if p2 else '✗'} max(10, 5) = {round(r, 2)} (expected 10)")
    
    passed = p1 and p2
    if not passed: all_passed = False
    all_results["ir_max_select"] = {"pass": passed}
    
    # Test 5: Distance squared via IR
    print("\n--- Test 5: dist² = (x1-x2)² + (y1-y2)² via IR ---")
    compiler = LLVMBasicBlockCompiler(num_registers=num_regs, d_model=d_model)
    compiler.define_input('x1')
    compiler.define_input('y1')
    compiler.define_input('x2')
    compiler.define_input('y2')
    
    model, regs = compiler.compile("""
        %dx = sub i32 %x1, %x2
        %dy = sub i32 %y1, %y2
        %dx2 = mul i32 %dx, %dx
        %dy2 = mul i32 %dy, %dy
        %dist2 = add i32 %dx2, %dy2
    """)
    compiler.summary()
    print(f"Disassembly:\n{model.disassemble()}")
    
    x = make_registers(d_model, num_regs, {
        regs['x1']: 3.0, regs['y1']: 4.0, 
        regs['x2']: 0.0, regs['y2']: 0.0
    })
    out = model(x)
    r = out[0, regs['dist2'], 0].item()
    p = abs(r - 25.0) < 0.5
    if not p: all_passed = False
    print(f"  {'✓' if p else '✗'} dist²(3,4,0,0) = {round(r, 2)} (expected 25)")
    all_results["ir_distance"] = {"pass": p}
    
    # Test 6: Clamp function — clamp(x, lo, hi)
    print("\n--- Test 6: clamp(x, lo, hi) via IR ---")
    compiler = LLVMBasicBlockCompiler(num_registers=num_regs, d_model=d_model)
    compiler.define_input('x')
    compiler.define_input('lo')
    compiler.define_input('hi')
    
    model, regs = compiler.compile("""
        %cmp_lo = icmp slt i32 %x, %lo
        %t1 = select i1 %cmp_lo, i32 %lo, i32 %x
        %cmp_hi = icmp slt i32 %hi, %t1
        %result = select i1 %cmp_hi, i32 %hi, i32 %t1
    """)
    compiler.summary()
    print(f"Disassembly:\n{model.disassemble()}")
    
    # clamp(15, 0, 10) = 10
    x = make_registers(d_model, num_regs, {regs['x']: 15.0, regs['lo']: 0.0, regs['hi']: 10.0})
    out = model(x)
    r = out[0, regs['result'], 0].item()
    p1 = abs(r - 10.0) < 0.5
    print(f"  {'✓' if p1 else '✗'} clamp(15, 0, 10) = {round(r, 2)} (expected 10)")
    
    # clamp(-5, 0, 10) = 0
    x = make_registers(d_model, num_regs, {regs['x']: -5.0, regs['lo']: 0.0, regs['hi']: 10.0})
    out = model(x)
    r = out[0, regs['result'], 0].item()
    p2 = abs(r - 0.0) < 0.5
    print(f"  {'✓' if p2 else '✗'} clamp(-5, 0, 10) = {round(r, 2)} (expected 0)")
    
    # clamp(5, 0, 10) = 5 (in range, no clamping)
    x = make_registers(d_model, num_regs, {regs['x']: 5.0, regs['lo']: 0.0, regs['hi']: 10.0})
    out = model(x)
    r = out[0, regs['result'], 0].item()
    p3 = abs(r - 5.0) < 0.5
    print(f"  {'✓' if p3 else '✗'} clamp(5, 0, 10) = {round(r, 2)} (expected 5)")
    
    passed = p1 and p2 and p3
    if not passed: all_passed = False
    all_results["ir_clamp"] = {"pass": passed}
    
    # Summary
    total = len(all_results)
    correct = sum(1 for v in all_results.values() if v["pass"])
    
    print(f"\n{'='*60}")
    print(f"LLVM IR COMPILER: {'ALL PASSED ✓' if all_passed else 'SOME FAILED ✗'} ({correct}/{total})")
    for name, v in all_results.items():
        print(f"  {'✓' if v['pass'] else '✗'} {name}")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "compiler": "llvm_bridge_v1",
        "supported_ir": ["add", "mul", "sub", "icmp slt", "icmp eq", "select"],
        "tests": {k: {"pass": v["pass"]} for k, v in all_results.items()},
        "overall_pass": all_passed,
    }
    
    path = f"/workspace/autoresearch/logs/{log['timestamp']}_llvm_bridge.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {path}")

if __name__ == "__main__":
    run_tests()
