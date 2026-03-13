"""
CFG Compiler v2 — Path-condition-based PHI resolution.

For acyclic CFGs (no loops):
1. Parse into basic blocks
2. For each block, compute its "path condition" — the conjunction of 
   branch conditions needed to reach it from entry
3. Compile all instructions with their block's path condition as guard
4. Resolve PHI nodes as conditional MOVs guarded by source block conditions

For loops:
- Unroll to a compile-time bound
- Each iteration copies the loop body with updated PHI bindings

Key insight: In a compiled transformer, all layers execute. Guards select
which results are kept. This is identical to GPU warp predication.
"""

import re
import sys
import subprocess
import tempfile
import os
import torch
import json
from datetime import datetime
from collections import defaultdict, deque

sys.path.insert(0, '/workspace/autoresearch/lib')
from weight_compiler import (
    compile_program, make_registers,
    ADD, MUL, SUB, MOV, CONST, CMPL, CMPE, NOP
)

class BasicBlock:
    def __init__(self, label):
        self.label = label
        self.instructions = []  # Non-PHI instructions
        self.phis = []          # PHI instructions
        self.terminator = None
        self.preds = set()
        self.succs = set()

class CFGCompilerV2:
    def __init__(self, num_registers=32, d_model=8):
        self.num_registers = num_registers
        self.d_model = d_model
        self.var_to_reg = {}
        self.next_reg = 0
        self.instructions = []
        self.blocks = {}
        self.entry_label = None
        
        # Path conditions: block_label -> register that is 1 iff block is reached
        self.path_cond = {}
    
    def alloc_reg(self, name):
        name = str(name)
        if name in self.var_to_reg:
            return self.var_to_reg[name]
        reg = self.next_reg
        if reg >= self.num_registers:
            raise RuntimeError(f"Register overflow at {name}: {reg}/{self.num_registers}")
        self.var_to_reg[name] = reg
        self.next_reg = reg + 1
        return reg
    
    def resolve(self, operand):
        operand = operand.strip()
        if operand.startswith('%'):
            name = operand[1:]
            if name not in self.var_to_reg:
                raise RuntimeError(f"Undefined: %{name}")
            return self.var_to_reg[name]
        else:
            val = float(operand)
            reg = self.alloc_reg(f"_c{val}_{len(self.instructions)}")
            self.instructions.append((CONST, 0, 0, reg, val))
            return reg
    
    def emit(self, *instr):
        self.instructions.append(instr)
    
    # ---- Parsing ----
    
    def parse(self, ir_text):
        lines = ir_text.strip().split('\n')
        current = None
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith(';') or line.startswith('!') or line.startswith('attributes') or line == '}':
                continue
            
            # Function def
            if line.startswith('define'):
                m = re.search(r'@\w+\(([^)]*)\)', line)
                if m:
                    for arg in re.finditer(r'%(\w+)', m.group(1)):
                        self.alloc_reg(arg.group(1))
                self.entry_label = '_entry'
                current = BasicBlock(self.entry_label)
                self.blocks[self.entry_label] = current
                continue
            
            # Block label (numeric)
            m = re.match(r'^(\d+):', line)
            if m:
                label = m.group(1)
                current = BasicBlock(label)
                self.blocks[label] = current
                continue
            
            if current is None:
                continue
            
            # PHI
            if '= phi ' in line:
                current.phis.append(line)
                continue
            
            # Conditional branch
            m = re.match(r'br i1 %(\w+), label %(\w+), label %(\w+)', line)
            if m:
                current.terminator = ('br_cond', m.group(1), m.group(2), m.group(3))
                current.succs.add(m.group(2))
                current.succs.add(m.group(3))
                if m.group(2) in self.blocks:
                    self.blocks[m.group(2)].preds.add(current.label)
                if m.group(3) in self.blocks:
                    self.blocks[m.group(3)].preds.add(current.label)
                continue
            
            # Unconditional branch
            m = re.match(r'br label %(\w+)', line)
            if m:
                current.terminator = ('br', m.group(1))
                current.succs.add(m.group(1))
                continue
            
            # Return
            m = re.match(r'ret i32 %(\w+)', line)
            if m:
                current.terminator = ('ret', m.group(1))
                continue
            m = re.match(r'ret i32 (-?\d+)', line)
            if m:
                current.terminator = ('ret_const', m.group(1))
                continue
            
            # Regular instruction
            current.instructions.append(line)
        
        # Build predecessor info by scanning successors
        for label, block in self.blocks.items():
            for succ in block.succs:
                if succ in self.blocks:
                    self.blocks[succ].preds.add(label)
    
    # ---- Compilation ----
    
    def compile_instr(self, line, guard=-1):
        """Compile a single instruction, optionally guarded."""
        line = line.strip()
        clean = re.sub(r'\b(nsw|nuw|noundef)\b', '', line)
        clean = re.sub(r'\s+', ' ', clean).strip()
        
        def make_instr(opcode, ra, rb, rd):
            if guard >= 0:
                return (opcode, ra, rb, rd, 0, guard)
            return (opcode, ra, rb, rd)
        
        # add/mul/sub
        m = re.match(r'%(\w+) = (add|mul|sub) i32 (.+), (.+)', clean)
        if m:
            dst, op = m.group(1), m.group(2)
            ra = self.resolve(m.group(3).strip())
            rb = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            opcode = {'add': ADD, 'mul': MUL, 'sub': SUB}[op]
            self.emit(*make_instr(opcode, ra, rb, rd))
            return True
        
        # icmp
        m = re.match(r'%(\w+) = icmp (slt|sgt|eq) i32 (.+), (.+)', clean)
        if m:
            dst, cmp = m.group(1), m.group(2)
            ra = self.resolve(m.group(3).strip())
            rb = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            if cmp == 'slt':
                self.emit(*make_instr(CMPL, ra, rb, rd))
            elif cmp == 'sgt':
                self.emit(*make_instr(CMPL, rb, ra, rd))
            elif cmp == 'eq':
                self.emit(*make_instr(CMPE, ra, rb, rd))
            return True
        
        # select
        m = re.match(r'%(\w+) = select i1 (.+), i32 (.+), i32 (.+)', clean)
        if m:
            dst = m.group(1)
            rc = self.resolve(m.group(2).strip())
            rt = self.resolve(m.group(3).strip())
            rf = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            if guard >= 0:
                self.emit(MOV, rf, 0, rd, 0, guard)
            else:
                self.emit(MOV, rf, 0, rd)
            self.emit(MOV, rt, 0, rd, 0, rc)
            return True
        
        print(f"  [SKIP] {line}")
        return False
    
    def compute_path_conditions(self):
        """
        For each block, compute a register that is 1 iff that block is reached.
        Entry block has path condition = 1 (always).
        """
        # Entry is always reached
        entry_cond = self.alloc_reg('_pc_entry')
        self.emit(CONST, 0, 0, entry_cond, 1.0)
        self.path_cond[self.entry_label] = entry_cond
        
        # BFS from entry
        visited = set()
        queue = deque([self.entry_label])
        
        while queue:
            label = queue.popleft()
            if label in visited:
                continue
            visited.add(label)
            
            block = self.blocks.get(label)
            if not block:
                continue
            
            parent_cond = self.path_cond.get(label, -1)
            
            if block.terminator and block.terminator[0] == 'br_cond':
                _, cond_var, true_label, false_label = block.terminator
                cond_reg = self.var_to_reg.get(cond_var)
                if cond_reg is None:
                    continue
                
                # True path condition = parent_cond AND cond
                if parent_cond >= 0 and label != self.entry_label:
                    # Nested: multiply conditions (both are 0 or 1, so MUL = AND)
                    true_cond = self.alloc_reg(f'_pc_{true_label}')
                    self.emit(MUL, parent_cond, cond_reg, true_cond)
                else:
                    true_cond = cond_reg
                
                # False path condition = parent_cond AND NOT cond
                inv_reg = self.alloc_reg(f'_not_{cond_var}_{label}')
                one_reg = self.alloc_reg(f'_one_{label}')
                self.emit(CONST, 0, 0, one_reg, 1.0)
                self.emit(SUB, one_reg, cond_reg, inv_reg)
                
                if parent_cond >= 0 and label != self.entry_label:
                    false_cond = self.alloc_reg(f'_pc_{false_label}')
                    self.emit(MUL, parent_cond, inv_reg, false_cond)
                else:
                    false_cond = inv_reg
                
                # Only set if not already set (avoid overwriting from other paths)
                if true_label not in self.path_cond:
                    self.path_cond[true_label] = true_cond
                if false_label not in self.path_cond:
                    self.path_cond[false_label] = false_cond
                
                queue.append(true_label)
                queue.append(false_label)
            
            elif block.terminator and block.terminator[0] == 'br':
                target = block.terminator[1]
                if target not in self.path_cond:
                    self.path_cond[target] = parent_cond
                queue.append(target)
    
    def compile_block(self, label):
        """Compile all instructions in a block, guarded by its path condition."""
        block = self.blocks[label]
        guard = self.path_cond.get(label, -1)
        
        # Compile PHIs first
        for phi_line in block.phis:
            self.compile_phi(phi_line)
        
        # Compile regular instructions
        for instr in block.instructions:
            self.compile_instr(instr, guard=guard)
    
    def compile_phi(self, phi_line):
        clean = re.sub(r'\b(nsw|nuw)\b', '', phi_line).strip()
        clean = re.sub(r'\s+', ' ', clean)
        
        m = re.match(r'%(\w+) = phi i32 (.+)', clean)
        if not m:
            return
        
        dst_name = m.group(1)
        pairs = re.findall(r'\[\s*(.+?)\s*,\s*%(\w+)\s*\]', m.group(2))
        
        rd = self.alloc_reg(dst_name)
        
        for val_str, from_block in pairs:
            rv = self.resolve(val_str.strip())
            guard = self.path_cond.get(from_block, -1)
            if guard >= 0:
                self.emit(MOV, rv, 0, rd, 0, guard)
            else:
                self.emit(MOV, rv, 0, rd)
    
    def topo_sort(self):
        """Topological sort of blocks respecting control flow."""
        visited = set()
        order = []
        
        def visit(label):
            if label in visited or label not in self.blocks:
                return
            visited.add(label)
            block = self.blocks[label]
            for succ in block.succs:
                visit(succ)
            order.append(label)
        
        visit(self.entry_label)
        return list(reversed(order))
    
    def compile(self, ir_text):
        """Full compilation pipeline."""
        self.parse(ir_text)
        
        # Compute path conditions (emits condition-tracking instructions)
        self.compute_path_conditions()
        
        # Topologically sort blocks
        order = self.topo_sort()
        
        # Compile each block
        for label in order:
            self.compile_block(label)
        
        model = compile_program(self.instructions,
                               num_registers=self.num_registers,
                               d_model=self.d_model)
        return model, dict(self.var_to_reg)


def compile_c(c_code, func_name, num_regs=32, d_model=8):
    with tempfile.NamedTemporaryFile(suffix='.c', mode='w', delete=False) as f:
        f.write(c_code)
        c_file = f.name
    ir_file = c_file.replace('.c', '.ll')
    try:
        result = subprocess.run(
            ['clang', '-S', '-emit-llvm', '-O1', '-o', ir_file, c_file],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"clang: {result.stderr}")
        with open(ir_file) as f:
            ir = f.read()
        pattern = rf'(define\s+.*@{func_name}\(.*?\)\s*.*?\{{.*?\}})'
        m = re.search(pattern, ir, re.DOTALL)
        if not m:
            # Print full IR for debugging
            print(f"  Available functions:")
            for line in ir.split('\n'):
                if 'define' in line:
                    print(f"    {line[:80]}")
            raise RuntimeError(f"Function {func_name} not found")
        
        compiler = CFGCompilerV2(num_registers=num_regs, d_model=d_model)
        return compiler.compile(m.group(1))
    finally:
        os.unlink(c_file)
        if os.path.exists(ir_file):
            os.unlink(ir_file)


# ==================== Tests ====================

def run_tests():
    all_results = {}
    all_passed = True
    
    print("=" * 60)
    print("CFG COMPILER v2 — PHI nodes via path conditions")
    print("=" * 60)
    
    # Test 1: classify (3-way branch + PHI)
    print("\n--- Test 1: classify(x) ---")
    model, regs = compile_c("""
        int classify(int x) {
            if (x < 0) return -1;
            if (x == 0) return 0;
            if (x < 10) return 1;
            return 2;
        }
    """, "classify")
    print(f"  Disassembly:\n{model.disassemble()}")
    
    out_reg = regs.get('9', max(r for n, r in regs.items() if not n.startswith('_')))
    
    r = []
    for val, expected in [(-5, -1), (0, 0), (5, 1), (15, 2), (-100, -1), (9, 1), (10, 2)]:
        x = make_registers(8, 32, {regs['0']: float(val)})
        out = model(x)
        computed = out[0, out_reg, 0].item()
        p = abs(computed - expected) < 0.5
        r.append(p)
        if not p: all_passed = False
        print(f"  {'✓' if p else '✗'} classify({val}) = {round(computed, 2)} (expected {expected})")
    all_results["classify"] = {"pass": all(r), "correct": sum(r), "total": len(r)}
    
    # Test 2: abs via PHI
    print("\n--- Test 2: abs via two-block PHI ---")
    compiler = CFGCompilerV2(num_registers=32, d_model=8)
    model, regs = compiler.compile("""
    define i32 @abs_fn(i32 %0) {
      %2 = icmp slt i32 %0, 0
      br i1 %2, label %3, label %5

    3:
      %4 = sub i32 0, %0
      br label %6

    5:
      br label %6

    6:
      %7 = phi i32 [ %4, %3 ], [ %0, %5 ]
      ret i32 %7
    }
    """)
    print(f"  Disassembly:\n{model.disassemble()}")
    
    out_reg = regs['7']
    for val, expected in [(5, 5), (-7, 7), (0, 0), (-1, 1), (23, 23)]:
        x = make_registers(8, 32, {regs['0']: float(val)})
        out = model(x)
        computed = out[0, out_reg, 0].item()
        p = abs(computed - expected) < 0.5
        if not p: all_passed = False
        print(f"  {'✓' if p else '✗'} abs({val}) = {round(computed, 2)} (expected {expected})")
    all_results["abs_phi"] = {"pass": all_passed}
    
    # Test 3: max via select (still works?)
    print("\n--- Test 3: max(a,b) via clang ---")
    model, regs = compile_c(
        "int max_val(int a, int b) { return a > b ? a : b; }", "max_val")
    print(f"  Disassembly:\n{model.disassemble()}")
    
    out_reg = max(r for n, r in regs.items() if not n.startswith('_'))
    for a, b, exp in [(3, 7, 7), (10, 5, 10), (5, 5, 5), (-3, -8, -3)]:
        x = make_registers(8, 32, {regs['0']: float(a), regs['1']: float(b)})
        out = model(x)
        r = out[0, out_reg, 0].item()
        p = abs(r - exp) < 0.5
        if not p: all_passed = False
        print(f"  {'✓' if p else '✗'} max({a},{b}) = {round(r, 2)} (expected {exp})")
    all_results["max"] = {"pass": all_passed}
    
    # Test 4: clamp via clang
    print("\n--- Test 4: clamp(x, lo, hi) via clang ---")
    model, regs = compile_c("""
        int clamp(int x, int lo, int hi) {
            if (x < lo) return lo;
            if (x > hi) return hi;
            return x;
        }
    """, "clamp")
    print(f"  Disassembly:\n{model.disassemble()}")
    
    out_reg = max(r for n, r in regs.items() if not n.startswith('_'))
    for xv, lo, hi, exp in [(15, 0, 10, 10), (-5, 0, 10, 0), (5, 0, 10, 5)]:
        x = make_registers(8, 32, {regs['0']: float(xv), regs['1']: float(lo), regs['2']: float(hi)})
        out = model(x)
        r = out[0, out_reg, 0].item()
        p = abs(r - exp) < 0.5
        if not p: all_passed = False
        print(f"  {'✓' if p else '✗'} clamp({xv},{lo},{hi}) = {round(r, 2)} (expected {exp})")
    all_results["clamp"] = {"pass": all_passed}
    
    # Test 5: dist2 via clang (no PHI needed, regression test)
    print("\n--- Test 5: dist² (regression) ---")
    model, regs = compile_c("""
        int dist2(int x1, int y1, int x2, int y2) {
            int dx = x1 - x2;
            int dy = y1 - y2;
            return dx*dx + dy*dy;
        }
    """, "dist2")
    
    out_reg = max(r for n, r in regs.items() if not n.startswith('_'))
    for (x1,y1,x2,y2), exp in [((3,4,0,0), 25), ((6,8,3,4), 25), ((0,0,0,0), 0)]:
        x = make_registers(8, 32, {regs['0']: float(x1), regs['1']: float(y1), regs['2']: float(x2), regs['3']: float(y2)})
        out = model(x)
        r = out[0, out_reg, 0].item()
        p = abs(r - exp) < 0.5
        if not p: all_passed = False
        print(f"  {'✓' if p else '✗'} dist²({x1},{y1},{x2},{y2}) = {round(r, 2)} (expected {exp})")
    all_results["dist2"] = {"pass": all_passed}
    
    # Summary
    total = len(all_results)
    correct = sum(1 for v in all_results.values() if v["pass"])
    
    print(f"\n{'='*60}")
    print(f"CFG v2: {'ALL PASSED ✓' if all_passed else 'SOME FAILED ✗'} ({correct}/{total})")
    for name, v in all_results.items():
        s = f"{v['correct']}/{v['total']}" if 'correct' in v else ("✓" if v['pass'] else "✗")
        print(f"  {'✓' if v['pass'] else '✗'} {name} {s if 'correct' in v else ''}")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "features": ["phi_nodes", "path_conditions", "nested_branches", "condition_AND"],
        "tests": {k: {"pass": v["pass"]} for k, v in all_results.items()},
        "overall_pass": all_passed,
    }
    path = f"/workspace/autoresearch/logs/{log['timestamp']}_cfg_v2.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {path}")


if __name__ == "__main__":
    run_tests()
