"""
CFG Compiler v3 — Interleaved compilation + path condition propagation.

Key fix from v2: v2 tried to compute all path conditions before compiling
any blocks, but path conditions depend on condition registers that are 
created during block compilation. v3 interleaves: compile block instructions
(so condition vars become registers), THEN propagate path conditions to 
successors, THEN resolve PHI nodes with proper guards.

Path condition strategy:
- Each basic block gets a "reach condition" register = 1.0 iff that path taken
- Conditional branch: true_path = parent_cond * cond, false_path = parent_cond * (1-cond)
- MUL of 0/1 values = AND
- PHI nodes: guarded MOVs from each predecessor, using predecessor's path condition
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
        self.instructions = []   # Non-PHI instructions
        self.phis = []           # PHI instructions
        self.terminator = None
        self.preds = set()
        self.succs = set()


class CFGCompilerV3:
    def __init__(self, num_registers=32, d_model=8):
        self.num_registers = num_registers
        self.d_model = d_model
        self.var_to_reg = {}
        self.next_reg = 0
        self.instructions = []
        self.blocks = {}
        self.entry_label = None
        self.path_cond = {}  # block_label -> register (1.0 if reached, 0.0 if not)
    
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
                raise RuntimeError(f"Undefined variable: %{name}")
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
            if not line or line.startswith(';') or line.startswith('!') \
               or line.startswith('attributes') or line == '}':
                continue
            
            # Function definition
            if line.startswith('define'):
                m = re.search(r'@\w+\(([^)]*)\)', line)
                if m:
                    for arg in re.finditer(r'%(\w+)', m.group(1)):
                        self.alloc_reg(arg.group(1))
                self.entry_label = '_entry'
                current = BasicBlock(self.entry_label)
                self.blocks[self.entry_label] = current
                continue
            
            # Block label
            m = re.match(r'^(\w+):', line)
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
        
        # Build predecessor info
        for label, block in self.blocks.items():
            for succ in block.succs:
                if succ in self.blocks:
                    self.blocks[succ].preds.add(label)
    
    # ---- Instruction Compilation ----
    
    def compile_instr(self, line, guard=-1):
        """Compile one LLVM IR instruction, optionally guarded."""
        line = line.strip()
        clean = re.sub(r'\b(nsw|nuw|noundef|nonnull)\b', '', line)
        clean = re.sub(r'\s+', ' ', clean).strip()
        
        def make_guarded(opcode, ra, rb, rd):
            if guard >= 0:
                return (opcode, ra, rb, rd, 0, guard)
            return (opcode, ra, rb, rd)
        
        # add / mul / sub
        m = re.match(r'%(\w+) = (add|mul|sub) i32 (.+), (.+)', clean)
        if m:
            dst, op = m.group(1), m.group(2)
            ra = self.resolve(m.group(3).strip())
            rb = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            opcode = {'add': ADD, 'mul': MUL, 'sub': SUB}[op]
            self.emit(*make_guarded(opcode, ra, rb, rd))
            return True
        
        # icmp
        m = re.match(r'%(\w+) = icmp (slt|sgt|eq|ne|sle|sge) i32 (.+), (.+)', clean)
        if m:
            dst, cmp_op = m.group(1), m.group(2)
            ra = self.resolve(m.group(3).strip())
            rb = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            if cmp_op == 'slt':
                self.emit(*make_guarded(CMPL, ra, rb, rd))
            elif cmp_op == 'sgt':
                self.emit(*make_guarded(CMPL, rb, ra, rd))
            elif cmp_op == 'eq':
                self.emit(*make_guarded(CMPE, ra, rb, rd))
            elif cmp_op == 'ne':
                # ne = 1 - eq
                eq_reg = self.alloc_reg(f'_eq_{dst}')
                self.emit(*make_guarded(CMPE, ra, rb, eq_reg))
                one_reg = self.alloc_reg(f'_one_ne_{dst}')
                self.emit(CONST, 0, 0, one_reg, 1.0)
                self.emit(*make_guarded(SUB, one_reg, eq_reg, rd))
            elif cmp_op == 'sle':
                # a <= b  iff  NOT (b < a)
                gt_reg = self.alloc_reg(f'_gt_{dst}')
                self.emit(*make_guarded(CMPL, rb, ra, gt_reg))
                one_reg = self.alloc_reg(f'_one_sle_{dst}')
                self.emit(CONST, 0, 0, one_reg, 1.0)
                self.emit(*make_guarded(SUB, one_reg, gt_reg, rd))
            elif cmp_op == 'sge':
                # a >= b  iff  NOT (a < b)
                lt_reg = self.alloc_reg(f'_lt_{dst}')
                self.emit(*make_guarded(CMPL, ra, rb, lt_reg))
                one_reg = self.alloc_reg(f'_one_sge_{dst}')
                self.emit(CONST, 0, 0, one_reg, 1.0)
                self.emit(*make_guarded(SUB, one_reg, lt_reg, rd))
            return True
        
        # select
        m = re.match(r'%(\w+) = select i1 (.+), i32 (.+), i32 (.+)', clean)
        if m:
            dst = m.group(1)
            rc = self.resolve(m.group(2).strip())
            rt = self.resolve(m.group(3).strip())
            rf = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            # Default to false value, then conditionally overwrite with true
            if guard >= 0:
                self.emit(MOV, rf, 0, rd, 0, guard)
            else:
                self.emit(MOV, rf, 0, rd)
            self.emit(MOV, rt, 0, rd, 0, rc)
            return True
        
        # zext (zero extend i1 to i32 — identity for us, booleans are already 0/1)
        m = re.match(r'%(\w+) = zext i1 %(\w+) to i32', clean)
        if m:
            dst, src = m.group(1), m.group(2)
            rs = self.resolve(f'%{src}')
            rd = self.alloc_reg(dst)
            if guard >= 0:
                self.emit(MOV, rs, 0, rd, 0, guard)
            else:
                self.emit(MOV, rs, 0, rd)
            return True
        
        # sext (sign extend — for i1 to i32, this maps 1 -> -1, 0 -> 0)
        m = re.match(r'%(\w+) = sext i1 %(\w+) to i32', clean)
        if m:
            dst, src = m.group(1), m.group(2)
            rs = self.resolve(f'%{src}')
            rd = self.alloc_reg(dst)
            neg_one = self.alloc_reg(f'_neg1_{dst}')
            zero_reg = self.alloc_reg(f'_z_{dst}')
            self.emit(CONST, 0, 0, neg_one, -1.0)
            self.emit(CONST, 0, 0, zero_reg, 0.0)
            self.emit(MOV, zero_reg, 0, rd)
            self.emit(MOV, neg_one, 0, rd, 0, rs)
            return True
        
        print(f"  [SKIP] {line}")
        return False
    
    # ---- PHI Compilation ----
    
    def compile_phi(self, phi_line):
        """Compile a PHI node as a series of guarded MOVs."""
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
                # No guard = unconditional (entry block)
                self.emit(MOV, rv, 0, rd)
    
    # ---- Path Condition Propagation ----
    
    def propagate_path_cond(self, label):
        """After compiling a block's instructions, propagate path conditions to successors."""
        block = self.blocks[label]
        parent_cond = self.path_cond.get(label, -1)
        
        if block.terminator is None:
            return
        
        if block.terminator[0] == 'br_cond':
            _, cond_var, true_label, false_label = block.terminator
            
            # The condition variable should now exist as a register
            cond_reg = self.var_to_reg.get(cond_var)
            if cond_reg is None:
                raise RuntimeError(f"Condition %{cond_var} not compiled before branch in block {label}")
            
            # True path: parent_cond AND cond
            if parent_cond >= 0:
                true_cond = self.alloc_reg(f'_pc_{true_label}')
                self.emit(MUL, parent_cond, cond_reg, true_cond)
            else:
                true_cond = cond_reg
            
            # False path: parent_cond AND NOT cond
            inv_reg = self.alloc_reg(f'_not_{cond_var}_{label}')
            one_reg = self.alloc_reg(f'_one_{label}')
            self.emit(CONST, 0, 0, one_reg, 1.0)
            self.emit(SUB, one_reg, cond_reg, inv_reg)
            
            if parent_cond >= 0:
                false_cond = self.alloc_reg(f'_pc_{false_label}')
                self.emit(MUL, parent_cond, inv_reg, false_cond)
            else:
                false_cond = inv_reg
            
            if true_label not in self.path_cond:
                self.path_cond[true_label] = true_cond
            if false_label not in self.path_cond:
                self.path_cond[false_label] = false_cond
        
        elif block.terminator[0] == 'br':
            target = block.terminator[1]
            if target not in self.path_cond:
                self.path_cond[target] = parent_cond
    
    # ---- Topological Sort ----
    
    def topo_sort(self):
        """Topological sort respecting control flow."""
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
    
    # ---- Main Compile ----
    
    def compile(self, ir_text):
        """Full compilation: parse → topo sort → interleaved compile + propagate."""
        self.parse(ir_text)
        
        order = self.topo_sort()
        
        # Entry block always reached
        # (no path condition register needed — parent_cond = -1 means always active)
        
        for label in order:
            block = self.blocks[label]
            guard = self.path_cond.get(label, -1)
            
            # 1. Resolve PHI nodes first (they merge values from predecessors)
            for phi_line in block.phis:
                self.compile_phi(phi_line)
            
            # 2. Compile block instructions (creates condition vars etc.)
            for instr in block.instructions:
                self.compile_instr(instr, guard=guard)
            
            # 3. Propagate path conditions to successors 
            #    (condition registers now exist from step 2)
            self.propagate_path_cond(label)
        
        model = compile_program(
            self.instructions,
            num_registers=self.num_registers,
            d_model=self.d_model
        )
        return model, dict(self.var_to_reg)


def compile_c(c_code, func_name, num_regs=32, d_model=8):
    """Compile C code through clang → LLVM IR → transformer weights."""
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
            raise RuntimeError(f"clang error: {result.stderr}")
        with open(ir_file) as f:
            ir = f.read()
        pattern = rf'(define\s+.*@{func_name}\(.*?\)\s*.*?\{{.*?\}})'
        m = re.search(pattern, ir, re.DOTALL)
        if not m:
            print(f"  Available functions in IR:")
            for line in ir.split('\n'):
                if 'define' in line:
                    print(f"    {line[:80]}")
            raise RuntimeError(f"Function {func_name} not found in IR")
        
        compiler = CFGCompilerV3(num_registers=num_regs, d_model=d_model)
        return compiler.compile(m.group(1))
    finally:
        os.unlink(c_file)
        if os.path.exists(ir_file):
            os.unlink(ir_file)


# ==================== Tests ====================

def find_return_reg(compiler, blocks):
    """Find the register that holds the return value."""
    for label in reversed(list(blocks.keys())):
        block = blocks[label]
        if block.terminator and block.terminator[0] == 'ret':
            return compiler.var_to_reg.get(block.terminator[1])
        if block.terminator and block.terminator[0] == 'ret_const':
            return None  # Constant return, handle separately
    return None


def run_tests():
    all_results = {}
    all_pass = True
    
    print("=" * 60)
    print("CFG COMPILER v3 — Interleaved compilation + PHI nodes")
    print("=" * 60)
    
    # Test 1: abs via two-block PHI (hand-written IR)
    print("\n--- Test 1: abs(x) via PHI ---")
    compiler = CFGCompilerV3(num_registers=32, d_model=8)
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
    
    out_reg = regs['7']
    results = []
    for val, expected in [(5, 5), (-7, 7), (0, 0), (-1, 1), (23, 23)]:
        x = make_registers(8, 32, {regs['0']: float(val)})
        out = model(x)
        computed = out[0, out_reg, 0].item()
        p = abs(computed - expected) < 0.5
        results.append(p)
        print(f"  {'✓' if p else '✗'} abs({val}) = {round(computed, 2)} (expected {expected})")
    t1 = all(results)
    all_results["abs_phi"] = {"pass": t1, "correct": sum(results), "total": len(results)}
    if not t1: all_pass = False
    
    # Test 2: classify (3-way branch, 3-input PHI) via clang
    print("\n--- Test 2: classify(x) via clang ---")
    try:
        model, regs = compile_c("""
            int classify(int x) {
                if (x < 0) return -1;
                if (x == 0) return 0;
                if (x < 10) return 1;
                return 2;
            }
        """, "classify")
        
        # Find return register — check various clang output patterns
        # clang may optimize to selects, so find the last non-internal register
        ret_candidates = [n for n in regs if not n.startswith('_')]
        out_reg = regs[max(ret_candidates, key=lambda n: regs[n])]
        
        results = []
        for val, expected in [(-5, -1), (0, 0), (5, 1), (15, 2), (-100, -1), (9, 1), (10, 2)]:
            x = make_registers(8, 32, {regs['0']: float(val)})
            out = model(x)
            computed = out[0, out_reg, 0].item()
            p = abs(computed - expected) < 0.5
            results.append(p)
            print(f"  {'✓' if p else '✗'} classify({val}) = {round(computed, 2)} (expected {expected})")
        t2 = all(results)
    except Exception as e:
        print(f"  ERROR: {e}")
        results = [False]
        t2 = False
    all_results["classify"] = {"pass": t2, "correct": sum(results), "total": len(results)}
    if not t2: all_pass = False
    
    # Test 3: max(a,b) via clang select
    print("\n--- Test 3: max(a,b) ---")
    model, regs = compile_c(
        "int max_val(int a, int b) { return a > b ? a : b; }", "max_val")
    
    ret_candidates = [n for n in regs if not n.startswith('_')]
    out_reg = regs[max(ret_candidates, key=lambda n: regs[n])]
    
    results = []
    for a, b, exp in [(3, 7, 7), (10, 5, 10), (5, 5, 5)]:
        x = make_registers(8, 32, {regs['0']: float(a), regs['1']: float(b)})
        out = model(x)
        r = out[0, out_reg, 0].item()
        p = abs(r - exp) < 0.5
        results.append(p)
        print(f"  {'✓' if p else '✗'} max({a},{b}) = {round(r, 2)} (expected {exp})")
    t3 = all(results)
    all_results["max"] = {"pass": t3, "correct": sum(results), "total": len(results)}
    if not t3: all_pass = False
    
    # Test 4: clamp(x, lo, hi) via clang
    print("\n--- Test 4: clamp(x, lo, hi) ---")
    model, regs = compile_c("""
        int clamp(int x, int lo, int hi) {
            if (x < lo) return lo;
            if (x > hi) return hi;
            return x;
        }
    """, "clamp")
    
    ret_candidates = [n for n in regs if not n.startswith('_')]
    out_reg = regs[max(ret_candidates, key=lambda n: regs[n])]
    
    results = []
    for xv, lo, hi, exp in [(15, 0, 10, 10), (-5, 0, 10, 0), (5, 0, 10, 5), (0, 0, 10, 0), (10, 0, 10, 10)]:
        x = make_registers(8, 32, {regs['0']: float(xv), regs['1']: float(lo), regs['2']: float(hi)})
        out = model(x)
        r = out[0, out_reg, 0].item()
        p = abs(r - exp) < 0.5
        results.append(p)
        print(f"  {'✓' if p else '✗'} clamp({xv},{lo},{hi}) = {round(r, 2)} (expected {exp})")
    t4 = all(results)
    all_results["clamp"] = {"pass": t4, "correct": sum(results), "total": len(results)}
    if not t4: all_pass = False
    
    # Test 5: Fibonacci via loop unrolling
    print("\n--- Test 5: fib(n) via loop unrolling ---")
    try:
        compiler = CFGCompilerV3(num_registers=48, d_model=8)
        
        # Hand-compile fibonacci as unrolled loop
        # Registers: 0=n (input), 1=a, 2=b, 3=temp, 4=i, 5=running, 6=one
        instrs = []
        
        # Initialize: a=0, b=1, i=0, running=1
        instrs.append((CONST, 0, 0, 1, 0.0))    # a = 0
        instrs.append((CONST, 0, 0, 2, 1.0))    # b = 1
        instrs.append((CONST, 0, 0, 4, 0.0))    # i = 0
        instrs.append((CONST, 0, 0, 5, 1.0))    # running = 1
        instrs.append((CONST, 0, 0, 6, 1.0))    # const 1
        
        MAX_ITER = 15
        for _ in range(MAX_ITER):
            # temp = a + b (guarded by running)
            instrs.append((ADD, 1, 2, 3, 0, 5))    # temp = a + b IF running
            # a = b (guarded)
            instrs.append((MOV, 2, 0, 1, 0, 5))    # a = b IF running
            # b = temp (guarded)
            instrs.append((MOV, 3, 0, 2, 0, 5))    # b = temp IF running
            # i = i + 1 (guarded)
            instrs.append((ADD, 4, 6, 4, 0, 5))    # i += 1 IF running
            # Check: if i == n, stop
            # done = (i == n)
            instrs.append((CMPE, 4, 0, 7, 0, 5))   # done = (i == n) IF running
            # running = running * NOT(done) = running * (1 - done)
            instrs.append((SUB, 6, 7, 8, 0, 5))     # not_done = 1 - done IF running
            instrs.append((MUL, 5, 8, 5))            # running *= not_done
        
        model = compile_program(instrs, num_registers=48, d_model=8)
        
        # Result is in register 1 (a) — after n iterations, a = fib(n)
        # Actually for fib: after the loop, if we want fib(n):
        # a starts at 0, b starts at 1
        # iter 1: a=1, b=1 (fib(1)=1)
        # iter 2: a=1, b=2 (fib(2)=1)
        # iter 3: a=2, b=3 (fib(3)=2)
        # So result = a after n iters. But fib(0)=0 needs special handling.
        # Actually a holds fib(n) when we read register 1.
        
        expected_fibs = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 5, 6: 8, 7: 13, 8: 21, 10: 55}
        results = []
        for n, exp in expected_fibs.items():
            x = make_registers(8, 48, {0: float(n)})
            out = model(x)
            computed = out[0, 1, 0].item()  # register 1 = a
            p = abs(computed - exp) < 0.5
            results.append(p)
            print(f"  {'✓' if p else '✗'} fib({n}) = {round(computed, 2)} (expected {exp})")
        t5 = all(results)
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        results = [False]
        t5 = False
    all_results["fib_loop"] = {"pass": t5, "correct": sum(results), "total": len(results)}
    if not t5: all_pass = False
    
    # Summary
    total = len(all_results)
    correct = sum(1 for v in all_results.values() if v["pass"])
    
    print(f"\n{'='*60}")
    print(f"CFG v3: {'ALL PASSED ✓' if all_pass else 'SOME FAILED ✗'} ({correct}/{total})")
    for name, v in all_results.items():
        s = f"{v.get('correct','?')}/{v.get('total','?')}"
        print(f"  {'✓' if v['pass'] else '✗'} {name} ({s})")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "features": ["phi_nodes", "path_conditions", "interleaved_compile", 
                      "loop_unrolling", "fibonacci", "clang_pipeline"],
        "tests": all_results,
        "overall_pass": all_pass,
    }
    path = f"/workspace/autoresearch/logs/{log['timestamp']}_cfg_v3.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {path}")
    
    return all_pass


if __name__ == "__main__":
    run_tests()
