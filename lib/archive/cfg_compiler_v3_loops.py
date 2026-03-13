"""
CFG Compiler v3 with Loop Support — FIXED.

Key insight for loop PHI nodes: PHI updates from back-edges are PARALLEL 
assignments. %6 = phi [%5, %3] means "a gets the value b had at the START 
of this iteration." Implementation: snapshot all PHI sources BEFORE updating 
any PHI destinations. Use temporary registers for the snapshot.

Handles clang -O1 output: self-loops, multi-PHI headers, early-exit paths,
exit-block PHIs that merge loop results with pre-loop values.
"""

import re
import sys
import subprocess
import tempfile
import os
import torch
import json
from datetime import datetime
from collections import OrderedDict

sys.path.insert(0, '/workspace/autoresearch/lib')
from weight_compiler import (
    compile_program, make_registers,
    ADD, MUL, SUB, MOV, CONST, CMPL, CMPE, NOP
)


class BasicBlock:
    def __init__(self, label):
        self.label = label
        self.instructions = []
        self.phis = []
        self.terminator = None
        self.preds = set()
        self.succs = set()


class CFGCompilerV3Loops:
    def __init__(self, num_registers=48, d_model=8, max_unroll=20):
        self.num_registers = num_registers
        self.d_model = d_model
        self.max_unroll = max_unroll
        self.var_to_reg = {}
        self.next_reg = 0
        self.instructions = []
        self.blocks = OrderedDict()
        self.entry_label = None
        self.path_cond = {}
    
    def alloc_reg(self, name):
        name = str(name)
        if name in self.var_to_reg:
            return self.var_to_reg[name]
        reg = self.next_reg
        if reg >= self.num_registers:
            raise RuntimeError(f"Register overflow: {name} at {reg}/{self.num_registers}")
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
    
    def parse(self, ir_text):
        lines = ir_text.strip().split('\n')
        current = None
        for line in lines:
            line = line.strip()
            if not line or line.startswith(';') or line.startswith('!') \
               or line.startswith('attributes') or line == '}':
                continue
            if line.startswith('define'):
                m = re.search(r'@\w+\(([^)]*)\)', line)
                if m:
                    for arg in re.finditer(r'%(\w+)', m.group(1)):
                        self.alloc_reg(arg.group(1))
                self.entry_label = '_entry'
                current = BasicBlock(self.entry_label)
                self.blocks[self.entry_label] = current
                continue
            m = re.match(r'^(\w+):', line)
            if m:
                label = m.group(1)
                current = BasicBlock(label)
                self.blocks[label] = current
                continue
            if current is None:
                continue
            if '= phi ' in line:
                current.phis.append(line)
                continue
            m = re.match(r'br i1 %(\w+), label %(\w+), label %(\w+)', line)
            if m:
                current.terminator = ('br_cond', m.group(1), m.group(2), m.group(3))
                current.succs.add(m.group(2))
                current.succs.add(m.group(3))
                continue
            m = re.match(r'br label %(\w+)', line)
            if m:
                current.terminator = ('br', m.group(1))
                current.succs.add(m.group(1))
                continue
            m = re.match(r'ret i32 %(\w+)', line)
            if m:
                current.terminator = ('ret', m.group(1))
                continue
            m = re.match(r'ret i32 (-?\d+)', line)
            if m:
                current.terminator = ('ret_const', m.group(1))
                continue
            current.instructions.append(line)
        
        for label, block in self.blocks.items():
            for succ in block.succs:
                if succ in self.blocks:
                    self.blocks[succ].preds.add(label)
    
    def detect_back_edges(self):
        """DFS to find back-edges (loops)."""
        visited = set()
        in_stack = set()
        back_edges = []
        def dfs(label):
            visited.add(label)
            in_stack.add(label)
            block = self.blocks.get(label)
            if block:
                for succ in block.succs:
                    if succ in in_stack:
                        back_edges.append((label, succ))
                    elif succ not in visited and succ in self.blocks:
                        dfs(succ)
            in_stack.remove(label)
        dfs(self.entry_label)
        return back_edges
    
    def find_loop_body(self, header, latch):
        body = {header}
        if header == latch:
            return body
        worklist = [latch]
        body.add(latch)
        while worklist:
            n = worklist.pop()
            block = self.blocks.get(n)
            if block:
                for pred in block.preds:
                    if pred not in body:
                        body.add(pred)
                        worklist.append(pred)
        return body
    
    def compile_instr(self, line, guard=-1):
        line = line.strip()
        clean = re.sub(r'\b(nsw|nuw|noundef|nonnull)\b', '', line)
        clean = re.sub(r'\s+', ' ', clean).strip()
        
        def guarded(opcode, ra, rb, rd):
            return (opcode, ra, rb, rd, 0, guard) if guard >= 0 else (opcode, ra, rb, rd)
        
        m = re.match(r'%(\w+) = (add|mul|sub) i32 (.+), (.+)', clean)
        if m:
            dst, op = m.group(1), m.group(2)
            ra = self.resolve(m.group(3).strip())
            rb = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            opcode = {'add': ADD, 'mul': MUL, 'sub': SUB}[op]
            self.emit(*guarded(opcode, ra, rb, rd))
            return True
        
        m = re.match(r'%(\w+) = icmp (slt|sgt|eq|ne|sle|sge) i32 (.+), (.+)', clean)
        if m:
            dst, cmp_op = m.group(1), m.group(2)
            ra = self.resolve(m.group(3).strip())
            rb = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            if cmp_op == 'slt':
                self.emit(*guarded(CMPL, ra, rb, rd))
            elif cmp_op == 'sgt':
                self.emit(*guarded(CMPL, rb, ra, rd))
            elif cmp_op == 'eq':
                self.emit(*guarded(CMPE, ra, rb, rd))
            elif cmp_op == 'ne':
                eq_r = self.alloc_reg(f'_eq_{dst}')
                self.emit(*guarded(CMPE, ra, rb, eq_r))
                one_r = self.alloc_reg(f'_1ne_{dst}')
                self.emit(CONST, 0, 0, one_r, 1.0)
                self.emit(*guarded(SUB, one_r, eq_r, rd))
            elif cmp_op == 'sle':
                gt_r = self.alloc_reg(f'_gt_{dst}')
                self.emit(*guarded(CMPL, rb, ra, gt_r))
                one_r = self.alloc_reg(f'_1sle_{dst}')
                self.emit(CONST, 0, 0, one_r, 1.0)
                self.emit(*guarded(SUB, one_r, gt_r, rd))
            elif cmp_op == 'sge':
                lt_r = self.alloc_reg(f'_lt_{dst}')
                self.emit(*guarded(CMPL, ra, rb, lt_r))
                one_r = self.alloc_reg(f'_1sge_{dst}')
                self.emit(CONST, 0, 0, one_r, 1.0)
                self.emit(*guarded(SUB, one_r, lt_r, rd))
            return True
        
        m = re.match(r'%(\w+) = select i1 (.+), i32 (.+), i32 (.+)', clean)
        if m:
            dst = m.group(1)
            rc = self.resolve(m.group(2).strip())
            rt = self.resolve(m.group(3).strip())
            rf = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            self.emit(MOV, rf, 0, rd) if guard < 0 else self.emit(MOV, rf, 0, rd, 0, guard)
            self.emit(MOV, rt, 0, rd, 0, rc)
            return True
        
        m = re.match(r'%(\w+) = zext i1 %(\w+) to i32', clean)
        if m:
            rs = self.resolve(f'%{m.group(2)}')
            rd = self.alloc_reg(m.group(1))
            self.emit(MOV, rs, 0, rd) if guard < 0 else self.emit(MOV, rs, 0, rd, 0, guard)
            return True
        
        print(f"  [SKIP] {line}")
        return False
    
    def compile_loop(self, header_label, body_blocks):
        """Compile a loop by unrolling with guarded execution.
        
        Key: PHI updates are parallel assignments. We snapshot ALL source values
        into reusable temp registers BEFORE updating any destination registers.
        Snapshot registers are allocated once and reused across iterations.
        """
        header = self.blocks[header_label]
        
        # Parse PHIs: separate init (from outside loop) and update (from inside loop)
        phi_info = []
        for phi_line in header.phis:
            clean = re.sub(r'\s+', ' ', phi_line).strip()
            m = re.match(r'%(\w+) = phi i32 (.+)', clean)
            if not m:
                continue
            dst = m.group(1)
            pairs = re.findall(r'\[\s*(.+?)\s*,\s*%(\w+)\s*\]', m.group(2))
            init_val = None
            update_val = None
            for val, from_blk in pairs:
                if from_blk in body_blocks:
                    update_val = val.strip()
                else:
                    init_val = val.strip()
            phi_info.append((dst, init_val, update_val))
        
        # Allocate control registers
        running = self.alloc_reg(f'_lrun_{header_label}')
        one = self.alloc_reg(f'_lone_{header_label}')
        inv_reg = self.alloc_reg(f'_linv_{header_label}')  # Reusable inversion temp
        exit_temp = self.alloc_reg(f'_lexit_{header_label}')  # Reusable exit check temp
        self.emit(CONST, 0, 0, one, 1.0)
        self.emit(CONST, 0, 0, running, 1.0)
        
        # Allocate REUSABLE snapshot registers (one per PHI, reused each iteration)
        snap_regs = {}
        for dst, _, update_val in phi_info:
            if update_val and update_val.startswith('%'):
                snap_regs[dst] = self.alloc_reg(f'_snap_{dst}')
        
        # Initialize PHI vars from their init values
        for dst, init_val, _ in phi_info:
            if init_val is not None:
                rv = self.resolve(init_val)
                rd = self.alloc_reg(dst)
                self.emit(MOV, rv, 0, rd)
        
        # Determine body block order (exclude header for non-self-loops)
        body_order = []
        if header_label in body_blocks and len(body_blocks) > 1:
            visited = set()
            def walk(lbl):
                if lbl in visited or lbl not in body_blocks or lbl == header_label:
                    return
                visited.add(lbl)
                body_order.append(lbl)
                for s in self.blocks[lbl].succs:
                    walk(s)
            for s in header.succs:
                if s in body_blocks and s != header_label:
                    walk(s)
        
        # Unroll
        for iteration in range(self.max_unroll):
            # 1. Compile header instructions (creates condition vars etc.)
            for instr in header.instructions:
                self.compile_instr(instr, guard=running)
            
            # 2. Check exit condition from header's branch
            if header.terminator and header.terminator[0] == 'br_cond':
                _, cond_var, true_l, false_l = header.terminator
                cond_reg = self.var_to_reg.get(cond_var)
                if cond_reg is not None:
                    # Determine: does true branch EXIT or CONTINUE the loop?
                    true_in_loop = true_l in body_blocks
                    false_in_loop = false_l in body_blocks
                    
                    if true_in_loop and not false_in_loop:
                        # true = continue, false = exit
                        # running = running AND cond
                        self.emit(MUL, running, cond_reg, running)
                    elif false_in_loop and not true_in_loop:
                        # false = continue, true = exit
                        # running = running AND NOT(cond)
                        self.emit(SUB, one, cond_reg, inv_reg)
                        self.emit(MUL, running, inv_reg, running)
                    # If both in loop (unusual) or neither (shouldn't happen), skip
            
            # 3. Compile body blocks (non-header)
            for lbl in body_order:
                block = self.blocks[lbl]
                for instr in block.instructions:
                    self.compile_instr(instr, guard=running)
                
                # Check for exit conditions in body/latch blocks too
                if block.terminator and block.terminator[0] == 'br_cond':
                    _, cv, tl, fl = block.terminator
                    cr = self.var_to_reg.get(cv)
                    if cr is not None:
                        tl_in = tl in body_blocks
                        fl_in = fl in body_blocks
                        if tl_in and not fl_in:
                            self.emit(MUL, running, cr, running)
                        elif fl_in and not tl_in:
                            self.emit(SUB, one, cr, inv_reg)
                            self.emit(MUL, running, inv_reg, running)
            
            # 4. PHI updates — PARALLEL ASSIGNMENT via reusable snapshots
            # Snapshot all source values first
            for dst, _, update_val in phi_info:
                if dst in snap_regs and update_val and update_val.startswith('%'):
                    src_name = update_val[1:]
                    if src_name in self.var_to_reg:
                        self.emit(MOV, self.var_to_reg[src_name], 0, snap_regs[dst], 0, running)
            
            # Then assign from snapshots
            for dst, _, update_val in phi_info:
                rd = self.var_to_reg.get(dst)
                if rd is None:
                    continue
                if dst in snap_regs:
                    self.emit(MOV, snap_regs[dst], 0, rd, 0, running)
                elif update_val and not update_val.startswith('%'):
                    rv = self.resolve(update_val)
                    self.emit(MOV, rv, 0, rd, 0, running)
        
        return running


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
    
    def propagate_path_cond(self, label):
        block = self.blocks[label]
        parent_cond = self.path_cond.get(label, -1)
        if block.terminator is None:
            return
        if block.terminator[0] == 'br_cond':
            _, cond_var, true_label, false_label = block.terminator
            cond_reg = self.var_to_reg.get(cond_var)
            if cond_reg is None:
                return
            if parent_cond >= 0:
                true_cond = self.alloc_reg(f'_pc_{true_label}')
                self.emit(MUL, parent_cond, cond_reg, true_cond)
            else:
                true_cond = cond_reg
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
    
    def compile(self, ir_text):
        self.parse(ir_text)
        
        # Detect loops
        back_edges = self.detect_back_edges()
        loop_headers = {}  # header -> body_blocks
        all_loop_blocks = set()
        for latch, header in back_edges:
            body = self.find_loop_body(header, latch)
            loop_headers[header] = body
            all_loop_blocks.update(body)
        
        # Process blocks in parse order
        for label in list(self.blocks.keys()):
            if label in all_loop_blocks:
                if label in loop_headers:
                    self.compile_loop(label, loop_headers[label])
                continue
            
            # Acyclic block
            block = self.blocks[label]
            guard = self.path_cond.get(label, -1)
            
            for phi_line in block.phis:
                self.compile_phi(phi_line)
            for instr in block.instructions:
                self.compile_instr(instr, guard=guard)
            self.propagate_path_cond(label)
        
        model = compile_program(
            self.instructions,
            num_registers=self.num_registers,
            d_model=self.d_model
        )
        return model, dict(self.var_to_reg)


def compile_c_loops(c_code, func_name, num_regs=48, d_model=8, max_unroll=20):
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
            print("IR functions:")
            for l in ir.split('\n'):
                if 'define' in l: print(f"  {l[:80]}")
            raise RuntimeError(f"{func_name} not found")
        return CFGCompilerV3Loops(num_registers=num_regs, d_model=d_model, max_unroll=max_unroll).compile(m.group(1))
    finally:
        os.unlink(c_file)
        if os.path.exists(ir_file): os.unlink(ir_file)


# ==================== Tests ====================

def run_tests():
    all_results = {}
    all_pass = True
    
    print("=" * 60)
    print("CFG v3 + LOOPS — C → clang O1 → Transformer")
    print("=" * 60)
    
    # Test 1: Fibonacci via C
    print("\n--- Test 1: fib(n) via C loop ---")
    try:
        # Use hand-written IR matching clang O1 output
        compiler = CFGCompilerV3Loops(num_registers=48, d_model=8, max_unroll=15)
        model, regs = compiler.compile("""
        define i32 @fib(i32 %0) {
          %2 = icmp slt i32 %0, 2
          br i1 %2, label %10, label %3
        
        3:
          %4 = phi i32 [ %8, %3 ], [ 2, %1 ]
          %5 = phi i32 [ %7, %3 ], [ 1, %1 ]
          %6 = phi i32 [ %5, %3 ], [ 0, %1 ]
          %7 = add i32 %5, %6
          %8 = add i32 %4, 1
          %9 = icmp eq i32 %4, %0
          br i1 %9, label %10, label %3
        
        10:
          %11 = phi i32 [ %0, %1 ], [ %7, %3 ]
          ret i32 %11
        }
        """)
        
        out_reg = regs.get('11')
        if out_reg is None:
            # Try to find result register
            for n, r in sorted(regs.items(), key=lambda x: x[1], reverse=True):
                if not n.startswith('_'):
                    out_reg = r
                    break
        
        results = []
        for n, exp in [(0, 0), (1, 1), (2, 1), (3, 2), (5, 5), (8, 21), (10, 55), (14, 377)]:
            x = make_registers(8, 48, {regs['0']: float(n)})
            out = model(x)
            computed = out[0, out_reg, 0].item()
            p = abs(computed - exp) < 0.5
            results.append(p)
            if not p: all_pass = False
            print(f"  {'✓' if p else '✗'} fib({n}) = {round(computed, 2)} (expected {exp})")
        all_results["fib"] = {"pass": all(results), "correct": sum(results), "total": len(results)}
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        all_results["fib"] = {"pass": False, "correct": 0, "total": 1}
        all_pass = False
    
    # Test 2: clamp (acyclic regression)
    print("\n--- Test 2: clamp (acyclic) ---")
    try:
        model, regs = compile_c_loops("""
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
            x = make_registers(8, 48, {regs['0']: float(xv), regs['1']: float(lo), regs['2']: float(hi)})
            out = model(x)
            r = out[0, out_reg, 0].item()
            p = abs(r - exp) < 0.5
            results.append(p)
            if not p: all_pass = False
            print(f"  {'✓' if p else '✗'} clamp({xv},{lo},{hi}) = {round(r, 2)} (expected {exp})")
        all_results["clamp"] = {"pass": all(results), "correct": sum(results), "total": len(results)}
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        all_results["clamp"] = {"pass": False, "correct": 0, "total": 1}
        all_pass = False
    
    # Test 3: max (acyclic regression)
    print("\n--- Test 3: max(a,b) ---")
    try:
        model, regs = compile_c_loops(
            "int max_val(int a, int b) { return a > b ? a : b; }", "max_val")
        ret_candidates = [n for n in regs if not n.startswith('_')]
        out_reg = regs[max(ret_candidates, key=lambda n: regs[n])]
        results = []
        for a, b, exp in [(3, 7, 7), (10, 5, 10), (5, 5, 5)]:
            x = make_registers(8, 48, {regs['0']: float(a), regs['1']: float(b)})
            out = model(x)
            r = out[0, out_reg, 0].item()
            p = abs(r - exp) < 0.5
            results.append(p)
            if not p: all_pass = False
            print(f"  {'✓' if p else '✗'} max({a},{b}) = {round(r, 2)} (expected {exp})")
        all_results["max"] = {"pass": all(results), "correct": sum(results), "total": len(results)}
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        all_results["max"] = {"pass": False, "correct": 0, "total": 1}
        all_pass = False
    
    # Test 4: abs via PHI (hand-written IR)
    print("\n--- Test 4: abs(x) via PHI ---")
    try:
        compiler = CFGCompilerV3Loops(num_registers=48, d_model=8)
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
        for val, exp in [(5, 5), (-7, 7), (0, 0), (-1, 1), (23, 23)]:
            x = make_registers(8, 48, {regs['0']: float(val)})
            out = model(x)
            r = out[0, out_reg, 0].item()
            p = abs(r - exp) < 0.5
            results.append(p)
            if not p: all_pass = False
            print(f"  {'✓' if p else '✗'} abs({val}) = {round(r, 2)} (expected {exp})")
        all_results["abs"] = {"pass": all(results), "correct": sum(results), "total": len(results)}
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        all_results["abs"] = {"pass": False, "correct": 0, "total": 1}
        all_pass = False
    
    # Summary
    total = len(all_results)
    correct = sum(1 for v in all_results.values() if v["pass"])
    print(f"\n{'='*60}")
    print(f"CFG v3+LOOPS: {'ALL PASSED ✓' if all_pass else 'SOME FAILED ✗'} ({correct}/{total})")
    for name, v in all_results.items():
        s = f"{v['correct']}/{v['total']}"
        print(f"  {'✓' if v['pass'] else '✗'} {name} ({s})")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "features": ["loop_detection", "phi_parallel_assign", "self_loop",
                      "exit_phi", "clang_pipeline", "acyclic_regression"],
        "tests": all_results,
        "overall_pass": all_pass,
    }
    path = f"/workspace/autoresearch/logs/{log['timestamp']}_cfg_v3_loops.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {path}")
    return all_pass

if __name__ == "__main__":
    run_tests()
