"""
Full Compiler v2 — Extended LLVM IR support.

New features over v1:
- Numbered SSA variables (%0, %1, etc.) from clang output
- LLVM intrinsics: @llvm.abs.i32
- Bitwise: and, or, xor (on integer 0/1 values)
- srem (signed remainder) via iterative subtraction
- sext/zext/trunc type casts
- Negative constants in operands
"""

import re
import sys
import subprocess


def _canonicalize_modern_clang_ir(ir: str) -> str:
    """Lower Clang 16+ scalar intrinsics (@llvm.smax/smin/abs.i32) back to icmp+select."""
    out = []
    idx = 0
    for line in ir.splitlines():
        s = line.strip()
        m = re.match(r"^(%\w+)\s*=\s*(?:tail\s+)?call\s+[^@]*@llvm\.(smax|smin)\.i32\(i32\s+([^,]+),\s*i32\s+([^)]+)\)", s)
        if m:
            dst, kind, a, b = m.group(1), m.group(2), m.group(3).strip(), m.group(4).strip()
            pred = "sgt" if kind == "smax" else "slt"
            c = f"%__canon_cmp_{idx}"
            idx += 1
            out.append(f"  {c} = icmp {pred} i32 {a}, {b}")
            out.append(f"  {dst} = select i1 {c}, i32 {a}, i32 {b}")
            continue
        m_abs = re.match(r"^(%\w+)\s*=\s*(?:tail\s+)?call\s+[^@]*@llvm\.abs\.i32\(i32\s+([^,]+),\s*i1\s+[^)]+\)", s)
        if m_abs:
            dst, a = m_abs.group(1), m_abs.group(2).strip()
            c = f"%__canon_cmp_{idx}"
            n = f"%__canon_neg_{idx}"
            idx += 1
            out.append(f"  {c} = icmp slt i32 {a}, 0")
            out.append(f"  {n} = sub i32 0, {a}")
            out.append(f"  {dst} = select i1 {c}, i32 {n}, i32 {a}")
            continue
        out.append(line)
    return "\n".join(out)

def _find_clang() -> str:
    import glob, shutil
    env_c = os.environ.get("CLANG")
    if env_c and shutil.which(env_c):
        return env_c
    for cand in ("clang-14", "clang", "clang-19", "clang-18", "clang-17", "clang-16", "clang-15"):
        if shutil.which(cand):
            return cand
    for cand in sorted(glob.glob("/usr/lib/llvm-*/bin/clang"), reverse=True):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return "clang"

import tempfile
import os
import torch
import json
from datetime import datetime
from collections import OrderedDict

sys.path.insert(0, '/workspace/autoresearch/lib')
from weight_compiler_v2 import (
    compile_program, make_registers,
    ADD, MUL, SUB, MOV, CONST, CMPL, CMPE, NOP, RECIP, ROUND
)


class BasicBlock:
    def __init__(self, label):
        self.label = label
        self.instructions = []
        self.phis = []
        self.terminator = None
        self.preds = set()
        self.succs = set()


class FullCompilerV2:
    """Extended LLVM IR -> Transformer compiler."""
    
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
        self.arg_count = 0
        self._const_cache = {}  # Cache for shared constant registers
    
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
        m = re.match(r'i\d+ (.+)', operand)
        if m:
            operand = m.group(1).strip()
        if operand.startswith('%'):
            name = operand[1:]
            if name not in self.var_to_reg:
                raise RuntimeError(f"Undefined: %{name}")
            return self.var_to_reg[name]
        if operand in ('true', '1'):
            val = 1.0
        elif operand in ('false', '0'):
            val = 0.0
        else:
            val = float(operand)
        # Cache constants: reuse register for same value
        if val in self._const_cache:
            return self._const_cache[val]
        reg = self.alloc_reg(f"_c{val}")
        self.instructions.append((CONST, 0, 0, reg, val))
        self._const_cache[val] = reg
        return reg
    
    def emit(self, *instr):
        self.instructions.append(instr)
    
    def parse(self, ir_text):
        lines = ir_text.strip().split('\n')
        current = None
        for line in lines:
            line = line.strip()
            if not line or line.startswith(';') or line.startswith('!') \
               or line.startswith('attributes') or line.startswith('declare') \
               or line == '}':
                continue
            if line.startswith('source_filename') or line.startswith('target'):
                continue
            if line.startswith('define'):
                m = re.search(r'@(\w+)\(([^)]*)\)', line)
                if m:
                    self.func_name = m.group(1)
                    args_str = m.group(2)
                    if args_str.strip():
                        for arg_m in re.finditer(r'i\d+\s+(?:noundef\s+)?%(\w+)', args_str):
                            self.alloc_reg(arg_m.group(1))
                            self.arg_count += 1
                self.entry_label = '_entry'
                current = BasicBlock(self.entry_label)
                self.blocks[self.entry_label] = current
                continue
            m = re.match(r'^(\w+):\s*', line)
            if m:
                label = m.group(1)
                # If _entry block is empty, merge this label as entry
                if self.entry_label == '_entry' and '_entry' in self.blocks:
                    entry_blk = self.blocks['_entry']
                    if not entry_blk.instructions and not entry_blk.phis and entry_blk.terminator is None:
                        del self.blocks['_entry']
                        self.entry_label = label
                current = BasicBlock(label)
                self.blocks[label] = current
                continue
                continue
            if current is None:
                continue
            if '= phi ' in line:
                current.phis.append(line)
                continue
            m = re.match(r'br i1 (.+), label %(\w+), label %(\w+)', line)
            if m:
                cond = m.group(1).strip()
                if cond.startswith('%'):
                    cond_name = cond[1:]
                else:
                    cond_name = cond
                current.terminator = ('br_cond', cond_name, m.group(2), m.group(3))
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
    
    def detect_loops(self):
        visited, in_stack, back_edges = set(), set(), []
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
        if self.entry_label:
            dfs(self.entry_label)
        loops = {}
        all_loop_blocks = set()
        for latch, header in back_edges:
            body = {header}
            if header != latch:
                worklist = [latch]
                body.add(latch)
                while worklist:
                    n = worklist.pop()
                    for pred in self.blocks.get(n, BasicBlock('')).preds:
                        if pred not in body:
                            body.add(pred)
                            worklist.append(pred)
            loops[header] = body
            all_loop_blocks.update(body)
        return loops, all_loop_blocks
    
    def emit_fast_sdiv(self, ra, rb, rd, dst_name):
        """Fast signed division via PWL reciprocal + correction.
        ~28 instructions instead of ~1536 iterative.
        Returns (quotient_reg, abs_a_reg, abs_b_reg) for srem reuse."""
        zero = self.resolve('0')
        one = self.resolve('1')
        
        # Abs(a)
        sign_a = self.alloc_reg(f'_sgn_a_{dst_name}')
        abs_a = self.alloc_reg(f'_abs_a_{dst_name}')
        neg_a = self.alloc_reg(f'_neg_a_{dst_name}')
        self.emit(CMPL, ra, zero, sign_a)
        self.emit(MOV, ra, 0, abs_a)
        self.emit(SUB, zero, ra, neg_a)
        self.emit(MOV, neg_a, 0, abs_a, 0, sign_a)
        
        # Abs(b)
        sign_b = self.alloc_reg(f'_sgn_b_{dst_name}')
        abs_b = self.alloc_reg(f'_abs_b_{dst_name}')
        neg_b = self.alloc_reg(f'_neg_b_{dst_name}')
        self.emit(CMPL, rb, zero, sign_b)
        self.emit(MOV, rb, 0, abs_b)
        self.emit(SUB, zero, rb, neg_b)
        self.emit(MOV, neg_b, 0, abs_b, 0, sign_b)
        
        # Reciprocal of |b|
        recip = self.alloc_reg(f'_recip_{dst_name}')
        self.emit(RECIP, abs_b, 0, recip)
        
        # q_raw = |a| * recip
        q_raw = self.alloc_reg(f'_qraw_{dst_name}')
        self.emit(MUL, abs_a, recip, q_raw)
        
        # Round to nearest integer
        q_round = self.alloc_reg(f'_qrnd_{dst_name}')
        self.emit(ROUND, q_raw, 0, q_round)
        
        # Correction 1: if q*b > a, decrement
        qb = self.alloc_reg(f'_qb_{dst_name}')
        too_high = self.alloc_reg(f'_th_{dst_name}')
        self.emit(MUL, q_round, abs_b, qb)
        self.emit(CMPL, abs_a, qb, too_high)  # |a| < q*|b| means q too big
        self.emit(SUB, q_round, too_high, q_round)
        
        # Correction 2: if (q+1)*b <= a, increment
        q1 = self.alloc_reg(f'_q1_{dst_name}')
        q1b = self.alloc_reg(f'_q1b_{dst_name}')
        too_low = self.alloc_reg(f'_tl_{dst_name}')
        eq_check = self.alloc_reg(f'_eq_{dst_name}')
        self.emit(ADD, q_round, one, q1)
        self.emit(MUL, q1, abs_b, q1b)
        self.emit(CMPL, q1b, abs_a, too_low)  # (q+1)*b < a
        self.emit(CMPE, q1b, abs_a, eq_check)  # (q+1)*b == a
        self.emit(ADD, too_low, eq_check, too_low)  # <= 
        self.emit(ADD, q_round, too_low, q_round)  # final unsigned quotient
        
        # Apply sign: XOR of sign_a and sign_b
        sign_xor = self.alloc_reg(f'_sxor_{dst_name}')
        sp = self.alloc_reg(f'_sp_{dst_name}')
        neg_q = self.alloc_reg(f'_nq_{dst_name}')
        self.emit(ADD, sign_a, sign_b, sign_xor)
        self.emit(MUL, sign_a, sign_b, sp)
        self.emit(SUB, sign_xor, sp, sign_xor)  # XOR step 1
        self.emit(SUB, sign_xor, sp, sign_xor)  # XOR step 2: a+b-2ab
        self.emit(SUB, zero, q_round, neg_q)
        self.emit(MOV, q_round, 0, rd)
        self.emit(MOV, neg_q, 0, rd, 0, sign_xor)
        
        return q_round, abs_a, abs_b, sign_a

    def emit_fast_srem(self, ra, rb, rd, dst_name):
        """Fast signed remainder via PWL reciprocal.
        Computes a % b = a - b * (a / b).
        ~35 instructions instead of ~1536 iterative."""
        zero = self.resolve('0')
        
        # First compute the unsigned quotient (we need the intermediate values)
        # Abs(a)
        sign_a = self.alloc_reg(f'_sgn_a_r{dst_name}')
        abs_a = self.alloc_reg(f'_abs_a_r{dst_name}')
        neg_a = self.alloc_reg(f'_neg_a_r{dst_name}')
        one = self.resolve('1')
        self.emit(CMPL, ra, zero, sign_a)
        self.emit(MOV, ra, 0, abs_a)
        self.emit(SUB, zero, ra, neg_a)
        self.emit(MOV, neg_a, 0, abs_a, 0, sign_a)
        
        # Abs(b)
        sign_b = self.alloc_reg(f'_sgn_b_r{dst_name}')
        abs_b = self.alloc_reg(f'_abs_b_r{dst_name}')
        neg_b = self.alloc_reg(f'_neg_b_r{dst_name}')
        self.emit(CMPL, rb, zero, sign_b)
        self.emit(MOV, rb, 0, abs_b)
        self.emit(SUB, zero, rb, neg_b)
        self.emit(MOV, neg_b, 0, abs_b, 0, sign_b)
        
        # Reciprocal + quotient
        recip = self.alloc_reg(f'_recip_r{dst_name}')
        self.emit(RECIP, abs_b, 0, recip)
        q_raw = self.alloc_reg(f'_qraw_r{dst_name}')
        self.emit(MUL, abs_a, recip, q_raw)
        q_round = self.alloc_reg(f'_qrnd_r{dst_name}')
        self.emit(ROUND, q_raw, 0, q_round)
        
        # Correction 1
        qb = self.alloc_reg(f'_qb_r{dst_name}')
        too_high = self.alloc_reg(f'_th_r{dst_name}')
        self.emit(MUL, q_round, abs_b, qb)
        self.emit(CMPL, abs_a, qb, too_high)
        self.emit(SUB, q_round, too_high, q_round)
        
        # Correction 2
        q1 = self.alloc_reg(f'_q1_r{dst_name}')
        q1b = self.alloc_reg(f'_q1b_r{dst_name}')
        too_low = self.alloc_reg(f'_tl_r{dst_name}')
        eq_check = self.alloc_reg(f'_eq_r{dst_name}')
        self.emit(ADD, q_round, one, q1)
        self.emit(MUL, q1, abs_b, q1b)
        self.emit(CMPL, q1b, abs_a, too_low)
        self.emit(CMPE, q1b, abs_a, eq_check)
        self.emit(ADD, too_low, eq_check, too_low)
        self.emit(ADD, q_round, too_low, q_round)
        
        # remainder = |a| - q * |b|
        qb_final = self.alloc_reg(f'_qbf_r{dst_name}')
        rem = self.alloc_reg(f'_rem_r{dst_name}')
        self.emit(MUL, q_round, abs_b, qb_final)
        self.emit(SUB, abs_a, qb_final, rem)
        # Snap remainder to exact integer — prevents drift in loop feedback
        self.emit(ROUND, rem, 0, rem)
        
        # Apply sign of dividend
        neg_rem = self.alloc_reg(f'_nrem_r{dst_name}')
        self.emit(SUB, zero, rem, neg_rem)
        self.emit(MOV, rem, 0, rd)
        self.emit(MOV, neg_rem, 0, rd, 0, sign_a)

    def compile_instr(self, line, guard=-1):
        line = line.strip()
        clean = re.sub(r'\b(nsw|nuw|noundef|nonnull|exact)\b', '', line)
        clean = re.sub(r',\s*!llvm\.loop\s+!\d+', '', clean)
        clean = re.sub(r'\s+', ' ', clean).strip()
        
        def g(opcode, ra, rb, rd):
            return (opcode, ra, rb, rd, 0, guard) if guard >= 0 else (opcode, ra, rb, rd)
        
        # ADD, MUL, SUB
        m = re.match(r'%(\w+) = (add|mul|sub) i\d+ (.+), (.+)', clean)
        if m:
            dst, op = m.group(1), m.group(2)
            ra = self.resolve(m.group(3).strip())
            rb = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            opcode = {'add': ADD, 'mul': MUL, 'sub': SUB}[op]
            self.emit(*g(opcode, ra, rb, rd))
            return True
        
        # SREM (signed remainder via PWL reciprocal — ~35 instructions)
        m = re.match(r'%(\w+) = srem i\d+ (.+), (.+)', clean)
        if m:
            dst = m.group(1)
            ra = self.resolve(m.group(2).strip())
            rb = self.resolve(m.group(3).strip())
            rd = self.alloc_reg(dst)
            self.emit_fast_srem(ra, rb, rd, dst)
            return True
        
        # SDIV (signed integer division via PWL reciprocal — ~28 instructions)
        m = re.match(r'%(\w+) = sdiv i\d+ (.+), (.+)', clean)
        if m:
            dst = m.group(1)
            ra = self.resolve(m.group(2).strip())
            rb = self.resolve(m.group(3).strip())
            rd = self.alloc_reg(dst)
            self.emit_fast_sdiv(ra, rb, rd, dst)
            return True
        
        # ICMP
        m = re.match(r'%(\w+) = icmp (\w+) i\d+ (.+), (.+)', clean)
        if m:
            dst, cmp_op = m.group(1), m.group(2)
            ra = self.resolve(m.group(3).strip())
            rb = self.resolve(m.group(4).strip())
            rd = self.alloc_reg(dst)
            if cmp_op == 'slt': self.emit(*g(CMPL, ra, rb, rd))
            elif cmp_op == 'sgt': self.emit(*g(CMPL, rb, ra, rd))
            elif cmp_op == 'eq': self.emit(*g(CMPE, ra, rb, rd))
            elif cmp_op == 'ne':
                eq_r = self.alloc_reg(f'_eq_{dst}')
                self.emit(*g(CMPE, ra, rb, eq_r))
                one_r = self.resolve('1')
                self.emit(*g(SUB, one_r, eq_r, rd))
            elif cmp_op in ('sle', 'sge', 'ule', 'uge'):
                tmp = self.alloc_reg(f'_tmp_{dst}')
                if cmp_op in ('sle', 'ule'): self.emit(*g(CMPL, rb, ra, tmp))
                else: self.emit(*g(CMPL, ra, rb, tmp))
                one_r = self.resolve('1')
                self.emit(*g(SUB, one_r, tmp, rd))
            return True
        
        # SELECT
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
        
        # AND
        m = re.match(r'%(\w+) = and i\d+ (.+), (.+)', clean)
        if m:
            dst = m.group(1)
            op_a = m.group(2).strip()
            op_b = m.group(3).strip()
            rd = self.alloc_reg(dst)
            # Check if one operand is constant 1 (extract LSB = x mod 2)
            if op_b == '1' or op_a == '1':
                # x & 1 = x mod 2 via fast srem (RECIP+ROUND, exact)
                var_op = op_a if op_b == '1' else op_b
                ra = self.resolve(var_op)
                two_reg = self.alloc_reg(f'_2_srem_{dst}')
                self.emit(CONST, 0, 0, two_reg, 2.0)
                self.emit_fast_srem(ra, two_reg, rd, dst)
                return True
            else:
                # Both variable: if both {0,1}, multiply works
                ra = self.resolve(op_a)
                rb = self.resolve(op_b)
                self.emit(*g(MUL, ra, rb, rd))
                return True
        
        # OR (a|b = a+b - a*b for {0,1})
        m = re.match(r'%(\w+) = or i\d+ (.+), (.+)', clean)
        if m:
            dst = m.group(1)
            ra = self.resolve(m.group(2).strip())
            rb = self.resolve(m.group(3).strip())
            rd = self.alloc_reg(dst)
            ab_sum = self.alloc_reg(f'_or_s_{dst}')
            ab_prod = self.alloc_reg(f'_or_p_{dst}')
            self.emit(*g(ADD, ra, rb, ab_sum))
            self.emit(*g(MUL, ra, rb, ab_prod))
            self.emit(*g(SUB, ab_sum, ab_prod, rd))
            return True
        
        # XOR (a^b = a+b - 2*a*b for {0,1})
        m = re.match(r'%(\w+) = xor i\d+ (.+), (.+)', clean)
        if m:
            dst = m.group(1)
            ra = self.resolve(m.group(2).strip())
            rb = self.resolve(m.group(3).strip())
            rd = self.alloc_reg(dst)
            ab_sum = self.alloc_reg(f'_xor_s_{dst}')
            ab_prod = self.alloc_reg(f'_xor_p_{dst}')
            two_ab = self.alloc_reg(f'_xor_2ab_{dst}')
            two = self.alloc_reg(f'_xor_2_{dst}')
            self.emit(CONST, 0, 0, two, 2.0)
            self.emit(*g(ADD, ra, rb, ab_sum))
            self.emit(*g(MUL, ra, rb, ab_prod))
            self.emit(*g(MUL, two, ab_prod, two_ab))
            self.emit(*g(SUB, ab_sum, two_ab, rd))
            return True
        
        # ZEXT / SEXT
        m = re.match(r'%(\w+) = [sz]ext i\d+ (.+) to i\d+', clean)
        if m:
            dst = m.group(1)
            rs = self.resolve(m.group(2).strip())
            rd = self.alloc_reg(dst)
            self.emit(MOV, rs, 0, rd) if guard < 0 else self.emit(MOV, rs, 0, rd, 0, guard)
            return True
        
        # TRUNC
        m = re.match(r'%(\w+) = trunc i\d+ (.+) to i\d+', clean)
        if m:
            dst = m.group(1)
            rs = self.resolve(m.group(2).strip())
            rd = self.alloc_reg(dst)
            self.emit(MOV, rs, 0, rd) if guard < 0 else self.emit(MOV, rs, 0, rd, 0, guard)
            return True
        
        # CALL @llvm.abs.i32
        m = re.match(r'%(\w+) = (?:tail )?call i32 @llvm\.abs\.i32\(i32 (.+?), i1 (?:true|false)\)', clean)
        if m:
            dst = m.group(1)
            ra = self.resolve(m.group(2).strip())
            rd = self.alloc_reg(dst)
            zero = self.resolve('0')
            is_neg = self.alloc_reg(f'_neg_abs_{dst}')
            neg_val = self.alloc_reg(f'_nv_abs_{dst}')
            self.emit(CMPL, ra, zero, is_neg)
            self.emit(MOV, ra, 0, rd)
            self.emit(SUB, zero, ra, neg_val)
            self.emit(MOV, neg_val, 0, rd, 0, is_neg)
            return True
        
        # ASHR (arithmetic shift right)
        m = re.match(r'%(\w+) = ashr i\d+ (.+), (.+)', clean)
        if m:
            dst = m.group(1)
            ra = self.resolve(m.group(2).strip())
            shift_str = m.group(3).strip()
            rd = self.alloc_reg(dst)
            # For ashr by 31 (sign extraction): result is -1 if negative, 0 otherwise
            # General case: floor(x / 2^shift) but preserving sign
            if shift_str == '31' or shift_str == '%' + shift_str:
                # Sign extraction: result = x < 0 ? -1 : 0
                zero = self.resolve('0')
                is_neg = self.alloc_reg(f'_neg_ashr_{dst}')
                neg_one = self.resolve('-1')
                self.emit(CMPL, ra, zero, is_neg)
                self.emit(MOV, zero, 0, rd) if guard < 0 else self.emit(MOV, zero, 0, rd, 0, guard)
                self.emit(MOV, neg_one, 0, rd, 0, is_neg)
                return True
            else:
                # General shift: approximate as floor division by 2^N
                # For constant shifts only
                try:
                    shift_val = int(shift_str)
                    divisor = float(2 ** shift_val)
                    inv_div = self.alloc_reg(f'_invd_ashr_{dst}')
                    self.emit(CONST, 0, 0, inv_div, 1.0 / divisor)
                    # result = trunc(x * (1/2^N))
                    # For positive: floor, for negative: ceil (toward zero)
                    # Approximate with MUL for small values
                    self.emit(*g(MUL, ra, inv_div, rd))
                    return True
                except:
                    pass
        

        # SHL (shift left = multiply by 2^N)
        m = re.match(r'%(\w+) = shl i\d+ (.+), (.+)', clean)
        if m:
            dst = m.group(1)
            ra = self.resolve(m.group(2).strip())
            shift_str = m.group(3).strip()
            rd = self.alloc_reg(dst)
            try:
                shift_val = int(shift_str)
                multiplier = self.resolve(str(float(2 ** shift_val)))
                self.emit(*g(MUL, ra, multiplier, rd))
                return True
            except:
                rb = self.resolve(shift_str)
                # Can't do variable shifts easily, skip
                pass
        
        # LSHR (logical shift right = floor divide by 2^N)
        m = re.match(r'%(\w+) = lshr i\d+ (.+), (.+)', clean)
        if m:
            dst = m.group(1)
            ra = self.resolve(m.group(2).strip())
            shift_str = m.group(3).strip()
            rd = self.alloc_reg(dst)
            try:
                shift_val = int(shift_str)
                inv_divisor = self.resolve(str(1.0 / (2 ** shift_val)))
                self.emit(*g(MUL, ra, inv_divisor, rd))
                return True
            except:
                pass
        
        print(f"  [SKIP] {line}")
        return False
    
    def compile_loop(self, header_label, body_blocks, all_loops=None):
        if all_loops is None: all_loops = {}
        header = self.blocks[header_label]
        
        phi_info = []
        for phi_line in header.phis:
            clean = re.sub(r'\s+', ' ', phi_line).strip()
            m = re.match(r'%(\w+) = phi i\d+ (.+)', clean)
            if not m: continue
            dst = m.group(1)
            pairs = re.findall(r'\[\s*(.+?)\s*,\s*%(\w+)\s*\]', m.group(2))
            init_val, update_val = None, None
            for val, from_blk in pairs:
                if from_blk in body_blocks: update_val = val.strip()
                else: init_val = val.strip()
            phi_info.append((dst, init_val, update_val))
        
        running = self.alloc_reg(f'_lrun_{header_label}')
        one = self.resolve('1')
        # Initialize running from header's path condition (loop may not be entered)
        header_pc = self.path_cond.get(header_label, -1)
        if header_pc >= 0:
            self.emit(MOV, header_pc, 0, running)
        else:
            self.emit(MOV, one, 0, running)
        
        snap_regs = {}
        for dst, _, upd in phi_info:
            if upd and upd.startswith('%'):
                snap_regs[dst] = self.alloc_reg(f'_snap_{dst}')
        
        # Pre-allocate registers for PHI update source variables
        # so they exist when the first iteration's snapshot tries to read them
        for dst, _, upd in phi_info:
            if upd and upd.startswith('%'):
                upd_name = upd[1:]
                if upd_name not in self.var_to_reg:
                    self.alloc_reg(upd_name)
        
        for dst, init_val, _ in phi_info:
            if init_val is not None:
                rv = self.resolve(init_val)
                rd = self.alloc_reg(dst)
                self.emit(MOV, rv, 0, rd)
        
        body_order = []
        if len(body_blocks) > 1:
            # Topological sort (Kahn's algorithm) for correct data-flow order
            # Collapse inner loops: treat inner loop header as a single node,
            # skip inner loop body blocks (they'll be compiled via recursive compile_loop)
            from collections import deque
            inner_loop_blocks = set()
            inner_headers = set()
            for ih, ib in (all_loops or {}).items():
                if ih != header_label and ih in body_blocks:
                    inner_headers.add(ih)
                    inner_loop_blocks.update(ib - {ih})  # body blocks minus header
            
            non_header = body_blocks - {header_label} - inner_loop_blocks
            in_deg = {b: 0 for b in non_header}
            for b in non_header:
                # For inner loop headers, use the inner loop's exit targets as successors
                if b in inner_headers:
                    inner_body = all_loops[b]
                    exit_succs = set()
                    for ilbl in inner_body:
                        for isucc in self.blocks[ilbl].succs:
                            if isucc not in inner_body and isucc in non_header:
                                exit_succs.add(isucc)
                    for succ in exit_succs:
                        in_deg[succ] += 1
                else:
                    for succ in self.blocks[b].succs:
                        if succ in non_header:
                            in_deg[succ] += 1
            q = deque(sorted([b for b in non_header if in_deg[b] == 0]))
            while q:
                b = q.popleft()
                body_order.append(b)
                if b in inner_headers:
                    inner_body = all_loops[b]
                    for ilbl in inner_body:
                        for isucc in self.blocks[ilbl].succs:
                            if isucc not in inner_body and isucc in non_header:
                                in_deg[isucc] -= 1
                                if in_deg[isucc] == 0:
                                    q.append(isucc)
                else:
                    for succ in self.blocks[b].succs:
                        if succ in non_header:
                            in_deg[succ] -= 1
                            if in_deg[succ] == 0:
                                q.append(succ)
        
        # Pre-allocate a register for saving running before exit check
        ran_before = self.alloc_reg(f'_lran_{header_label}')
        
        for iteration in range(self.max_unroll):
            for instr in header.instructions:
                self.compile_instr(instr, guard=running)
            
            # Track path conditions for internal branches
            body_path_conds = {}
            
            # Propagate path conditions from header's branch into body
            if header.terminator and header.terminator[0] == 'br_cond':
                _, hcv, htl, hfl = header.terminator
                hcr = self.var_to_reg.get(hcv)
                if hcr is not None:
                    if htl in body_blocks and htl != header_label:
                        htpc = self.alloc_reg(f'_hpc_{htl}')
                        self.emit(MUL, running, hcr, htpc)
                        body_path_conds[htl] = htpc
                    if hfl in body_blocks and hfl != header_label:
                        hinv = self.alloc_reg(f'_hinv_{hcv}')
                        self.emit(SUB, one, hcr, hinv)
                        hfpc = self.alloc_reg(f'_hpc_{hfl}')
                        self.emit(MUL, running, hinv, hfpc)
                        body_path_conds[hfl] = hfpc
            
            for blk_label in body_order:
                # Check if this block is an inner loop header
                if blk_label in all_loops and blk_label != header_label:
                    inner_body = all_loops[blk_label]
                    # Initialize inner loop's PHI from current outer state
                    # (outer PHIs are already set, so inner PHI init values resolve correctly)
                    inner_running = self.compile_loop(blk_label, inner_body, all_loops)
                    # After inner loop: set path conditions for inner exit targets
                    one_il = self.resolve('1')
                    inner_done = self.alloc_reg(f'_ildone_{blk_label}')
                    self.emit(SUB, one_il, inner_running, inner_done)
                    for ilbl in inner_body:
                        for isucc in self.blocks[ilbl].succs:
                            if isucc not in inner_body and isucc in body_blocks:
                                body_path_conds[isucc] = inner_done
                    continue
                
                # Skip blocks that are part of a NESTED inner loop (already compiled)
                # Only skip if the block belongs to a loop whose header is in our body_blocks
                is_inner_block = False
                for ih, ib in (all_loops or {}).items():
                    if ih != header_label and ih in body_blocks and blk_label in ib and blk_label != ih:
                        is_inner_block = True
                        break
                if is_inner_block:
                    continue
                
                blk = self.blocks[blk_label]
                
                # Resolve internal PHIs (merge points within loop body)
                if blk.phis:
                    for phi_line in blk.phis:
                        clean = re.sub(r'\s+', ' ', phi_line).strip()
                        pm = re.match(r'%(\w+) = phi i\d+ (.+)', clean)
                        if not pm: continue
                        phi_dst = pm.group(1)
                        pairs = re.findall(r'\[\s*(.+?)\s*,\s*%(\w+)\s*\]', pm.group(2))
                        
                        # Check if this is a loop-header PHI (handled separately) or internal
                        from_blocks = [fb for _, fb in pairs]
                        is_internal = all(fb in body_blocks for fb in from_blocks)
                        
                        if is_internal and len(pairs) == 1:
                            # Trivial internal PHI (single source) — just MOV
                            val_str, from_blk = pairs[0]
                            val_str = val_str.strip()
                            if val_str.startswith('%'):
                                src_reg = self.var_to_reg.get(val_str[1:])
                            else:
                                src_reg = self.resolve(val_str)
                            rd = self.alloc_reg(phi_dst)
                            if src_reg is not None:
                                blk_guard = body_path_conds.get(blk_label, running)
                                self.emit(MOV, src_reg, 0, rd, 0, blk_guard)
                        
                        elif is_internal and len(pairs) >= 2:
                            # Internal merge PHI — use path conditions
                            # Accumulate in temp, then guard-MOV to dst (preserves value when running=0)
                            rd = self.alloc_reg(phi_dst)
                            acc = self.alloc_reg(f'_iphi_acc_{phi_dst}')
                            self.emit(CONST, 0, 0, acc, 0.0)  # Zero the accumulator
                            for val_str, from_blk in pairs:
                                val_str = val_str.strip()
                                if val_str.startswith('%'):
                                    src_reg = self.var_to_reg.get(val_str[1:])
                                else:
                                    src_reg = self.resolve(val_str)
                                
                                if src_reg is not None and from_blk in body_path_conds:
                                    pc = body_path_conds[from_blk]
                                    # acc += src * path_cond
                                    tmp = self.alloc_reg(f'_iphi_{phi_dst}_{from_blk}')
                                    self.emit(MUL, src_reg, pc, tmp)
                                    self.emit(ADD, acc, tmp, acc)
                                elif src_reg is not None:
                                    self.emit(MOV, src_reg, 0, acc, 0, running)
                            # Only write to rd when loop is running
                            self.emit(MOV, acc, 0, rd, 0, running)
                
                # Compile block instructions
                blk_guard = body_path_conds.get(blk_label, running)
                for instr in blk.instructions:
                    self.compile_instr(instr, guard=blk_guard)
                
                # Propagate path conditions from this block's terminator
                if blk.terminator and blk.terminator[0] == 'br_cond':
                    _, cv, tl, fl = blk.terminator
                    cr = self.var_to_reg.get(cv)
                    if cr is not None:
                        if tl in body_blocks or tl == header_label:
                            # True path condition = parent_cond AND cond
                            tpc = self.alloc_reg(f'_bpc_{tl}')
                            parent_cond = body_path_conds.get(blk_label, running)
                            self.emit(MUL, parent_cond, cr, tpc)
                            body_path_conds[tl] = tpc
                        if fl in body_blocks or fl == header_label:
                            # False path condition = parent_cond AND NOT(cond)
                            inv = self.alloc_reg(f'_binv_{cv}')
                            self.emit(SUB, one, cr, inv)
                            fpc = self.alloc_reg(f'_bpc_{fl}')
                            parent_cond = body_path_conds.get(blk_label, running)
                            self.emit(MUL, parent_cond, inv, fpc)
                            body_path_conds[fl] = fpc
                elif blk.terminator and blk.terminator[0] == 'br':
                    # Unconditional branch — propagate parent condition
                    target = blk.terminator[1]
                    if target in body_blocks or target == header_label:
                        src_cond = body_path_conds.get(blk_label, running)
                        if target in body_path_conds:
                            # Multiple predecessors converge — accumulate (OR = ADD for disjoint paths)
                            acc = self.alloc_reg(f'_bpc_acc_{target}')
                            self.emit(ADD, body_path_conds[target], src_cond, acc)
                            body_path_conds[target] = acc
                        else:
                            body_path_conds[target] = src_cond
            
            # Save running BEFORE exit check (for PHI gating)
            self.emit(MOV, running, 0, ran_before)
            
            if header.terminator and header.terminator[0] == 'br_cond':
                _, cv, tl, fl = header.terminator
                cr = self.var_to_reg.get(cv)
                if cr is not None:
                    tl_in = tl in body_blocks or tl == header_label
                    fl_in = fl in body_blocks or fl == header_label
                    if tl_in and not fl_in:
                        self.emit(MUL, running, cr, running)
                    elif fl_in and not tl_in:
                        inv = self.alloc_reg(f'_linv_{header_label}')
                        self.emit(SUB, one, cr, inv)
                        self.emit(MUL, running, inv, running)
            
            for blk_label in body_order:
                blk = self.blocks[blk_label]
                if blk.terminator and blk.terminator[0] == 'br_cond':
                    _, cv, tl, fl = blk.terminator
                    cr = self.var_to_reg.get(cv)
                    if cr is not None:
                        tl_in = tl in body_blocks or tl == header_label
                        fl_in = fl in body_blocks or fl == header_label
                        if tl_in and not fl_in:
                            self.emit(MUL, running, cr, running)
                        elif fl_in and not tl_in:
                            inv = self.alloc_reg(f'_linv_{blk_label}')
                            self.emit(SUB, one, cr, inv)
                            self.emit(MUL, running, inv, running)
            
            # Use ran_before (not running) for PHI updates
            # This iteration DID execute, so its results should be captured
            for dst, _, upd in phi_info:
                if dst in snap_regs and upd and upd.startswith('%'):
                    src = upd[1:]
                    if src in self.var_to_reg:
                        self.emit(MOV, self.var_to_reg[src], 0, snap_regs[dst], 0, running)
            for dst, _, upd in phi_info:
                rd = self.var_to_reg.get(dst)
                if rd is None: continue
                if dst in snap_regs:
                    self.emit(MOV, snap_regs[dst], 0, rd, 0, running)
                elif upd and not upd.startswith('%'):
                    rv = self.resolve(upd)
                    self.emit(MOV, rv, 0, rd, 0, running)
        
        return running
    
    def compile_phi(self, phi_line):
        clean = re.sub(r'\b(nsw|nuw)\b', '', phi_line).strip()
        clean = re.sub(r'\s+', ' ', clean)
        m = re.match(r'%(\w+) = phi i\d+ (.+)', clean)
        if not m: return
        dst = m.group(1)
        pairs = re.findall(r'\[\s*(.+?)\s*,\s*%(\w+)\s*\]', m.group(2))
        rd = self.alloc_reg(dst)
        for val_str, from_block in pairs:
            rv = self.resolve(val_str.strip())
            g = self.path_cond.get(from_block, -1)
            if g >= 0: self.emit(MOV, rv, 0, rd, 0, g)
            else: self.emit(MOV, rv, 0, rd)
    
    def propagate_path_cond(self, label):
        block = self.blocks[label]
        parent_cond = self.path_cond.get(label, -1)
        if block.terminator is None: return
        if block.terminator[0] == 'br_cond':
            _, cv, tl, fl = block.terminator
            cr = self.var_to_reg.get(cv)
            if cr is None: return
            if parent_cond >= 0:
                tc = self.alloc_reg(f'_pc_{tl}')
                self.emit(MUL, parent_cond, cr, tc)
            else: tc = cr
            inv = self.alloc_reg(f'_not_{cv}_{label}')
            one = self.resolve('1')
            self.emit(SUB, one, cr, inv)
            if parent_cond >= 0:
                fc = self.alloc_reg(f'_pc_{fl}')
                self.emit(MUL, parent_cond, inv, fc)
            else: fc = inv
            if tl not in self.path_cond: self.path_cond[tl] = tc
            if fl not in self.path_cond: self.path_cond[fl] = fc
        elif block.terminator[0] == 'br':
            target = block.terminator[1]
            if target not in self.path_cond:
                self.path_cond[target] = parent_cond
    
    def compile(self, ir_text):
        self.parse(ir_text)
        loops, all_loop_blocks = self.detect_loops()
        
        exit_blocks = set()
        for header, body in loops.items():
            for lbl in body:
                for succ in self.blocks[lbl].succs:
                    if succ not in body and succ in self.blocks:
                        exit_blocks.add(succ)
        
        for label in list(self.blocks.keys()):
            if label in all_loop_blocks:
                if label in loops:
                    loop_running = self.compile_loop(label, loops[label], all_loops=loops)
                    # Set path condition for body blocks that have exit edges
                    # "loop ran and finished" = NOT(running) = 1 - running
                    one_r = self.resolve('1')
                    loop_done = self.alloc_reg(f'_ldone_{label}')
                    self.emit(SUB, one_r, loop_running, loop_done)
                    for lbl in loops[label]:
                        for succ in self.blocks[lbl].succs:
                            if succ not in loops[label] and succ in self.blocks:
                                # This body block exits to succ
                                if lbl not in self.path_cond:
                                    self.path_cond[lbl] = loop_done
                continue
            if label in exit_blocks:
                continue
            block = self.blocks[label]
            g = self.path_cond.get(label, -1)
            for phi_line in block.phis:
                self.compile_phi(phi_line)
            for instr in block.instructions:
                self.compile_instr(instr, guard=g)
            self.propagate_path_cond(label)
        
        for label in exit_blocks:
            block = self.blocks[label]
            g = self.path_cond.get(label, -1)
            for phi_line in block.phis:
                self.compile_phi(phi_line)
            for instr in block.instructions:
                self.compile_instr(instr, guard=g)
            self.propagate_path_cond(label)
        
        ret_reg = None
        for label, block in self.blocks.items():
            if block.terminator:
                if block.terminator[0] == 'ret':
                    ret_reg = self.var_to_reg.get(block.terminator[1])
                elif block.terminator[0] == 'ret_const':
                    ret_reg = self.resolve(block.terminator[1])
        
        model = compile_program(
            self.instructions,
            num_registers=self.num_registers,
            d_model=self.d_model
        )
        return model, ret_reg
    
    def compile_c(self, c_source, func_name=None):
        with tempfile.NamedTemporaryFile(suffix='.c', mode='w', delete=False) as f:
            f.write(c_source)
            c_file = f.name
        ll_file = c_file.replace('.c', '.ll')
        try:
            subprocess.run(
                [_find_clang(), '-O1', '-emit-llvm', '-S', '-o', ll_file, c_file],
                check=True, capture_output=True
            )
            with open(ll_file) as f:
                ir = f.read()
            if func_name:
                lines = ir.split('\n')
                in_func = False
                func_lines = []
                for line in lines:
                    if f'@{func_name}(' in line and line.strip().startswith('define'):
                        in_func = True
                    if in_func:
                        func_lines.append(line)
                        if line.strip() == '}':
                            break
                if func_lines:
                    ir = '\n'.join(func_lines)
            return self.compile(_canonicalize_modern_clang_ir(ir))
        finally:
            os.unlink(c_file)
            if os.path.exists(ll_file):
                os.unlink(ll_file)
