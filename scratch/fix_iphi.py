with open('lib/full_compiler_v2.py', 'r') as f:
    src = f.read()

# The internal PHI zeroes rd unconditionally, then accumulates.
# When running=0, this clobbers the result. Fix: use a temp register
# for accumulation, then conditionally MOV to rd only when running.

old = """                        if is_internal and len(pairs) >= 2:
                            # Internal merge PHI — use path conditions
                            rd = self.alloc_reg(phi_dst)
                            self.emit(CONST, 0, 0, rd, 0.0)  # Initialize to 0
                            for val_str, from_blk in pairs:
                                val_str = val_str.strip()
                                if val_str.startswith('%'):
                                    src_reg = self.var_to_reg.get(val_str[1:])
                                else:
                                    src_reg = self.resolve(val_str)
                                
                                if src_reg is not None and from_blk in body_path_conds:
                                    pc = body_path_conds[from_blk]
                                    # rd += src * path_cond
                                    tmp = self.alloc_reg(f'_iphi_{phi_dst}_{from_blk}')
                                    self.emit(MUL, src_reg, pc, tmp)
                                    self.emit(ADD, rd, tmp, rd)
                                elif src_reg is not None:
                                    # No path cond — unconditional (shouldn't happen for 2-way merge)
                                    self.emit(MOV, src_reg, 0, rd, 0, running)"""

new = """                        if is_internal and len(pairs) >= 2:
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
                            self.emit(MOV, acc, 0, rd, 0, running)"""

if old in src:
    src = src.replace(old, new)
    print("Fixed internal PHI: guard accumulation with running")
else:
    print("ERROR: Could not find target text")
    # Debug
    if 'Internal merge PHI' in src:
        idx = src.index('Internal merge PHI')
        print(f"Found at pos {idx}")
        print(src[idx-200:idx+500])

with open('lib/full_compiler_v2.py', 'w') as f:
    f.write(src)
print("Saved")
