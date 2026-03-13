with open('lib/full_compiler_v2.py', 'r') as f:
    src = f.read()

old = """                elif blk.terminator and blk.terminator[0] == 'br':
                    # Unconditional branch — propagate parent condition
                    target = blk.terminator[1]
                    if target in body_blocks or target == header_label:
                        body_path_conds[target] = body_path_conds.get(blk_label, running)"""

new = """                elif blk.terminator and blk.terminator[0] == 'br':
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
                            body_path_conds[target] = src_cond"""

if old in src:
    src = src.replace(old, new)
    print("Fixed unconditional branch path condition accumulation")
else:
    print("ERROR: Could not find target text")

with open('lib/full_compiler_v2.py', 'w') as f:
    f.write(src)
print("Saved")
