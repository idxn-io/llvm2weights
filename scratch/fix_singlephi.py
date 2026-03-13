import sys

with open("/workspace/autoresearch/lib/full_compiler_v2.py") as f:
    source = f.read()

# Fix: handle single-source internal PHIs (trivial PHI = just a MOV)
old_code = """                        if is_internal and len(pairs) >= 2:
                            # Internal merge PHI — use path conditions"""

new_code = """                        if is_internal and len(pairs) == 1:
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
                            # Internal merge PHI — use path conditions"""

if old_code in source:
    source = source.replace(old_code, new_code, 1)
    print("Fix: handle single-source internal PHIs")
else:
    print("FAILED"); sys.exit(1)

with open("/workspace/autoresearch/lib/full_compiler_v2.py", 'w') as f:
    f.write(source)
print(f"Done ({len(source)} chars)")
