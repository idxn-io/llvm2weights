import sys

with open("/workspace/autoresearch/lib/full_compiler_v2.py") as f:
    source = f.read()

# Pre-allocate registers for PHI update source variables
# so they exist before the first iteration's snapshot tries to read them
old_code = """        snap_regs = {}
        for dst, _, upd in phi_info:
            if upd and upd.startswith('%'):
                snap_regs[dst] = self.alloc_reg(f'_snap_{dst}')
        
        for dst, init_val, _ in phi_info:
            if init_val is not None:
                rv = self.resolve(init_val)
                rd = self.alloc_reg(dst)
                self.emit(MOV, rv, 0, rd)"""

new_code = """        snap_regs = {}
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
                self.emit(MOV, rv, 0, rd)"""

if old_code in source:
    source = source.replace(old_code, new_code, 1)
    print("Fix: pre-allocate PHI update source registers")
else:
    print("FAILED"); sys.exit(1)

with open("/workspace/autoresearch/lib/full_compiler_v2.py", 'w') as f:
    f.write(source)
print(f"Done ({len(source)} chars)")
