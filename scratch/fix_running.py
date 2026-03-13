with open('lib/full_compiler_v2.py', 'r') as f:
    src = f.read()

# Initialize running from path_cond of the loop header, not unconditional 1
# The header's path condition tells us whether the loop is entered at all

old = """        running = self.alloc_reg(f'_lrun_{header_label}')
        one = self.resolve('1')
        self.emit(MOV, one, 0, running)"""

new = """        running = self.alloc_reg(f'_lrun_{header_label}')
        one = self.resolve('1')
        # Initialize running from header's path condition (loop may not be entered)
        header_pc = self.path_cond.get(header_label, -1)
        if header_pc >= 0:
            self.emit(MOV, header_pc, 0, running)
        else:
            self.emit(MOV, one, 0, running)"""

if old in src:
    src = src.replace(old, new)
    print("Fixed: running initialized from header path condition")
else:
    print("ERROR: Could not find target text")

with open('lib/full_compiler_v2.py', 'w') as f:
    f.write(src)
print("Saved")
