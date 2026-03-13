with open('lib/full_compiler_v2.py', 'r') as f:
    src = f.read()

# After compile_loop returns, set path conditions for body blocks that exit
# The compile() method calls self.compile_loop(label, loops[label]) but ignores return
# Fix: capture the running register and set path conditions for exit sources

old = """            if label in all_loop_blocks:
                if label in loops:
                    self.compile_loop(label, loops[label])
                continue"""

new = """            if label in all_loop_blocks:
                if label in loops:
                    loop_running = self.compile_loop(label, loops[label])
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
                continue"""

if old in src:
    src = src.replace(old, new)
    print("Fixed: compile_loop now sets exit path conditions")
else:
    print("ERROR: Could not find target text")

with open('lib/full_compiler_v2.py', 'w') as f:
    f.write(src)
print("Saved")
