"""
Patch for FullCompilerV2 to support nested loops.

Changes:
1. compile() sorts loops innermost-first
2. compile_loop() recognizes inner loops within body and handles them recursively
"""
import sys
sys.path.insert(0, "/workspace/autoresearch/lib")

# Read current source
with open("/workspace/autoresearch/lib/full_compiler_v2.py") as f:
    source = f.read()

# === PATCH 1: Replace the compile() method's loop processing ===
# Find the loop processing section and replace it with nesting-aware version

old_compile_loops = '''        for label in list(self.blocks.keys()):
            if label in all_loop_blocks:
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
                continue'''

new_compile_loops = '''        # Sort loops: innermost first (smallest body compiled first)
        sorted_loops = sorted(loops.items(), key=lambda x: len(x[1]))
        compiled_loops = set()  # headers already compiled
        
        for header, body in sorted_loops:
            if header in compiled_loops:
                continue
            loop_running = self.compile_loop(header, body, loops, compiled_loops)
            compiled_loops.add(header)
            # Set path condition for body blocks that have exit edges
            # "loop ran and finished" = NOT(running) = 1 - running
            one_r = self.resolve('1')
            loop_done = self.alloc_reg(f'_ldone_{header}')
            self.emit(SUB, one_r, loop_running, loop_done)
            for lbl in body:
                for succ in self.blocks[lbl].succs:
                    if succ not in body and succ in self.blocks:
                        if lbl not in self.path_cond:
                            self.path_cond[lbl] = loop_done
        
        for label in list(self.blocks.keys()):
            if label in all_loop_blocks:
                continue'''

if old_compile_loops in source:
    source = source.replace(old_compile_loops, new_compile_loops)
    print("PATCH 1 applied: compile() loop sorting")
else:
    print("PATCH 1 FAILED: could not find old_compile_loops")
    # Try to find partial match
    for i, line in enumerate(old_compile_loops.split('\n')):
        if line.strip() and line.strip() not in source:
            print(f"  Missing line {i}: {line.strip()[:60]}")
    sys.exit(1)

# === PATCH 2: Update compile_loop signature and add inner loop handling ===
old_loop_sig = '''    def compile_loop(self, header_label, body_blocks):'''
new_loop_sig = '''    def compile_loop(self, header_label, body_blocks, all_loops=None, compiled_loops=None):
        if all_loops is None: all_loops = {}
        if compiled_loops is None: compiled_loops = set()'''

if old_loop_sig in source:
    source = source.replace(old_loop_sig, new_loop_sig, 1)
    print("PATCH 2 applied: compile_loop signature")
else:
    print("PATCH 2 FAILED")
    sys.exit(1)

# === PATCH 3: In compile_loop's body iteration, handle inner loops ===
# Find where body blocks are processed and add inner loop detection

old_body_iter = '''            for blk_label in body_order:
                blk = self.blocks[blk_label]'''

new_body_iter = '''            for blk_label in body_order:
                # Check if this block is an inner loop header
                if blk_label in all_loops and blk_label != header_label and blk_label not in compiled_loops:
                    inner_body = all_loops[blk_label]
                    inner_running = self.compile_loop(blk_label, inner_body, all_loops, compiled_loops)
                    compiled_loops.add(blk_label)
                    # Inner loop done = 1 - inner_running (used for exit path conditions)
                    one_inner = self.resolve('1')
                    inner_done = self.alloc_reg(f'_ildone_{blk_label}')
                    self.emit(SUB, one_inner, inner_running, inner_done)
                    # Set path conditions for inner loop exits
                    for ilbl in inner_body:
                        for isucc in self.blocks[ilbl].succs:
                            if isucc not in inner_body and isucc in body_blocks:
                                if ilbl not in self.path_cond:
                                    self.path_cond[ilbl] = inner_done
                                if isucc not in body_path_conds:
                                    body_path_conds[isucc] = inner_done
                    continue
                
                # Skip blocks that are part of an inner loop (already compiled)
                skip = False
                for inner_h, inner_b in all_loops.items():
                    if inner_h != header_label and blk_label in inner_b and blk_label != inner_h:
                        skip = True
                        break
                if skip:
                    continue
                
                blk = self.blocks[blk_label]'''

if old_body_iter in source:
    source = source.replace(old_body_iter, new_body_iter, 1)
    print("PATCH 3 applied: inner loop handling in body iteration")
else:
    print("PATCH 3 FAILED: could not find body iteration block")
    sys.exit(1)

# Write patched source
with open("/workspace/autoresearch/lib/full_compiler_v2.py", 'w') as f:
    f.write(source)

print("\nAll patches applied successfully!")
print(f"New file size: {len(source)} chars")
