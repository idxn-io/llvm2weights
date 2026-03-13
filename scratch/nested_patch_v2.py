"""
Nested loop patch v2.

Strategy: compile_loop handles inner loops INLINE within each unrolled iteration.
When body_order contains an inner loop header, recursively compile that inner loop
at that point in the iteration. The inner loop's PHI init values come from the 
outer loop's current register state, which is correct since outer PHIs are 
already initialized.

Changes:
1. compile_loop gets all_loops param
2. compile() passes loops dict to compile_loop
3. In body iteration, detect inner loop headers and compile them recursively
4. Skip inner loop body blocks (already compiled by recursive call)
"""
import sys

with open("/workspace/autoresearch/lib/full_compiler_v2.py") as f:
    source = f.read()

# PATCH 1: compile_loop signature
old_sig = "    def compile_loop(self, header_label, body_blocks):"
new_sig = "    def compile_loop(self, header_label, body_blocks, all_loops=None):\n        if all_loops is None: all_loops = {}"

if old_sig in source:
    source = source.replace(old_sig, new_sig, 1)
    print("PATCH 1: compile_loop signature updated")
else:
    print("PATCH 1 FAILED"); sys.exit(1)

# PATCH 2: In compile_loop, modify the body block iteration to handle inner loops
old_body = """            for blk_label in body_order:
                blk = self.blocks[blk_label]
                
                # Resolve internal PHIs (merge points within loop body)"""

new_body = """            for blk_label in body_order:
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
                
                # Skip blocks that are part of an inner loop (already compiled)
                is_inner_block = False
                for ih, ib in (all_loops or {}).items():
                    if ih != header_label and blk_label in ib and blk_label != ih:
                        is_inner_block = True
                        break
                if is_inner_block:
                    continue
                
                blk = self.blocks[blk_label]
                
                # Resolve internal PHIs (merge points within loop body)"""

if old_body in source:
    source = source.replace(old_body, new_body, 1)
    print("PATCH 2: body iteration with inner loop handling")
else:
    print("PATCH 2 FAILED: could not find body iteration")
    sys.exit(1)

# PATCH 3: compile() passes loops to compile_loop
old_call = "                    loop_running = self.compile_loop(label, loops[label])"
new_call = "                    loop_running = self.compile_loop(label, loops[label], all_loops=loops)"

if old_call in source:
    source = source.replace(old_call, new_call, 1)
    print("PATCH 3: compile() passes loops dict")
else:
    print("PATCH 3 FAILED"); sys.exit(1)

with open("/workspace/autoresearch/lib/full_compiler_v2.py", 'w') as f:
    f.write(source)

print(f"\nAll patches applied! ({len(source)} chars)")
