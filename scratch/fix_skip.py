import sys

with open("/workspace/autoresearch/lib/full_compiler_v2.py") as f:
    source = f.read()

# Fix 1: The skip check should only skip blocks that are in an inner loop 
# (a loop whose header is in OUR body blocks, not any loop)
old_skip = """                # Skip blocks that are part of an inner loop (already compiled)
                is_inner_block = False
                for ih, ib in (all_loops or {}).items():
                    if ih != header_label and blk_label in ib and blk_label != ih:
                        is_inner_block = True
                        break
                if is_inner_block:
                    continue"""

new_skip = """                # Skip blocks that are part of a NESTED inner loop (already compiled)
                # Only skip if the block belongs to a loop whose header is in our body_blocks
                is_inner_block = False
                for ih, ib in (all_loops or {}).items():
                    if ih != header_label and ih in body_blocks and blk_label in ib and blk_label != ih:
                        is_inner_block = True
                        break
                if is_inner_block:
                    continue"""

if old_skip in source:
    source = source.replace(old_skip, new_skip, 1)
    print("Fix 1: skip check now only skips nested inner loop blocks")
else:
    print("Fix 1 FAILED"); sys.exit(1)

# Fix 2: The outer_inc PHI needs to be compiled.
# The outer_inc block has a PHI and an instruction. The PHI should be compiled
# as part of the body block processing. Let me check if it's being handled...
# Actually, looking at the code, the outer_inc block's PHI is handled by the
# "Resolve internal PHIs" section in body iteration. But it needs path_cond
# for the source block (inner). The body_path_conds should have inner's exit
# condition... let me check if _ildone_inner is being set as body_path_conds[outer_inc]

# The patch already does this:
#   body_path_conds[isucc] = inner_done
# where isucc = outer_inc (inner's exit target). So outer_inc should get
# body_path_conds[outer_inc] = _ildone_inner. That's used for the PHI merge.
# But the internal PHI handler accumulates from path conditions of source blocks.
# For outer_inc's PHI: %count_inner_final = phi [ %count_inner, %inner ]
# The source block is %inner, and its path condition in body_path_conds should
# be _ildone_inner. This needs the internal PHI code to look up body_path_conds
# for the source block.

# Actually the internal PHI code uses self.path_cond, not body_path_conds.
# body_path_conds is only used for the header branch propagation, not for
# arbitrary PHIs. Let me check...

# Looking at the PHI handling for outer_inc:
# The block has preds = {inner}. The PHI pairs = [(count_inner, inner)].
# The code does: g = body_path_conds.get(blk_label, -1) for the block guard.
# Then for internal PHIs, it uses body_path_conds for the source block.
# But the current code checks: self.path_cond and body_path_conds separately.

# The real issue might be that the PHI for outer_inc uses body_path_conds
# which maps source blocks to conditions, but the accumulator pattern
# doesn't match this single-source PHI well. Let me just print and see.

with open("/workspace/autoresearch/lib/full_compiler_v2.py", 'w') as f:
    f.write(source)
print(f"Fixed ({len(source)} chars)")
