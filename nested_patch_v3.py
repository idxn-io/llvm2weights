"""Fix nested loop body ordering.

The bug: Kahn's topo sort on outer loop body blocks fails because inner loop
creates cycles (inner -> inner_body -> inner). Fix: collapse inner loop blocks
into a single node for topo sort purposes.
"""
import sys

with open("/workspace/autoresearch/lib/full_compiler_v2.py") as f:
    source = f.read()

# Replace the body_order topo sort in compile_loop
old_topo = """        body_order = []
        if len(body_blocks) > 1:
            # Topological sort (Kahn's algorithm) for correct data-flow order
            from collections import deque
            non_header = body_blocks - {header_label}
            in_deg = {b: 0 for b in non_header}
            for b in non_header:
                for succ in self.blocks[b].succs:
                    if succ in non_header:
                        in_deg[succ] += 1
            q = deque(sorted([b for b in non_header if in_deg[b] == 0]))
            while q:
                b = q.popleft()
                body_order.append(b)
                for succ in self.blocks[b].succs:
                    if succ in non_header:
                        in_deg[succ] -= 1
                        if in_deg[succ] == 0:
                            q.append(succ)"""

new_topo = """        body_order = []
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
                                q.append(succ)"""

if old_topo in source:
    source = source.replace(old_topo, new_topo, 1)
    print("PATCH: topo sort with inner loop collapsing applied")
else:
    print("PATCH FAILED: could not find topo sort block")
    # Debug
    for i, line in enumerate(old_topo.split('\n')):
        stripped = line.strip()
        if stripped and stripped not in source:
            print(f"  Missing line {i}: {stripped[:80]}")
    sys.exit(1)

with open("/workspace/autoresearch/lib/full_compiler_v2.py", 'w') as f:
    f.write(source)

print(f"Patched ({len(source)} chars)")
