"""Test nested loop support in the compiler."""
import sys, torch, time
sys.path.insert(0, "/workspace/autoresearch/lib")
from full_compiler_v2 import FullCompilerV2
from weight_compiler import make_registers

ir = (
    "define i32 @count_iters(i32 %a, i32 %b) {\n"
    "entry:\n"
    "  br label %outer\n"
    "\n"
    "outer:\n"
    "  %i = phi i32 [ 0, %entry ], [ %i1, %outer_inc ]\n"
    "  %count_outer = phi i32 [ 0, %entry ], [ %count_inner_final, %outer_inc ]\n"
    "  %outer_done = icmp eq i32 %i, %a\n"
    "  br i1 %outer_done, label %exit, label %inner\n"
    "\n"
    "inner:\n"
    "  %j = phi i32 [ 0, %outer ], [ %j1, %inner_body ]\n"
    "  %count_inner = phi i32 [ %count_outer, %outer ], [ %count1, %inner_body ]\n"
    "  %inner_done = icmp eq i32 %j, %b\n"
    "  br i1 %inner_done, label %outer_inc, label %inner_body\n"
    "\n"
    "inner_body:\n"
    "  %count1 = add i32 %count_inner, 1\n"
    "  %j1 = add i32 %j, 1\n"
    "  br label %inner\n"
    "\n"
    "outer_inc:\n"
    "  %count_inner_final = phi i32 [ %count_inner, %inner ]\n"
    "  %i1 = add i32 %i, 1\n"
    "  br label %outer\n"
    "\n"
    "exit:\n"
    "  ret i32 %count_outer\n"
    "}\n"
)

print("=== Parsing nested loop IR ===")
compiler = FullCompilerV2(num_registers=48, d_model=8, max_unroll=10)
compiler.parse(ir)

print(f"Blocks: {list(compiler.blocks.keys())}")
for lbl, blk in compiler.blocks.items():
    print(f"  {lbl}: succs={blk.succs}, preds={blk.preds}, phis={len(blk.phis)}, instrs={len(blk.instructions)}")
    if blk.terminator:
        print(f"    terminator: {blk.terminator}")

loops, all_loop_blocks = compiler.detect_loops()
print(f"\nDetected loops:")
for header, body in loops.items():
    print(f"  header={header}, body={body}")
print(f"All loop blocks: {all_loop_blocks}")
