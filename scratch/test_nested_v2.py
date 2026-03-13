"""Test nested loop compilation."""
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

print("=== Attempting compilation of nested loop ===")
try:
    compiler = FullCompilerV2(num_registers=48, d_model=8, max_unroll=10)
    model, ret_reg = compiler.compile(ir)
    print(f"Compiled: {len(compiler.instructions)} instructions, {compiler.next_reg}/{compiler.num_registers} regs")
    print(f"ret_reg: {ret_reg}")
    
    # Test cases: count_iters(a, b) should return a * b
    test_cases = [(3, 4, 12), (2, 5, 10), (1, 1, 1), (5, 3, 15), (0, 5, 0)]
    
    a_reg = compiler.var_to_reg["a"]
    b_reg = compiler.var_to_reg["b"]
    
    passed = 0
    for a_val, b_val, expected in test_cases:
        values = {a_reg: float(a_val), b_reg: float(b_val)}
        regs = make_registers(8, 48, values)
        out = model(regs)
        result = out[0, ret_reg, 0].item()
        ok = abs(result - expected) < 0.5
        status = "PASS" if ok else "FAIL"
        if ok: passed += 1
        print(f"count_iters({a_val}, {b_val}) = {result:.1f} (expected {expected}) [{status}]")
    
    print(f"\nTotal: {passed}/{len(test_cases)} passed")

except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"\nFailed: {e}")
