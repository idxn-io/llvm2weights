"""
Test sdiv (integer division) implementation in the compiler.
sdiv should be implementable using the same iterative subtraction as srem,
but returning the count instead of the remainder.

First: check if sdiv is already handled.
"""
import sys, torch
sys.path.insert(0, '/workspace/autoresearch/lib')
import importlib, full_compiler_v2
importlib.reload(full_compiler_v2)
from full_compiler_v2 import FullCompilerV2
from weight_compiler import make_registers

# Test: does the compiler handle sdiv?
sdiv_ir = """
define i32 @div(i32 %a, i32 %b) {
entry:
  %result = sdiv i32 %a, %b
  ret i32 %result
}
"""
try:
    c = FullCompilerV2(num_registers=64)
    model, ret_reg = c.compile(sdiv_ir)
    print("sdiv compiled OK")
    for a, b, expected in [(12,4,3), (15,5,3), (7,2,3), (100,10,10), (1,1,1)]:
        regs = make_registers(8, 64, {0: a, 1: b})
        with torch.no_grad():
            got = model(regs)[0, ret_reg, 0].item()
        ok = abs(got - expected) < 0.5
        print(f"  {a}/{b} = {got:.1f} (expected {expected}) [{'PASS' if ok else 'FAIL'}]")
except Exception as e:
    print(f"sdiv not yet supported: {e}")
    print("Need to implement sdiv in compile_instr()")
