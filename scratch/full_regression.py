from lib.full_compiler_v2 import FullCompilerV2
from lib.weight_compiler import compile_program, PWL_N
import torch

print(f"PWL_N = {PWL_N}")
passes = 0
fails = 0

def run_ir(ir, inputs_list, num_registers=48):
    """Compile IR and run test cases. Returns (pass_count, fail_count)."""
    global passes, fails
    compiler = FullCompilerV2(num_registers=num_registers)
    compiler.compile(ir)
    model = compile_program(compiler.instructions, num_registers=num_registers)
    ret_reg = compiler.var_to_reg.get('retval', compiler.var_to_reg.get('ret', None))
    if ret_reg is None:
        # Try to find the return register
        for name, reg in compiler.var_to_reg.items():
            if 'ret' in name.lower():
                ret_reg = reg
                break
    
    for args, expected in inputs_list:
        x = torch.zeros(1, num_registers, 8)
        for i, v in enumerate(args):
            x[0, i, 0] = v
        with torch.no_grad():
            y = model(x)
        got = y[0, ret_reg, 0].item()
        ok = abs(got - expected) < 0.5
        if ok:
            passes += 1
        else:
            fails += 1
            print(f"  FAIL: args={args} got={got:.2f} expected={expected}")
    return

def run_c(c_src, func_name, inputs_list, num_registers=48):
    """Compile C and run test cases."""
    global passes, fails
    compiler = FullCompilerV2(num_registers=num_registers)
    compiler.compile_c(c_src, func_name)
    model = compile_program(compiler.instructions, num_registers=num_registers)
    ret_reg = None
    for name, reg in compiler.var_to_reg.items():
        if 'ret' in name.lower():
            ret_reg = reg
    if ret_reg is None:
        ret_reg = compiler.var_to_reg.get(list(compiler.var_to_reg.keys())[-1])
    
    for args, expected in inputs_list:
        x = torch.zeros(1, num_registers, 8)
        for i, v in enumerate(args):
            x[0, i, 0] = v
        with torch.no_grad():
            y = model(x)
        got = y[0, ret_reg, 0].item()
        ok = abs(got - expected) < 0.5
        if ok:
            passes += 1
        else:
            fails += 1
            print(f"  FAIL ({func_name}): args={args} got={got:.2f} expected={expected}")

# === POWER (the fixed test) ===
print("power...")
power_ir = '''
define i32 @power(i32 %base, i32 %exp) {
entry:
  br label %loop
loop:
  %result = phi i32 [ 1, %entry ], [ %next, %loop ]
  %i = phi i32 [ 0, %entry ], [ %i_next, %loop ]
  %next = mul i32 %result, %base
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %exp
  br i1 %done, label %exit, label %loop
exit:
  %retval = phi i32 [ %next, %loop ]
  ret i32 %retval
}
'''
run_ir(power_ir, [
    ([2, 1], 2), ([2, 3], 8), ([2, 5], 32), ([3, 4], 81),
    ([2, 10], 1024), ([5, 3], 125), ([10, 1], 10), ([1, 20], 1),
])

# === FIB ===
print("fib...")
fib_ir = '''
define i32 @fib(i32 %n) {
entry:
  br label %loop
loop:
  %a = phi i32 [ 0, %entry ], [ %b2, %loop ]
  %b2 = phi i32 [ 1, %entry ], [ %temp, %loop ]
  %i = phi i32 [ 0, %entry ], [ %i_next, %loop ]
  %temp = add i32 %a, %b2
  %i_next = add i32 %i, 1
  %done = icmp eq i32 %i_next, %n
  br i1 %done, label %exit, label %loop
exit:
  %retval = phi i32 [ %b2, %loop ]
  ret i32 %retval
}
'''
run_ir(fib_ir, [
    ([1], 1), ([2], 1), ([3], 2), ([5], 5), ([7], 13), ([10], 55),
])

# === C tests ===
print("C: max...")
run_c("int mymax(int a, int b) { return a > b ? a : b; }", "mymax", [
    ([3, 7], 7), ([10, 5], 10), ([0, 0], 0),
])

print("C: clamp...")
run_c("int clamp(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }", "clamp", [
    ([5, 0, 10], 5), ([-3, 0, 10], 0), ([15, 0, 10], 10), ([0, 0, 10], 0),
])

print("C: abs...")
run_c("int myabs(int x) { return x < 0 ? -x : x; }", "myabs", [
    ([5], 5), ([-5], 5), ([0], 0),
])

print("C: manhattan...")
run_c("int manhattan(int x1, int y1, int x2, int y2) { int dx = x1-x2; int dy = y1-y2; return (dx<0?-dx:dx) + (dy<0?-dy:dy); }", "manhattan", [
    ([3, 4, 0, 0], 7), ([1, 1, 4, 5], 7),
])

print("C: collatz_step...")
run_c("int collatz_step(int n) { if (n % 2 == 0) return n / 2; else return 3 * n + 1; }", "collatz_step", [
    ([2], 1), ([3], 10), ([4], 2), ([7], 22), ([1], 4),
], num_registers=96)

print("C: sum_to_n...")
run_c("int sum_to_n(int n) { return n * (n + 1) / 2; }", "sum_to_n", [
    ([1], 1), ([5], 15), ([10], 55), ([20], 210),
])

print(f"\n=== RESULTS: {passes} passed, {fails} failed ===")
