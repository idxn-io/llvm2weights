from lib.full_compiler_v2 import FullCompilerV2
from lib.weight_compiler import compile_program, PWL_N
import torch

print(f"PWL_N = {PWL_N}")
passes = 0
fails = 0

def find_return_reg(compiler):
    """Find the register that holds the return value.
    For C functions compiled via clang, the return is 'ret i32 %X'
    where X is the SSA variable name. Look for the last ret instruction."""
    # Check if there's a 'retval' (from exit PHI) or a direct return variable
    if 'retval' in compiler.var_to_reg:
        return compiler.var_to_reg['retval']
    # For simple functions, the return is the last defined variable
    # Actually, the parser tracks this. Let's look for it:
    # The ret instruction in LLVM IR is 'ret i32 %N'
    # The compiler's parse() method should have noted the return var.
    # Fallback: scan all register names for numeric SSA vars and take the last one
    # Actually for clang output, compile_c sets up return correctly.
    # The function return value is in the register of the ret operand.
    # Let's check if there's a _ret_ or 'ret' register
    for name, reg in compiler.var_to_reg.items():
        if name == 'ret' or name == 'retval':
            return reg
    # For clang: the return is usually the last SSA variable
    # The blocks dict has the return instruction
    for label, block in compiler.blocks.items():
        for instr in block.instrs:
            if instr.strip().startswith('ret '):
                # ret i32 %X or ret i32 <const>
                parts = instr.strip().split()
                if len(parts) >= 3:
                    ret_val = parts[2]
                    if ret_val.startswith('%'):
                        var_name = ret_val[1:]
                        if var_name in compiler.var_to_reg:
                            return compiler.var_to_reg[var_name]
    # Last resort: last allocated register
    return compiler.next_reg - 1

def run_ir(name, ir, inputs_list, num_registers=48):
    global passes, fails
    compiler = FullCompilerV2(num_registers=num_registers)
    compiler.compile(ir)
    model = compile_program(compiler.instructions, num_registers=num_registers)
    ret_reg = find_return_reg(compiler)
    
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
            print(f"  FAIL ({name}): args={args} got={got:.2f} expected={expected}")

def run_c(name, c_src, func_name, inputs_list, num_registers=48):
    global passes, fails
    compiler = FullCompilerV2(num_registers=num_registers)
    compiler.compile_c(c_src, func_name)
    model = compile_program(compiler.instructions, num_registers=num_registers)
    ret_reg = find_return_reg(compiler)
    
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
            print(f"  FAIL ({name}): args={args} got={got:.2f} expected={expected}")

# === POWER ===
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
run_ir("power", power_ir, [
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
run_ir("fib", fib_ir, [
    ([1], 1), ([2], 1), ([3], 2), ([5], 5), ([7], 13), ([10], 55),
])

# === C tests ===
print("C: max...")
run_c("max", "int mymax(int a, int b) { return a > b ? a : b; }", "mymax", [
    ([3, 7], 7), ([10, 5], 10), ([0, 0], 0),
])

print("C: clamp...")
run_c("clamp", "int clamp(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }", "clamp", [
    ([5, 0, 10], 5), ([-3, 0, 10], 0), ([15, 0, 10], 10), ([0, 0, 10], 0),
])

print("C: abs...")
run_c("abs", "int myabs(int x) { return x < 0 ? -x : x; }", "myabs", [
    ([5], 5), ([-5], 5), ([0], 0),
])

print("C: manhattan...")
run_c("manhattan", "int manhattan(int x1, int y1, int x2, int y2) { int dx = x1-x2; int dy = y1-y2; return (dx<0?-dx:dx) + (dy<0?-dy:dy); }", "manhattan", [
    ([3, 4, 0, 0], 7), ([1, 1, 4, 5], 7),
])

print("C: collatz_step...")
run_c("collatz_step", "int collatz_step(int n) { if (n % 2 == 0) return n / 2; else return 3 * n + 1; }", "collatz_step", [
    ([2], 1), ([3], 10), ([4], 2), ([7], 22), ([1], 4),
], num_registers=96)

print("C: sum_to_n...")
run_c("sum_to_n", "int sum_to_n(int n) { return n * (n + 1) / 2; }", "sum_to_n", [
    ([1], 1), ([5], 15), ([10], 55), ([20], 210),
])

# === GCD ===
print("GCD...")
gcd_ir = '''
define i32 @gcd(i32 %a, i32 %b) {
entry:
  br label %loop
loop:
  %x = phi i32 [ %a, %entry ], [ %y, %loop ]
  %y = phi i32 [ %b, %entry ], [ %rem, %loop ]
  %rem = srem i32 %x, %y
  %done = icmp eq i32 %rem, 0
  br i1 %done, label %exit, label %loop
exit:
  %retval = phi i32 [ %y, %loop ]
  ret i32 %retval
}
'''
run_ir("gcd", gcd_ir, [
    ([12, 8], 4), ([15, 10], 5), ([7, 3], 1), ([24, 18], 6),
], num_registers=96)

# === NESTED LOOPS ===
print("nested loops...")
nested_ir = '''
define i32 @count_iters(i32 %rows, i32 %cols) {
entry:
  br label %outer
outer:
  %count = phi i32 [ 0, %entry ], [ %count_inner_final, %outer ]
  %i = phi i32 [ 0, %entry ], [ %i_next, %outer ]
  br label %inner
inner:
  %count_inner = phi i32 [ %count, %outer ], [ %count_inc, %inner ]
  %j = phi i32 [ 0, %outer ], [ %j_next, %inner ]
  %count_inc = add i32 %count_inner, 1
  %j_next = add i32 %j, 1
  %inner_done = icmp eq i32 %j_next, %cols
  br i1 %inner_done, label %outer_check, label %inner
outer_check:
  %count_inner_final = phi i32 [ %count_inc, %inner ]
  %i_next = add i32 %i, 1
  %outer_done = icmp eq i32 %i_next, %rows
  br i1 %outer_done, label %exit, label %outer
exit:
  %retval = phi i32 [ %count_inner_final, %outer_check ]
  ret i32 %retval
}
'''
run_ir("nested", nested_ir, [
    ([2, 3], 6), ([3, 4], 12), ([5, 5], 25), ([1, 1], 1),
])

print(f"\n=== RESULTS: {passes} passed, {fails} failed ===")
