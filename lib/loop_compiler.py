"""
Loop Compiler — Compiles bounded loops via unrolling.

Strategy for loops:
1. Detect loop structure (back-edge, header PHI, exit condition)
2. Unroll N times with guarded iterations
3. Pre-check: if zero iterations needed, guard starts as 0
4. Each unrolled iteration: execute body IF running, check exit, update running

This is the general pattern. Specific loop shapes:
- for(i=0; i<n; i++) body  →  unroll with i counter + CMPE exit
- while(cond) body  →  unroll with condition check per iter
- do-while  →  same but first iter unconditional (or pre-checked)

All use the same mechanism: predicated execution via guard registers.
"""

import sys
sys.path.insert(0, '/workspace/autoresearch/lib')
from weight_compiler import (
    compile_program, make_registers,
    ADD, MUL, SUB, MOV, CONST, CMPL, CMPE, NOP
)


def compile_counted_loop(body_fn, init_regs, n_reg, max_iter, num_registers=48, d_model=8):
    """
    Compile a counted loop: for(i=0; i<n; i++) body
    
    Args:
        body_fn: callable(instrs, running_reg) -> adds guarded instructions
        init_regs: dict of {reg_idx: value} for initialization
        n_reg: which register holds the loop bound
        max_iter: maximum iterations to unroll
        num_registers: total register count
        d_model: model dimension
    
    Returns: (model, num_registers)
    """
    instrs = []
    
    # Dedicated registers
    ITER_REG = num_registers - 4   # iteration counter
    RUNNING_REG = num_registers - 3  # guard
    ONE_REG = num_registers - 2    # constant 1
    TEMP_REG = num_registers - 1   # scratch
    
    # Initialize constants
    instrs.append((CONST, 0, 0, ITER_REG, 0.0))
    instrs.append((CONST, 0, 0, ONE_REG, 1.0))
    
    # Pre-check: running = (0 < n)
    zero_reg = num_registers - 5
    instrs.append((CONST, 0, 0, zero_reg, 0.0))
    instrs.append((CMPL, zero_reg, n_reg, RUNNING_REG))
    
    # Initialize user registers
    for reg, val in init_regs.items():
        instrs.append((CONST, 0, 0, reg, val))
    
    # Unroll
    for _ in range(max_iter):
        # Execute body (guarded)
        body_fn(instrs, RUNNING_REG)
        
        # i += 1 (guarded)
        instrs.append((ADD, ITER_REG, ONE_REG, ITER_REG, 0, RUNNING_REG))
        
        # Exit check: done = (i == n)
        instrs.append((CMPE, ITER_REG, n_reg, TEMP_REG, 0, RUNNING_REG))
        # not_done = 1 - done
        done_inv = num_registers - 6
        instrs.append((SUB, ONE_REG, TEMP_REG, done_inv, 0, RUNNING_REG))
        # running *= not_done
        instrs.append((MUL, RUNNING_REG, done_inv, RUNNING_REG))
    
    return compile_program(instrs, num_registers=num_registers, d_model=d_model)


def compile_fibonacci(max_n=15, num_registers=48, d_model=8):
    """Compile fib(n) as unrolled loop."""
    # Registers: 0=n, 1=a, 2=b, 3=temp
    
    def fib_body(instrs, running):
        instrs.append((ADD, 1, 2, 3, 0, running))    # temp = a + b
        instrs.append((MOV, 2, 0, 1, 0, running))    # a = b
        instrs.append((MOV, 3, 0, 2, 0, running))    # b = temp
    
    model = compile_counted_loop(
        body_fn=fib_body,
        init_regs={1: 0.0, 2: 1.0},  # a=0, b=1
        n_reg=0,
        max_iter=max_n,
        num_registers=num_registers,
        d_model=d_model
    )
    return model


def compile_factorial(max_n=12, num_registers=48, d_model=8):
    """Compile n! as unrolled loop."""
    # Registers: 0=n, 1=result, 2=counter
    # Loop: result *= counter; counter--; until counter == 0
    # Actually simpler: for i in 1..n: result *= i
    
    instrs = []
    
    # Dedicated
    ITER = num_registers - 4
    RUNNING = num_registers - 3
    ONE = num_registers - 2
    TEMP = num_registers - 1
    ZERO = num_registers - 5
    DONE_INV = num_registers - 6
    
    instrs.append((CONST, 0, 0, ITER, 0.0))
    instrs.append((CONST, 0, 0, ONE, 1.0))
    instrs.append((CONST, 0, 0, ZERO, 0.0))
    instrs.append((CMPL, ZERO, 0, RUNNING))  # running = (0 < n)
    instrs.append((CONST, 0, 0, 1, 1.0))     # result = 1
    
    for _ in range(max_n):
        # i += 1 first (so we multiply by 1, 2, 3, ...)
        instrs.append((ADD, ITER, ONE, ITER, 0, RUNNING))
        # result *= i
        instrs.append((MUL, 1, ITER, 1, 0, RUNNING))
        # Check exit
        instrs.append((CMPE, ITER, 0, TEMP, 0, RUNNING))
        instrs.append((SUB, ONE, TEMP, DONE_INV, 0, RUNNING))
        instrs.append((MUL, RUNNING, DONE_INV, RUNNING))
    
    return compile_program(instrs, num_registers=num_registers, d_model=d_model)


# ==================== Tests ====================

if __name__ == "__main__":
    import json
    from datetime import datetime
    
    all_results = {}
    all_pass = True
    
    print("=" * 60)
    print("LOOP COMPILER — Bounded loop unrolling")
    print("=" * 60)
    
    # Test 1: Fibonacci
    print("\n--- Test 1: fib(n) ---")
    model = compile_fibonacci(max_n=15)
    expected = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 5, 6: 8, 7: 13, 8: 21, 10: 55, 12: 144, 14: 377}
    results = []
    for n, exp in sorted(expected.items()):
        x = make_registers(8, 48, {0: float(n)})
        out = model(x)
        computed = out[0, 1, 0].item()
        p = abs(computed - exp) < 0.5
        results.append(p)
        if not p: all_pass = False
        print(f"  {'✓' if p else '✗'} fib({n}) = {round(computed, 2)} (expected {exp})")
    all_results["fibonacci"] = {"pass": all(results), "correct": sum(results), "total": len(results)}
    
    # Test 2: Factorial
    print("\n--- Test 2: n! ---")
    model = compile_factorial(max_n=10)
    expected_fact = {0: 1, 1: 1, 2: 2, 3: 6, 4: 24, 5: 120, 6: 720, 7: 5040}
    results = []
    for n, exp in sorted(expected_fact.items()):
        x = make_registers(8, 48, {0: float(n)})
        out = model(x)
        computed = out[0, 1, 0].item()
        p = abs(computed - exp) < max(1, exp * 0.001)  # Allow tiny float error for large values
        results.append(p)
        if not p: all_pass = False
        print(f"  {'✓' if p else '✗'} {n}! = {round(computed, 2)} (expected {exp})")
    all_results["factorial"] = {"pass": all(results), "correct": sum(results), "total": len(results)}
    
    # Test 3: Sum 1..n (triangular numbers)
    print("\n--- Test 3: sum(1..n) ---")
    
    def sum_body(instrs, running):
        # Register 1 = accumulator, ITER register gets incremented by framework
        # But we need the incremented counter... 
        # Actually, let's do it manually
        pass
    
    # Manual: for i=1 to n: acc += i
    instrs = []
    R_N = 0       # input
    R_ACC = 1     # accumulator
    R_I = 2       # counter
    RUNNING = 44
    ONE = 45
    TEMP = 46
    ZERO = 47
    DONE_INV = 43
    
    instrs.append((CONST, 0, 0, R_ACC, 0.0))
    instrs.append((CONST, 0, 0, R_I, 0.0))
    instrs.append((CONST, 0, 0, ONE, 1.0))
    instrs.append((CONST, 0, 0, ZERO, 0.0))
    instrs.append((CMPL, ZERO, R_N, RUNNING))
    
    for _ in range(20):
        instrs.append((ADD, R_I, ONE, R_I, 0, RUNNING))     # i += 1
        instrs.append((ADD, R_ACC, R_I, R_ACC, 0, RUNNING))  # acc += i
        instrs.append((CMPE, R_I, R_N, TEMP, 0, RUNNING))
        instrs.append((SUB, ONE, TEMP, DONE_INV, 0, RUNNING))
        instrs.append((MUL, RUNNING, DONE_INV, RUNNING))
    
    model = compile_program(instrs, num_registers=48, d_model=8)
    expected_sum = {0: 0, 1: 1, 3: 6, 5: 15, 10: 55, 15: 120, 20: 210}
    results = []
    for n, exp in sorted(expected_sum.items()):
        x = make_registers(8, 48, {0: float(n)})
        out = model(x)
        computed = out[0, 1, 0].item()
        p = abs(computed - exp) < 0.5
        results.append(p)
        if not p: all_pass = False
        print(f"  {'✓' if p else '✗'} sum(1..{n}) = {round(computed, 2)} (expected {exp})")
    all_results["triangular"] = {"pass": all(results), "correct": sum(results), "total": len(results)}
    
    # Summary
    total = len(all_results)
    correct = sum(1 for v in all_results.values() if v["pass"])
    
    print(f"\n{'='*60}")
    print(f"LOOPS: {'ALL PASSED ✓' if all_pass else 'SOME FAILED ✗'} ({correct}/{total})")
    for name, v in all_results.items():
        s = f"{v['correct']}/{v['total']}"
        print(f"  {'✓' if v['pass'] else '✗'} {name} ({s})")
    print("=" * 60)
    
    log = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "features": ["loop_unrolling", "fibonacci", "factorial", "triangular_numbers",
                      "pre_check_guard", "bounded_iteration"],
        "tests": all_results,
        "overall_pass": all_pass,
    }
    path = f"/workspace/autoresearch/logs/{log['timestamp']}_loop_compiler.json"
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved: {path}")
