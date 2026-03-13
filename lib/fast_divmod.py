"""
Fast Division/Modulo via Newton-Raphson Reciprocal

Instead of 256 iterations of subtract-compare (1536 layers per srem),
compute 1/b via Newton-Raphson, then:
  a / b = round(a * (1/b))
  a % b = a - b * (a / b)

Newton-Raphson reciprocal: x_{n+1} = x_n * (2 - b * x_n)
Each iteration: 1 MUL + 1 MUL + 1 SUB = 3 layers
4 iterations = 12 layers for float32 precision

Total: ~20 layers for SDIV, ~25 layers for SREM
vs 1536 layers currently. That's 60-75x reduction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.insert(0, '/workspace/autoresearch/lib')
from weight_compiler import (
    compile_program, make_registers,
    ADD, MUL, SUB, MOV, CONST, CMPL, CMPE, NOP,
    PWL_N, mul_via_squares, pwl_square
)


def test_nr_reciprocal_raw():
    """Test Newton-Raphson reciprocal using raw tensor ops first."""
    print("=" * 60)
    print("Newton-Raphson Reciprocal — Raw Tensor Validation")
    print("=" * 60)
    
    test_cases = [2, 3, 4, 5, 7, 10, 13, 17, 23, 50, 100]
    
    for b in test_cases:
        b_t = torch.tensor(float(b))
        
        # Initial guess: 1/b ≈ 1/b_approx
        # We can compute this as: start with x0 = 1/(2^ceil(log2(b)))
        # Or simpler: use a reasonable initial guess based on magnitude
        # For integers 1-288 (our range), x0 = 0.01 works with enough iterations
        
        # Better: x0 = 2/(b+1) — always in convergence basin for positive b
        x = 2.0 / (b_t + 1.0)
        
        for i in range(6):
            x = x * (2.0 - b_t * x)
        
        computed = x.item()
        exact = 1.0 / b
        err = abs(computed - exact)
        ok = err < 1e-6
        print(f"  {'✓' if ok else '✗'} 1/{b} = {computed:.10f} (exact {exact:.10f}, err {err:.2e})")


def test_nr_reciprocal_pwl():
    """Test NR reciprocal using our MUL primitive (PWL x²)."""
    print("\n" + "=" * 60)
    print("Newton-Raphson Reciprocal — PWL MUL Validation")
    print("=" * 60)
    
    test_cases = [2, 3, 5, 7, 10, 17, 23, 50]
    
    for b in test_cases:
        b_t = torch.tensor(float(b))
        
        # Initial guess: 2/(b+1)
        # But we need to compute this with our primitives...
        # Option: precompute initial guess as a CONST
        # For now, test if PWL MUL preserves NR convergence
        x = torch.tensor(2.0 / (b + 1.0))
        
        for i in range(6):
            bx = mul_via_squares(b_t, x)
            two_minus_bx = 2.0 - bx
            x = mul_via_squares(x, two_minus_bx)
        
        recip = x.item()
        exact = 1.0 / b
        err = abs(recip - exact)
        ok = err < 0.01  # Looser tolerance for PWL
        print(f"  {'✓' if ok else '✗'} 1/{b} = {recip:.8f} (exact {exact:.8f}, err {err:.2e})")


def test_compiled_sdiv():
    """Test division via compiled program using NR reciprocal."""
    print("\n" + "=" * 60)
    print("Compiled SDIV via Newton-Raphson — Program Validation")
    print("=" * 60)
    
    # Strategy: compile a program that computes a/b using NR
    # Registers: r0=a, r1=b, r2=result
    # Temp: r3=x (reciprocal), r4=bx, r5=2-bx, r6=two, r7=initial_guess
    
    # We need the initial guess 2/(b+1) which requires... division.
    # Chicken-and-egg! 
    #
    # Alternative initial guess strategies:
    # 1. CONST a reasonable guess (only works for narrow range)
    # 2. Use PWL to approximate 1/x directly
    # 3. Bit manipulation (not available)
    # 4. Lookup table via attention (possible!)
    #
    # Let's try option 2: PWL approximation of 1/x
    # 1/x for x>0 can be done as: 1/x ≈ sum of ReLU segments
    # Actually, let's just precompute x0 = 2/(b+1) using a PWL reciprocal
    #
    # Simplest approach: use a CONST initial guess of 0.01 and do more NR iters
    # 0.01 converges for b in [1, 100] within 8 iterations
    
    d_model = 8
    num_regs = 32  # Need space for temps
    
    # Build NR sdiv as compiled instructions
    # r0 = a (dividend), r1 = b (divisor)
    # r2 = result
    
    # First: abs values
    program = []
    R_A, R_B = 0, 1
    R_RESULT = 2
    R_ZERO = 3
    R_ONE = 4
    R_TWO = 5
    R_HALF = 6
    R_ABS_A = 7
    R_ABS_B = 8
    R_SIGN_A = 9
    R_SIGN_B = 10
    R_NEG_A = 11
    R_NEG_B = 12
    R_X = 13  # reciprocal estimate
    R_BX = 14
    R_2_BX = 15
    R_AX = 16  # a * (1/b)
    R_SIGN_XOR = 17
    R_NEG_RESULT = 18
    R_FLOOR = 19
    R_TEMP = 20
    R_INIT = 21
    
    p = []
    
    # Setup constants
    p.append((CONST, 0, 0, R_ZERO, 0.0))
    p.append((CONST, 0, 0, R_ONE, 1.0))
    p.append((CONST, 0, 0, R_TWO, 2.0))
    p.append((CONST, 0, 0, R_HALF, 0.5))
    p.append((CONST, 0, 0, R_INIT, 0.005))  # initial reciprocal guess
    
    # Abs(a)
    p.append((CMPL, R_A, R_ZERO, R_SIGN_A))
    p.append((MOV, R_A, 0, R_ABS_A))
    p.append((SUB, R_ZERO, R_A, R_NEG_A))
    p.append((MOV, R_NEG_A, 0, R_ABS_A, 0, R_SIGN_A))
    
    # Abs(b) 
    p.append((CMPL, R_B, R_ZERO, R_SIGN_B))
    p.append((MOV, R_B, 0, R_ABS_B))
    p.append((SUB, R_ZERO, R_B, R_NEG_B))
    p.append((MOV, R_NEG_B, 0, R_ABS_B, 0, R_SIGN_B))
    
    # Initial guess x0 = 0.005
    p.append((MOV, R_INIT, 0, R_X))
    
    # NR iterations: x = x * (2 - b*x) — 8 iterations
    for i in range(8):
        p.append((MUL, R_ABS_B, R_X, R_BX))       # bx = b * x
        p.append((SUB, R_TWO, R_BX, R_2_BX))       # 2 - bx
        p.append((MUL, R_X, R_2_BX, R_X))           # x = x * (2 - bx)
    
    # a * (1/b)
    p.append((MUL, R_ABS_A, R_X, R_AX))
    
    # Round to nearest integer: floor(ax + 0.5)
    p.append((ADD, R_AX, R_HALF, R_TEMP))
    # floor via: floor(x) = x - frac(x), but we don't have frac...
    # Alternative: since we know result is near-integer, just round
    # Actually at this point R_AX should be very close to the integer quotient
    # Just write it — we'll check tolerance
    p.append((MOV, R_AX, 0, R_RESULT))
    
    # Apply sign: sign_a XOR sign_b
    p.append((ADD, R_SIGN_A, R_SIGN_B, R_SIGN_XOR))
    p.append((MUL, R_SIGN_A, R_SIGN_B, R_TEMP))
    p.append((SUB, R_SIGN_XOR, R_TEMP, R_SIGN_XOR))  # a+b-ab = XOR for 0/1
    p.append((SUB, R_SIGN_XOR, R_TEMP, R_SIGN_XOR))  # a+b-2ab = XOR
    p.append((SUB, R_ZERO, R_RESULT, R_NEG_RESULT))
    p.append((MOV, R_NEG_RESULT, 0, R_RESULT, 0, R_SIGN_XOR))
    
    model = compile_program(p, num_registers=num_regs, d_model=d_model)
    print(f"  Compiled: {len(model.layers)} layers (vs 1536 for iterative)")
    
    test_cases = [
        (12, 4, 3), (15, 5, 3), (17, 23, 0), (23, 17, 1),
        (100, 10, 10), (7, 2, 3), (20, 3, 6),
        (-12, 4, -3), (12, -4, -3), (-12, -4, 3),
        (0, 5, 0), (1, 1, 1), (50, 7, 7),
    ]
    
    passed = 0
    for a, b, expected in test_cases:
        x = make_registers(d_model, num_regs, {R_A: float(a), R_B: float(b)})
        out = model(x)
        result = out[0, R_RESULT, 0].item()
        ok = abs(result - expected) < 0.5
        if ok: passed += 1
        print(f"  {'✓' if ok else '✗'} {a}/{b} = {result:.4f} (expected {expected})")
    
    print(f"\n  SDIV: {passed}/{len(test_cases)} passed")
    return passed == len(test_cases)


if __name__ == "__main__":
    test_nr_reciprocal_raw()
    test_nr_reciprocal_pwl()
    test_compiled_sdiv()
