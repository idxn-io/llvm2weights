"""
Test: Can the compiler handle nested loops?

Simple test: matrix-like double loop
  sum = 0
  for i in range(rows):
    for j in range(cols):
      sum += 1
  return sum  (should equal rows * cols)

But our compiler only handles self-loops currently (back-edge to same header).
Nested loops require detecting WHICH loop a back-edge belongs to.

First, lets check if clang generates nested loops or optimizes them away:
"""
import sys, subprocess, tempfile, os
sys.path.insert(0, "/workspace/autoresearch/lib")

# Simple nested loop in C
c_source = """
int nested_sum(int rows, int cols) {
    int sum = 0;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            sum += (i + j);
        }
    }
    return sum;
}
"""

# Another: multiplication table sum
c_source2 = """
int mul_table_sum(int n) {
    int sum = 0;
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= n; j++) {
            sum += i * j;
        }
    }
    return sum;
}
"""

# Simple: just count iterations
c_source3 = """
int count_iters(int a, int b) {
    int count = 0;
    for (int i = 0; i < a; i++) {
        for (int j = 0; j < b; j++) {
            count++;
        }
    }
    return count;
}
"""

for name, src in [("nested_sum", c_source), ("mul_table_sum", c_source2), ("count_iters", c_source3)]:
    with tempfile.NamedTemporaryFile(suffix=.c, mode=w, delete=False) as f:
        f.write(src)
        c_file = f.name
    ll_file = c_file.replace(.c, .ll)
    subprocess.run([clang-14, -O1, -emit-llvm, -S, -o, ll_file, c_file], check=True, capture_output=True)
    with open(ll_file) as f:
        ir = f.read()
    os.unlink(c_file)
    os.unlink(ll_file)
    print(f"\n{=*60}")
    print(f"Function: {name}")
    print(f"{=*60}")
    # Extract just the function
    lines = ir.split(n)
    in_func = False
    for line in lines:
        if line.startswith(define):
            in_func = True
        if in_func:
            print(line)
        if in_func and line.strip() == }:
            break

