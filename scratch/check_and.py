import sys
sys.path.insert(0, 'lib')
import inspect
from full_compiler_v2 import FullCompilerV2

src = inspect.getsource(FullCompilerV2.compile_instr)
lines = src.split('\n')

# Find 'and' handling
in_and = False
for i, line in enumerate(lines):
    if "'and'" in line or "and i32" in line.lower() or in_and:
        in_and = True
        print(f'{i}: {line}')
        if in_and and i > 0 and ('return' in line):
            break
