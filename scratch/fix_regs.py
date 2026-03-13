import re

with open('lib/full_compiler_v2.py', 'r') as f:
    src = f.read()

count = src.count('_{iteration}')
print(f"Found {count} occurrences of _iteration in f-strings")

src = src.replace('_{iteration}', '')

with open('lib/full_compiler_v2.py', 'w') as f:
    f.write(src)
print('Saved - all iteration-specific register names now reusable')
