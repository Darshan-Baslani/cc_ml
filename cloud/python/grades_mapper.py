#!/usr/bin/env python3
import sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    # Input format: StudentName,Subject,Marks
    tokens = line.split(',')
    if len(tokens) >= 3:
        try:
            name = tokens[0].strip()
            marks = int(tokens[2].strip())
            print(f"{name}\t{marks}")
        except ValueError:
            continue
