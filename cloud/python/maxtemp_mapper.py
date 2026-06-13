#!/usr/bin/env python3
import sys
import re

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    # Split by comma, space, or tab
    tokens = re.split(r'[,\s\t]+', line)
    if len(tokens) >= 2:
        try:
            year = tokens[0].strip()
            temp = int(tokens[1].strip())
            print(f"{year}\t{temp}")
        except ValueError:
            # Skip lines where temp is not integer
            continue
