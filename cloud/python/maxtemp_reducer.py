#!/usr/bin/env python3
import sys

current_year = None
max_temp = -9999
year = None

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    try:
        year, temp = line.split('\t', 1)
        temp = int(temp)
    except ValueError:
        continue

    if current_year == year:
        max_temp = max(max_temp, temp)
    else:
        if current_year:
            print(f"{current_year}\t{max_temp}")
        current_year = year
        max_temp = temp

# Output last year max temperature
if current_year == year:
    print(f"{current_year}\t{max_temp}")
