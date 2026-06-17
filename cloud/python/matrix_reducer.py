#!/usr/bin/env python3
import sys

current_key = None
A_vals = {}
B_vals = {}

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    # Input format from mapper: "row,col\tmatrix,index,value"
    try:
        key, val_str = line.split('\t', 1)
        matrix, index, val = val_str.split(',')
        index = int(index)
        val = float(val)
    except ValueError:
        continue
    
    if current_key == key:
        if matrix == 'A':
            A_vals[index] = val
        elif matrix == 'B':
            B_vals[index] = val
    else:
        # We transitioned to a new key. Process the old key's values.
        if current_key:
            cell_value = 0.0
            # Compute dot product: sum(A[i, j] * B[j, k]) for all j
            # We intersect the keys (j indexes) present in both A and B
            for j in set(A_vals.keys()).intersection(B_vals.keys()):
                cell_value += A_vals[j] * B_vals[j]
            print(f"{current_key}\t{cell_value}")
            
        current_key = key
        A_vals = {}
        B_vals = {}
        if matrix == 'A':
            A_vals[index] = val
        elif matrix == 'B':
            B_vals[index] = val

# Process the last key
if current_key:
    cell_value = 0.0
    for j in set(A_vals.keys()).intersection(B_vals.keys()):
        cell_value += A_vals[j] * B_vals[j]
    print(f"{current_key}\t{cell_value}")
