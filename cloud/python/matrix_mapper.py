#!/usr/bin/env python3
import sys

# Matrix Dimensions
# A is of size I x J (2 x 3)
# B is of size J x K (3 x 2)
# Result C is of size I x K (2 x 2)
I = 2
K = 2

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    # Input format: matrix_name,row,col,value
    tokens = line.split(',')
    if len(tokens) >= 4:
        try:
            matrix = tokens[0].strip()
            row = int(tokens[1].strip())
            col = int(tokens[2].strip())
            val = float(tokens[3].strip())
            
            if matrix == 'A':
                # A[i, j] contributes to C[i, k] for all k from 0 to K-1
                # Output key: "i,k", value: "A,j,val"
                for k in range(K):
                    print(f"{row},{k}\tA,{col},{val}")
            elif matrix == 'B':
                # B[j, k] contributes to C[i, k] for all i from 0 to I-1
                # Output key: "i,k", value: "B,j,val"
                for i in range(I):
                    print(f"{i},{col}\tB,{row},{val}")
        except ValueError:
            # Skip invalid lines
            continue
