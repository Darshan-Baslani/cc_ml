#!/usr/bin/env python3
import sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    # Input format: driver_id,trip_id,date,pickup_location,fare
    tokens = line.split(',')
    if len(tokens) >= 1:
        driver_id = tokens[0].strip()
        if driver_id:
            # Emit key: driver_id, value: 1 (representing 1 trip)
            print(f"{driver_id}\t1")
