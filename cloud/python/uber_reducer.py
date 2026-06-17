#!/usr/bin/env python3
import sys

current_driver = None
current_count = 0
driver = None

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    # Input format from mapper: driver_id\t1
    try:
        driver, count = line.split('\t', 1)
        count = int(count)
    except ValueError:
        continue
    
    if current_driver == driver:
        current_count += count
    else:
        if current_driver:
            print(f"{current_driver}\tTotal Trips: {current_count}")
        current_driver = driver
        current_count = count

# Output the last driver's trip count
if current_driver == driver:
    print(f"{current_driver}\tTotal Trips: {current_count}")
