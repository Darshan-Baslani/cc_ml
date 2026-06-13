#!/usr/bin/env python3
import sys

current_word = None
current_count = 0
word = None

# Input comes from standard input line by line (sorted by Hadoop before reduce phase)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    # Parse key-value pairs from mapper
    try:
        word, count = line.split('\t', 1)
        count = int(count)
    except ValueError:
        continue

    # Accumulate counts for the same key
    if current_word == word:
        current_count += count
    else:
        if current_word:
            # Output the key and its aggregated count
            print(f"{current_word}\t{current_count}")
        current_word = word
        current_count = count

# Output the last key-value pair
if current_word == word:
    print(f"{current_word}\t{current_count}")
