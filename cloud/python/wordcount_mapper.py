#!/usr/bin/env python3
import sys

# Read from standard input line by line
for line in sys.stdin:
    # Remove leading/trailing whitespaces and split by whitespace
    words = line.strip().split()
    # Output key-value pairs (word, 1) to stdout
    for word in words:
        if word:
            print(f"{word}\t1")
