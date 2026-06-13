#!/usr/bin/env python3
import sys
import re

# Read from standard input
for line in sys.stdin:
    line = line.strip()
    words = line.split()
    for word in words:
        # Punctuation stripping and case normalization
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        if clean_word:
            print(f"{clean_word}\t1")
