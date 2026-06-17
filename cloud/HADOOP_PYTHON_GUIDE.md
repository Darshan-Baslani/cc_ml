# Hadoop Python MapReduce & HDFS Guide

This guide provides a comprehensive walkthrough of the Hadoop Python programs in your project. It explains how Hadoop Streaming works, detailed code breakdowns, execution configurations, and instructions on how to run them in Ubuntu.

---

## Table of Contents
1. [Hadoop Streaming Overview](#1-hadoop-streaming-overview)
2. [Program 1: WordCount](#2-program-1-wordcount)
3. [Program 2: WordFrequency](#3-program-2-wordfrequency)
4. [Program 3: MaxTemperature](#4-program-3-maxtemperature)
5. [Program 4: StudentGrades](#5-program-4-studentgrades)
6. [Program 5: HDFS Operations Utility](#6-program-5-hdfs-operations-utility)
7. [Program 6: Matrix Multiplication](#7-program-6-matrix-multiplication)
8. [Program 7: Uber Trips Analysis](#8-program-7-uber-trips-analysis)
9. [Execution Script: run_python_jobs.sh](#9-execution-script-run_python_jobssh)
10. [How to Execute on Ubuntu](#10-how-to-execute-on-ubuntu)

---

## 1. Hadoop Streaming Overview

Hadoop is natively written in Java. However, it provides a utility called **Hadoop Streaming** that allows you to run MapReduce jobs with any executable or script (like Python) as the Mapper or Reducer.

```
                  +-----------------------------------------+
                  |            Hadoop Streaming             |
                  +-----------------------------------------+
                                       |
    [HDFS Input Data] ---> (stdin) -> [Python Mapper] -> (stdout) -> [Key-Value Pairs]
                                                                            |
                                                                   (Shuffle & Sort)
                                                                            |
    [Sorted Key-Value Pairs] -> (stdin) -> [Python Reducer] -> (stdout) -> [HDFS Output Data]
```

### Key Concepts:
- **Standard Input (stdin)**: Your Python script reads input line-by-line from standard input using `sys.stdin`.
- **Standard Output (stdout)**: Your mapper and reducer write key-value pairs separated by a tab (`\t`) to standard output using `print()`.
- **Shuffle & Sort**: Hadoop automatically intercepts the output of the mappers, sorts it by key, and groups identical keys together before feeding the sorted stream into the reducer's `stdin`.

---

## 2. Program 1: WordCount

This program counts the occurrences of every word in a text input file ([words.txt](file:///mnt/Code/college_project/sem2_lab_programs/cloud/input/words.txt)).

### A. Mapper: [wordcount_mapper.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/wordcount_mapper.py)
* **Objective**: Tokenize input lines into individual words and emit a pair `(word, 1)` for each word.

```python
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
```
* **Step-by-step logic**:
  1. `sys.stdin` reads the input file line-by-line.
  2. `line.strip().split()` removes surrounding whitespace and splits the line by any whitespace character into a list of words.
  3. The script loops over each word and prints `word\t1` (a tab-separated key-value pair) to standard output.

---

### B. Reducer: [wordcount_reducer.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/wordcount_reducer.py)
* **Objective**: Aggregate the counts for each word.

```python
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
```
* **Step-by-step logic**:
  1. Hadoop ensures that the input to the reducer is sorted by the word (key).
  2. The loop parses each line by splitting on `\t` into `word` and `count` (which is cast to `int`).
  3. If the incoming `word` matches `current_word`, we accumulate the count (`current_count += count`).
  4. If the incoming `word` is different, it means we have finished reading all occurrences of `current_word`. We output the accumulated total (`print(f"{current_word}\t{current_count}")`) and reset the accumulator variables for the new word.
  5. The final block after the loop prints the very last word's count.

---

## 3. Program 2: WordFrequency

This program computes the frequency of words but cleans the words first to ensure that casing and punctuation do not create duplicate counts (e.g., `"Hadoop"`, `"Hadoop."`, and `"hadoop"` should all count as `"hadoop"`).

### A. Mapper: [wordfrequency_mapper.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/wordfrequency_mapper.py)
* **Objective**: Clean and lowercase words before emitting them.

```python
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
```
* **Crucial Differences from WordCount Mapper**:
  - Uses `re.sub(r'[^a-zA-Z]', '', word)` to remove any characters that are **not** letters (removing commas, periods, exclamation marks, etc.).
  - Applies `.lower()` to convert the word to lowercase.
  - Emits the cleaned, lowercase word.

---

### B. Reducer: [wordfrequency_reducer.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/wordfrequency_reducer.py)
* **Objective**: Aggregate counts. The reducer logic is identical to the WordCount reducer.
```python
# (Logic identical to wordcount_reducer.py - aggregates count for each clean_word)
```

---

## 4. Program 3: MaxTemperature

This program finds the maximum temperature recorded for each year.

* **Input Data Structure ([temperatures.txt](file:///mnt/Code/college_project/sem2_lab_programs/cloud/input/temperatures.txt))**:
  ```text
  1990 32
  1990,34
  1991 30
  ```
  The separator can be a space, comma, or tab.

### A. Mapper: [maxtemp_mapper.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/maxtemp_mapper.py)
* **Objective**: Parse input lines, split them based on different separators, and extract the year and temperature.

```python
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
```
* **Step-by-step logic**:
  1. `re.split(r'[,\s\t]+', line)` splits the line using a regex pattern that matches one or more commas, spaces, or tabs. This robustly handles both `1990 32` and `1990,34`.
  2. Extracts `year` (key) and converts `temp` to an integer (value).
  3. Outputs `year\ttemp`.

---

### B. Reducer: [maxtemp_reducer.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/maxtemp_reducer.py)
* **Objective**: Find the maximum temperature for each year.

```python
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
```
* **Step-by-step logic**:
  1. Input is sorted by year.
  2. For each year, we compare the incoming `temp` against the current `max_temp` using `max(max_temp, temp)`.
  3. When the year changes, we print the maximum temperature of the previous year and reset `max_temp` to the temperature of the new year.

---

## 5. Program 4: StudentGrades

This program processes student grades to calculate the average marks for each student across all subjects and assign them a letter grade.

* **Input Data Structure ([grades.txt](file:///mnt/Code/college_project/sem2_lab_programs/cloud/input/grades.txt))**:
  `StudentName,Subject,Marks` (e.g. `Alice,Math,85`)

### A. Mapper: [grades_mapper.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/grades_mapper.py)
* **Objective**: Parse the CSV line and emit the name and marks.

```python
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
```
* **Step-by-step logic**:
  1. Splits the line by comma `,`.
  2. Discards the subject (`tokens[1]`).
  3. Emits `StudentName\tMarks` (e.g. `Alice\t85`).

---

### B. Reducer: [grades_reducer.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/grades_reducer.py)
* **Objective**: Calculate average marks and determine the grade.

```python
#!/usr/bin/env python3
import sys

current_student = None
marks_sum = 0
marks_count = 0
student = None

def get_grade(avg):
    if avg >= 90:
        return "A+ (Excellent)"
    elif avg >= 80:
        return "A (Very Good)"
    elif avg >= 70:
        return "B (Good)"
    elif avg >= 60:
        return "C (Satisfactory)"
    elif avg >= 50:
        return "D (Pass)"
    else:
        return "F (Fail)"

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    try:
        student, marks = line.split('\t', 1)
        marks = int(marks)
    except ValueError:
        continue

    if current_student == student:
        marks_sum += marks
        marks_count += 1
    else:
        if current_student:
            avg = marks_sum / marks_count
            grade = get_grade(avg)
            print(f"{current_student}\tAverage Marks: {avg:.2f}, Grade: {grade}")
        current_student = student
        marks_sum = marks
        marks_count = 1

# Output for the last student
if current_student == student:
    avg = marks_sum / marks_count
    grade = get_grade(avg)
    print(f"{current_student}\tAverage Marks: {avg:.2f}, Grade: {grade}")
```
* **Step-by-step logic**:
  1. Accumulates the sum of marks (`marks_sum`) and keeps track of count (`marks_count`) for the same student.
  2. When the student name changes:
     - Calculates average: `avg = marks_sum / marks_count`.
     - Passes the average to the helper function [get_grade](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/grades_reducer.py#L9) to classify the grade.
     - Emits the student name, average formatted to 2 decimal places, and the grade.

---

## 6. Program 5: HDFS Operations Utility

This script ([hdfs_ops.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/hdfs_ops.py)) is a wrapper tool that uses Python to run standard Hadoop HDFS shell commands.

```python
#!/usr/bin/env python3
import sys
import subprocess

def run_hdfs_cmd(cmd_list):
    full_cmd = ["hdfs", "dfs"] + cmd_list
    try:
        result = subprocess.run(full_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {' '.join(full_cmd)}", file=sys.stderr)
        print(e.stderr, file=sys.stderr)
        sys.exit(e.returncode)
```

### Explanation of HDFS operations inside the script:
- **`run_hdfs_cmd` function**:
  - Takes a list of flags and paths (e.g. `["-mkdir", "-p", "/my_dir"]`).
  - Prepends `["hdfs", "dfs"]` to make the full command.
  - Calls Python's standard `subprocess.run` to execute this terminal command.
  - Returns stdout or prints stderr and exits with error code on failure.
- **Operations Supported**:
  1. **`mkdir`**: Calls `hdfs dfs -mkdir -p <hdfs-dir-path>`.
  2. **`put`**: Copies local files to HDFS using `hdfs dfs -put -f <local-src-path> <hdfs-dest-path>`.
  3. **`get`**: Retrieves files from HDFS using `hdfs dfs -get -f <hdfs-src-path> <local-dest-path>`.
  4. **`ls`**: Lists folder contents in HDFS using `hdfs dfs -ls <hdfs-dir-path>`.

---

## 7. Program 6: Matrix Multiplication

This program performs matrix multiplication of two matrices (A and B) using MapReduce. The input contains the cell coordinates and values for both matrices.

* **Input Data Structure ([matrix.txt](file:///mnt/Code/college_project/sem2_lab_programs/cloud/input/matrix.txt))**:
  `matrix_name,row,col,value` (e.g. `A,0,0,1` or `B,0,0,7`)

### A. Mapper: [matrix_mapper.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/matrix_mapper.py)
* **Objective**: Emit components of the dot-product calculation mapped to each resulting output cell coordinates `(i, k)`.

```python
#!/usr/bin/env python3
import sys

# Matrix Dimensions
# A is of size I x J, B is J x K. Result C is I x K.
I = 2
K = 2

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    tokens = line.split(',')
    if len(tokens) >= 4:
        try:
            matrix = tokens[0].strip()
            row = int(tokens[1].strip())
            col = int(tokens[2].strip())
            val = float(tokens[3].strip())
            
            if matrix == 'A':
                # A[i, j] contributes to C[i, k] for all k
                for k in range(K):
                    print(f"{row},{k}\tA,{col},{val}")
            elif matrix == 'B':
                # B[j, k] contributes to C[i, k] for all i
                for i in range(I):
                    print(f"{i},{col}\tB,{row},{val}")
        except ValueError:
            continue
```

### B. Reducer: [matrix_reducer.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/matrix_reducer.py)
* **Objective**: Perform the dot product multiplication and summation for each output cell.

```python
#!/usr/bin/env python3
import sys

current_key = None
A_vals = {}
B_vals = {}

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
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
        if current_key:
            cell_value = 0.0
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

if current_key:
    cell_value = 0.0
    for j in set(A_vals.keys()).intersection(B_vals.keys()):
        cell_value += A_vals[j] * B_vals[j]
    print(f"{current_key}\t{cell_value}")
```

---

## 8. Program 7: Uber Trips Analysis

This program analyzes Uber ride details to count the total number of trips completed by each driver.

* **Input Data Structure ([uber.txt](file:///mnt/Code/college_project/sem2_lab_programs/cloud/input/uber.txt))**:
  `driver_id,trip_id,date,pickup_location,fare` (e.g. `D001,T1001,2026-06-01,Downtown,15.50`)

### A. Mapper: [uber_mapper.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/uber_mapper.py)
* **Objective**: Parse input ride transactions and emit the driver ID with a count of 1.

```python
#!/usr/bin/env python3
import sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
    tokens = line.split(',')
    if len(tokens) >= 1:
        driver_id = tokens[0].strip()
        if driver_id:
            print(f"{driver_id}\t1")
```

### B. Reducer: [uber_reducer.py](file:///mnt/Code/college_project/sem2_lab_programs/cloud/python/uber_reducer.py)
* **Objective**: Sum up all trips for each driver.

```python
#!/usr/bin/env python3
import sys

current_driver = None
current_count = 0
driver = None

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    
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

if current_driver == driver:
    print(f"{current_driver}\tTotal Trips: {current_count}")
```

---

## 9. Execution Script: `run_python_jobs.sh`

The shell script [run_python_jobs.sh](file:///mnt/Code/college_project/sem2_lab_programs/cloud/run_python_jobs.sh) manages configuration and triggers the MapReduce jobs on your system.

Let's dissect its key components:

```bash
#!/usr/bin/env bash

# Exit immediately if a command exits with a non-zero status.
set -e

# Path to the Hadoop Streaming jar file
STREAMING_JAR="/usr/local/hadoop/share/hadoop/tools/lib/hadoop-streaming-3.3.6.jar"

# Setup environment to use local standalone mode for testing if cluster is down
export HADOOP_CONF_DIR=/tmp

echo "=== Cleaning old Python MapReduce outputs ==="
rm -rf output/py_*
```

### Configuration Breakdown:
- **`set -e`**: Tells the shell to abort immediately if any script command fails.
- **`STREAMING_JAR`**: Variable holding the path to the Hadoop streaming library. In Ubuntu systems, this path might vary depending on the version (e.g., change `3.3.6` to match your actual Hadoop installation).
- **`export HADOOP_CONF_DIR=/tmp`**: Sets Hadoop to run in **standalone (local) mode** if the cluster configuration in `/etc/hadoop` is not active. This ensures the job runs locally on the JVM without needing a running HDFS/YARN cluster daemon.
- **`rm -rf output/py_*`**: Cleans up previous runs, as Hadoop will crash if the output directory already exists.

### Executing a MapReduce Job:
```bash
hadoop jar "$STREAMING_JAR" \
  -files python/wordcount_mapper.py,python/wordcount_reducer.py \
  -mapper python/wordcount_mapper.py \
  -reducer python/wordcount_reducer.py \
  -input input/words.txt \
  -output output/py_wordcount
```

- **`hadoop jar "$STREAMING_JAR"`**: Runs the Java jar file for Hadoop streaming.
- **`-files python/wordcount_mapper.py,python/wordcount_reducer.py`**: **CRITICAL OPTION**. Tells Hadoop to distribute these Python files to the compute nodes (or local directories where execution occurs) so they are available to be executed.
- **`-mapper python/wordcount_mapper.py`**: Tells Hadoop which script to run as the Mapper.
- **`-reducer python/wordcount_reducer.py`**: Tells Hadoop which script to run as the Reducer.
- **`-input input/words.txt`**: Specifies the input file or folder.
- **`-output output/py_wordcount`**: Specifies the output directory where results will be stored.

---

## 10. How to Execute on Ubuntu

Here are the step-by-step instructions to run these scripts in Ubuntu.

### Step 1: Open the Terminal and Navigate to the Directory
Open your Ubuntu terminal and change directories (`cd`) to the workspace root:
```bash
cd /mnt/Code/college_project/sem2_lab_programs/cloud
```

### Step 2: Make the Scripts Executable
Hadoop requires that your Python mapper and reducer files, and the execution script, have execution permissions:
```bash
chmod +x python/*.py
chmod +x run_python_jobs.sh
```

### Step 3: Verify Hadoop Installation
Verify that your Hadoop path matches the script. Execute:
```bash
hadoop version
```
Also, confirm the location of your streaming jar. On typical Ubuntu installations, you can find it using:
```bash
find /usr/local/hadoop -name "hadoop-streaming-*.jar"
```
> [!IMPORTANT]
> If your streaming jar has a different version (e.g. `3.3.4` or `3.4.0`), edit the `STREAMING_JAR` variable in [run_python_jobs.sh](file:///mnt/Code/college_project/sem2_lab_programs/cloud/run_python_jobs.sh) line 7 to point to your actual jar.

### Step 4: Run the Execution Script
Run the bash script to execute all Python MapReduce programs sequentially:
```bash
./run_python_jobs.sh
```

### Step 5: Check the Output Results
Once successfully executed, output directories will be generated under the `output/` directory. You can inspect the final computed results using `cat`:

* **WordCount Result**:
  ```bash
  cat output/py_wordcount/part-00000
  ```
* **WordFrequency Result**:
  ```bash
  cat output/py_wordfrequency/part-00000
  ```
* **MaxTemperature Result**:
  ```bash
  cat output/py_maxtemp/part-00000
  ```
* **StudentGrades Result**:
  ```bash
  cat output/py_grades/part-00000
  ```
* **Matrix Multiplication Result**:
  ```bash
  cat output/py_matrix/part-00000
  ```
* **Uber Trips Analysis Result**:
  ```bash
  cat output/py_uber/part-00000
  ```

---
*Good luck with your Hadoop exams! Feel free to ask if you need further clarification on any line of code.*
