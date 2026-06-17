#!/usr/bin/env bash

# Exit immediately if a command exits with a non-zero status.
set -e

# Path to the Hadoop Streaming jar file
STREAMING_JAR="/usr/local/hadoop/share/hadoop/tools/lib/hadoop-streaming-3.3.6.jar"

# Setup environment to use local standalone mode for testing if cluster is down
export HADOOP_CONF_DIR=/tmp

echo "=== Cleaning old Python MapReduce outputs ==="
rm -rf output/py_*

echo -e "\n=== Running Program 3: Python WordCount ==="
hadoop jar "$STREAMING_JAR" \
  -files python/wordcount_mapper.py,python/wordcount_reducer.py \
  -mapper python/wordcount_mapper.py \
  -reducer python/wordcount_reducer.py \
  -input input/words.txt \
  -output output/py_wordcount
echo "WordCount output written to: output/py_wordcount/part-00000"

echo -e "\n=== Running Program 4: Python WordFrequency ==="
hadoop jar "$STREAMING_JAR" \
  -files python/wordfrequency_mapper.py,python/wordfrequency_reducer.py \
  -mapper python/wordfrequency_mapper.py \
  -reducer python/wordfrequency_reducer.py \
  -input input/words.txt \
  -output output/py_wordfrequency
echo "WordFrequency output written to: output/py_wordfrequency/part-00000"

echo -e "\n=== Running Program 5: Python MaxTemperature ==="
hadoop jar "$STREAMING_JAR" \
  -files python/maxtemp_mapper.py,python/maxtemp_reducer.py \
  -mapper python/maxtemp_mapper.py \
  -reducer python/maxtemp_reducer.py \
  -input input/temperatures.txt \
  -output output/py_maxtemp
echo "MaxTemperature output written to: output/py_maxtemp/part-00000"

echo -e "\n=== Running Program 6: Python StudentGrades ==="
hadoop jar "$STREAMING_JAR" \
  -files python/grades_mapper.py,python/grades_reducer.py \
  -mapper python/grades_mapper.py \
  -reducer python/grades_reducer.py \
  -input input/grades.txt \
  -output output/py_grades
echo "StudentGrades output written to: output/py_grades/part-00000"

echo -e "\n=== Running Program 7: Python Matrix Multiplication ==="
hadoop jar "$STREAMING_JAR" \
  -files python/matrix_mapper.py,python/matrix_reducer.py \
  -mapper python/matrix_mapper.py \
  -reducer python/matrix_reducer.py \
  -input input/matrix.txt \
  -output output/py_matrix
echo "Matrix Multiplication output written to: output/py_matrix/part-00000"

echo -e "\n=== Running Program 8: Python Uber Trips Analysis ==="
hadoop jar "$STREAMING_JAR" \
  -files python/uber_mapper.py,python/uber_reducer.py \
  -mapper python/uber_mapper.py \
  -reducer python/uber_reducer.py \
  -input input/uber.txt \
  -output output/py_uber
echo "Uber Trips Analysis output written to: output/py_uber/part-00000"

echo -e "\n=== All Python MapReduce jobs executed successfully! ==="

