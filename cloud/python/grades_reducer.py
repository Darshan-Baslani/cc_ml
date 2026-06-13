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
