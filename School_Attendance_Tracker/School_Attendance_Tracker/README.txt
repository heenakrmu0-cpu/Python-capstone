# School Attendance Tracker & Analytics

## About this project
This Python project analyses the supplied 2018-2019 daily school attendance CSV.
The data is aggregated at school-and-date level. It does not contain individual
student names or individual student attendance histories.

## Project structure
- attendance_tracker.py : complete commented Python application
- requirements.txt      : external Python libraries
- data/attendance.csv   : dataset extracted from the supplied archive.zip
- output/               : generated CSV reports and charts

## Setup on Windows
1. Install Python 3 from https://www.python.org/downloads/
2. Open this folder in VS Code.
3. Open Terminal > New Terminal.
4. Create a virtual environment:
   python -m venv venv
5. Activate it:
   venv\Scripts\activate
6. Install libraries:
   pip install -r requirements.txt
7. Run:
   python attendance_tracker.py

## Menu
1. View overall statistics
2. Search school by School DBN (example: 01M015)
3. View low-attendance school-days
4. Generate charts
5. Export reports
6. Exit

## Attendance measures
Attendance_Rate = Present / Enrolled * 100
Attendance_Rate_Excluding_Released = Present / (Present + Absent) * 100

Both rates are included because the dataset has a separate Released category.
The 75% threshold is an adjustable analytical flag, not a statement about
official policy.

## Libraries
- pandas: CSV loading, data cleaning, grouping and exporting
- numpy: numerical calculations
- matplotlib: charts
- seaborn: statistical visualisations
- pathlib: file paths (part of Python standard library)
