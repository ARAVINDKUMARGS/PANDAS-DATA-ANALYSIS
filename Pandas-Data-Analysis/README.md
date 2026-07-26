# 📊 Student Performance Data Analysis

An end-to-end exploratory data analysis (EDA) project on a 1,000-row
synthetic student performance dataset, built with **Pandas**,
**Matplotlib**, and **Seaborn**.

## Features

- Loads and inspects a 1,000-row dataset (9 columns)
- Handles missing values (median imputation, clearly documented)
- Full descriptive statistics
- **10 visualizations**:
  1. Bar chart — average score by subject
  2. Scatter plot — Math vs Science
  3. Correlation heatmap
  4. Histogram — Math score distribution
  5. Boxplot — scores by subject and gender
  6. Violin plot — study hours by gender
  7. Line chart — average score vs study hours
  8. Pie chart — gender distribution
  9. Scatter plot — attendance vs average score
  10. Pairplot — all numeric variables
- **Automatic written insights** (`output/insights.txt`) generated from
  the data (top performers, correlations, at-risk students, etc.)

## Project Structure

```
Pandas-Data-Analysis/
├── analysis.py
├── data/
│   └── student_data.csv     # 1,000 rows
├── output/                  # generated on run: charts + insights.txt
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python analysis.py
```

This prints a full console report (shape, dtypes, missing values,
descriptive statistics, insights) and saves 10 PNG charts plus
`insights.txt` to the `output/` folder.

## Dataset

`data/student_data.csv` contains 1,000 synthetic student records with:

| Column | Description |
|---|---|
| Student_ID | Unique identifier |
| Name | Student name |
| Age | 18–23 |
| Gender | M / F |
| StudyHours_Per_Day | Self-reported average study hours |
| Attendance_Percent | Class attendance % (has some missing values) |
| Math, Science, English | Subject scores out of 100 (English has some missing values) |

Scores are generated with a realistic dependency on study hours and
attendance plus random noise, so correlations in the charts reflect a
believable (not perfectly linear) relationship.

## Sample insight output

```
1. On average, students perform best in Math (72.8) and weakest in English (66.9).
2. Study hours per day has a correlation of 0.83 with average score...
3. Attendance correlates with average score at 0.34...
4. Average scores differ by 0.4 points between genders...
5. Top 5 performers: ...
6. 117 students (11.7%) have attendance below 70%...
```

## Possible extensions

- Swap in a real-world dataset (e.g. from Kaggle) — the pipeline works
  unchanged as long as column names match, or with a small config tweak
- Export a PDF/Word report bundling the charts and insights automatically
- Add a Streamlit dashboard for interactive exploration
