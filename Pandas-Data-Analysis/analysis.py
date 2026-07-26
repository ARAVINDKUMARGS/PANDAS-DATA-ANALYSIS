"""
analysis.py
-----------
End-to-end exploratory data analysis of a student performance dataset.

Run with:  python analysis.py

Outputs:
  - output/*.png           10 visualizations
  - output/insights.txt     auto-generated written insights
  - Console summary of statistics
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # safe for headless environments
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

DATA_PATH = "data/student_data.csv"
OUTPUT_DIR = "output"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric values with the column median (documented, reversible choice)."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        if df[col].isnull().any():
            median = df[col].median()
            df[col] = df[col].fillna(median)
    return df


def print_overview(df: pd.DataFrame, missing_before: pd.Series) -> None:
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    print("First 5 rows:")
    print(df.head(), "\n")
    print("Column info:")
    print(df.dtypes, "\n")
    print("Missing values BEFORE cleaning:")
    print(missing_before[missing_before > 0] if missing_before.any() else "  None\n")
    print("\nDescriptive statistics:")
    print(df.describe(), "\n")


def make_visualizations(df: pd.DataFrame, outdir: str) -> None:
    subjects = ["Math", "Science", "English"]

    # 1. Bar chart - average score by subject
    plt.figure(figsize=(7, 5))
    df[subjects].mean().plot(kind="bar", color=["#4C72B0", "#55A868", "#C44E52"])
    plt.title("Average Score by Subject")
    plt.ylabel("Average Score")
    plt.tight_layout()
    plt.savefig(f"{outdir}/01_bar_avg_scores.png", dpi=120)
    plt.close()

    # 2. Scatter - Math vs Science
    plt.figure(figsize=(7, 5))
    plt.scatter(df["Math"], df["Science"], alpha=0.4, c="#4C72B0")
    plt.xlabel("Math Score")
    plt.ylabel("Science Score")
    plt.title("Math vs Science Scores")
    plt.tight_layout()
    plt.savefig(f"{outdir}/02_scatter_math_science.png", dpi=120)
    plt.close()

    # 3. Correlation heatmap
    plt.figure(figsize=(7, 5))
    corr = df[subjects + ["StudyHours_Per_Day", "Attendance_Percent"]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{outdir}/03_heatmap_correlation.png", dpi=120)
    plt.close()

    # 4. Histogram of Math scores
    plt.figure(figsize=(7, 5))
    sns.histplot(df["Math"], bins=20, kde=True, color="#4C72B0")
    plt.title("Distribution of Math Scores")
    plt.tight_layout()
    plt.savefig(f"{outdir}/04_histogram_math.png", dpi=120)
    plt.close()

    # 5. Boxplot of scores by gender
    plt.figure(figsize=(7, 5))
    melted = df.melt(id_vars="Gender", value_vars=subjects, var_name="Subject", value_name="Score")
    sns.boxplot(data=melted, x="Subject", y="Score", hue="Gender")
    plt.title("Score Distribution by Subject and Gender")
    plt.tight_layout()
    plt.savefig(f"{outdir}/05_boxplot_gender.png", dpi=120)
    plt.close()

    # 6. Violin plot of study hours by gender
    plt.figure(figsize=(7, 5))
    sns.violinplot(data=df, x="Gender", y="StudyHours_Per_Day")
    plt.title("Study Hours per Day by Gender")
    plt.tight_layout()
    plt.savefig(f"{outdir}/06_violin_study_hours.png", dpi=120)
    plt.close()

    # 7. Line chart - average score vs study hours (binned)
    plt.figure(figsize=(7, 5))
    bins = pd.cut(df["StudyHours_Per_Day"], bins=8)
    grouped = df.groupby(bins, observed=True)[subjects].mean().mean(axis=1)
    grouped.index = [f"{iv.left:.1f}-{iv.right:.1f}" for iv in grouped.index]
    grouped.plot(kind="line", marker="o", color="#55A868")
    plt.title("Average Score vs Study Hours per Day")
    plt.xlabel("Study Hours per Day (binned)")
    plt.ylabel("Average Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{outdir}/07_line_studyhours_vs_score.png", dpi=120)
    plt.close()

    # 8. Pie chart - gender distribution
    plt.figure(figsize=(6, 6))
    df["Gender"].value_counts().plot(
        kind="pie", autopct="%1.1f%%", colors=["#4C72B0", "#DD8452"], ylabel=""
    )
    plt.title("Gender Distribution")
    plt.tight_layout()
    plt.savefig(f"{outdir}/08_pie_gender.png", dpi=120)
    plt.close()

    # 9. Scatter - attendance vs average score, colored by gender
    plt.figure(figsize=(7, 5))
    df["Average_Score"] = df[subjects].mean(axis=1)
    for g, color in zip(["M", "F"], ["#4C72B0", "#DD8452"]):
        subset = df[df["Gender"] == g]
        plt.scatter(subset["Attendance_Percent"], subset["Average_Score"], alpha=0.4, label=g, c=color)
    plt.xlabel("Attendance (%)")
    plt.ylabel("Average Score")
    plt.title("Attendance vs Average Score")
    plt.legend(title="Gender")
    plt.tight_layout()
    plt.savefig(f"{outdir}/09_scatter_attendance_vs_avg.png", dpi=120)
    plt.close()

    # 10. Pairplot of all numeric performance variables
    pairplot_cols = subjects + ["StudyHours_Per_Day", "Attendance_Percent"]
    g = sns.pairplot(df[pairplot_cols], diag_kind="kde", plot_kws={"alpha": 0.4})
    g.fig.suptitle("Pairwise Relationships", y=1.02)
    g.savefig(f"{outdir}/10_pairplot.png", dpi=120)
    plt.close("all")

    print(f"Saved 10 visualizations to '{outdir}/'")


def generate_insights(df: pd.DataFrame) -> list[str]:
    subjects = ["Math", "Science", "English"]
    insights = []

    avg_scores = df[subjects].mean()
    best_subject = avg_scores.idxmax()
    worst_subject = avg_scores.idxmin()
    insights.append(
        f"On average, students perform best in {best_subject} "
        f"({avg_scores[best_subject]:.1f}) and weakest in {worst_subject} "
        f"({avg_scores[worst_subject]:.1f})."
    )

    corr_study = df[subjects].mean(axis=1).corr(df["StudyHours_Per_Day"])
    insights.append(
        f"Study hours per day has a correlation of {corr_study:.2f} with average score, "
        f"suggesting a {'strong' if abs(corr_study) > 0.5 else 'moderate' if abs(corr_study) > 0.3 else 'weak'} "
        f"positive relationship between studying more and scoring higher."
    )

    corr_att = df[subjects].mean(axis=1).corr(df["Attendance_Percent"])
    insights.append(
        f"Attendance correlates with average score at {corr_att:.2f}, indicating that "
        f"{'attendance is a meaningful predictor of performance' if abs(corr_att) > 0.3 else 'attendance alone is only weakly related to performance'}."
    )

    gender_avg = df.groupby("Gender")[subjects].mean().mean(axis=1)
    gap = abs(gender_avg.get("M", 0) - gender_avg.get("F", 0))
    higher_gender = gender_avg.idxmax()
    insights.append(
        f"Average scores differ by {gap:.1f} points between genders, with "
        f"{'male' if higher_gender == 'M' else 'female'} students scoring slightly higher on average."
    )

    top_performers = df.nlargest(5, "Average_Score")[["Name", "Average_Score"]]
    insights.append(
        "Top 5 performers: " + ", ".join(
            f"{row.Name} ({row.Average_Score:.0f})" for row in top_performers.itertuples()
        )
    )

    low_attendance = df[df["Attendance_Percent"] < 70]
    if len(low_attendance) > 0:
        pct = len(low_attendance) / len(df) * 100
        insights.append(
            f"{len(low_attendance)} students ({pct:.1f}%) have attendance below 70%, "
            f"which may be worth flagging for academic support."
        )

    return insights


def save_insights(insights: list[str], outdir: str) -> None:
    path = f"{outdir}/insights.txt"
    with open(path, "w") as f:
        f.write("AUTO-GENERATED INSIGHTS\n")
        f.write("=" * 60 + "\n\n")
        for i, line in enumerate(insights, 1):
            f.write(f"{i}. {line}\n\n")
    print(f"Saved written insights to '{path}'")


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df_raw = load_data(DATA_PATH)
    missing_before = df_raw.isnull().sum()

    df = clean_data(df_raw)
    print_overview(df, missing_before)

    make_visualizations(df, OUTPUT_DIR)

    insights = generate_insights(df)
    print("\n" + "=" * 60)
    print("AUTO-GENERATED INSIGHTS")
    print("=" * 60)
    for i, line in enumerate(insights, 1):
        print(f"{i}. {line}\n")

    save_insights(insights, OUTPUT_DIR)
    print("\nDone. Check the 'output/' folder for charts and insights.")


if __name__ == "__main__":
    main()
