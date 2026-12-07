# ================================================================
# PROJECT: SCHOOL ATTENDANCE TRACKER & ANALYTICS
# Dataset: 2018-2019 Daily Attendance (provided by the user)
#
# IMPORTANT:
# This dataset contains DAILY SCHOOL-LEVEL totals, not individual
# student names or student-level attendance records.
#
# Libraries:
# pandas      - loading, cleaning and analysing tabular data
# numpy       - numerical calculations
# matplotlib - charts
# seaborn     - statistical visualisations
# pathlib     - file and folder paths (Python standard library)
# ================================================================


# ------------------------- STEP 1 --------------------------------
# Import the libraries required for this project.

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ------------------------- STEP 2 --------------------------------
# Define the project folders and important settings.

PROJECT_FOLDER = Path(__file__).resolve().parent
DATA_FILE = PROJECT_FOLDER / "data" / "attendance.csv"
OUTPUT_FOLDER = PROJECT_FOLDER / "output"

# Create the output folder automatically if it does not exist.
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Minimum attendance percentage used to flag low-attendance days.
# This is an analytical alert threshold, not a claim about a
# school's official legal eligibility rules.
ATTENDANCE_THRESHOLD = 75

REQUIRED_COLUMNS = [
    "School DBN", "Date", "Enrolled",
    "Absent", "Present", "Released"
]

sns.set_theme(style="whitegrid")


# ------------------------- STEP 3 --------------------------------
# Load the original CSV dataset.

def load_dataset():
    print("\nSTEP 1: LOADING THE DATASET")
    print("-" * 65)

    if not DATA_FILE.exists():
        print("Dataset not found.")
        print("Put attendance.csv inside the project's data folder.")
        return None

    # Read school codes as text so leading zeroes are preserved.
    df = pd.read_csv(DATA_FILE, dtype={"School DBN": "string"})

    print("Dataset loaded successfully!")
    print("File:", DATA_FILE.name)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    return df


# ------------------------- STEP 4 --------------------------------
# Explore the dataset before changing it.
# This is called Exploratory Data Analysis (EDA).

def explore_dataset(df):
    print("\nSTEP 2: EXPLORATORY DATA ANALYSIS")
    print("-" * 65)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types and non-null counts:")
    df.info()

    print("\nStatistical summary:")
    print(df.describe(include="all").to_string())

    print("\nMissing values in each column:")
    print(df.isna().sum().to_string())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nNumber of different schools:",
          df["School DBN"].nunique())


# ------------------------- STEP 5 --------------------------------
# Clean the dataset.
#
# Cleaning includes:
# 1. Removing spaces from column names and school codes.
# 2. Converting attendance counts to numeric values.
# 3. Converting YYYYMMDD dates into proper datetime values.
# 4. Removing invalid and duplicate records.
# 5. Checking that attendance categories reconcile with enrollment.

def clean_dataset(df):
    print("\nSTEP 3: DATA CLEANING")
    print("-" * 65)

    cleaned = df.copy()

    # Remove accidental spaces in column headings.
    cleaned.columns = cleaned.columns.str.strip()

    # Check that the required dataset columns exist.
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in cleaned.columns
    ]

    if missing_columns:
        raise ValueError(
            "Required columns missing from CSV: "
            + ", ".join(missing_columns)
        )

    # Clean school identification codes.
    cleaned["School DBN"] = (
        cleaned["School DBN"].astype("string").str.strip()
    )

    # Convert counts to numeric.
    # Invalid text values become NaN and are handled below.
    numeric_columns = ["Enrolled", "Absent", "Present", "Released"]

    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(
            cleaned[column], errors="coerce"
        )

    # The source date is stored as an integer like 20180905.
    # Convert it into a readable pandas datetime value.
    cleaned["Date"] = pd.to_datetime(
        cleaned["Date"].astype("string"),
        format="%Y%m%d",
        errors="coerce"
    )

    before = len(cleaned)

    # Remove rows missing essential information.
    cleaned = cleaned.dropna(
        subset=REQUIRED_COLUMNS
    )

    print("Rows removed due to missing/invalid required values:",
          before - len(cleaned))

    # Attendance counts cannot be negative.
    valid_counts = (
        (cleaned[numeric_columns] >= 0).all(axis=1)
    )

    before = len(cleaned)
    cleaned = cleaned[valid_counts]

    print("Rows removed due to negative counts:",
          before - len(cleaned))

    # Remove duplicate school-date records.
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates(
        subset=["School DBN", "Date"],
        keep="first"
    )

    print("Duplicate school-date records removed:",
          before - len(cleaned))

    # Check the dataset's count relationship.
    # In this dataset:
    # Enrolled = Present + Absent + Released
    cleaned["Count_Check"] = (
        cleaned["Present"]
        + cleaned["Absent"]
        + cleaned["Released"]
        == cleaned["Enrolled"]
    )

    inconsistent = (~cleaned["Count_Check"]).sum()

    print("Rows with inconsistent attendance totals:",
          inconsistent)

    if inconsistent > 0:
        print("Warning: inconsistent rows are retained for review.")

    # Calculate two useful rates:
    #
    # Overall presence rate = Present / Enrolled * 100
    # Presence among non-released students =
    # Present / (Present + Absent) * 100
    #
    # The second measure excludes Released students from its
    # denominator. Both measures are retained to make the
    # denominator transparent.

    cleaned["Attendance_Rate"] = np.where(
        cleaned["Enrolled"] > 0,
        cleaned["Present"] / cleaned["Enrolled"] * 100,
        np.nan
    )

    active_students = cleaned["Present"] + cleaned["Absent"]

    cleaned["Attendance_Rate_Excluding_Released"] = np.where(
        active_students > 0,
        cleaned["Present"] / active_students * 100,
        np.nan
    )

    cleaned["Attendance_Flag"] = np.where(
        cleaned["Attendance_Rate"] < ATTENDANCE_THRESHOLD,
        "Below threshold",
        "At/above threshold"
    )

    # Sort records for easier analysis.
    cleaned = cleaned.sort_values(
        ["School DBN", "Date"]
    ).reset_index(drop=True)

    print("\nCleaning completed.")
    print("Cleaned rows:", len(cleaned))
    print("\nCleaned data preview:")
    print(cleaned.head().to_string(index=False))

    return cleaned


# ------------------------- STEP 6 --------------------------------
# Create an overall summary and a school-wise summary.

def calculate_summaries(df):
    print("\nSTEP 4: CALCULATING ATTENDANCE SUMMARIES")
    print("-" * 65)

    # Overall daily attendance across all schools.
    overall = (
        df.groupby("Date", as_index=False)
        [["Enrolled", "Present", "Absent", "Released"]]
        .sum()
    )

    overall["Attendance_Rate"] = np.where(
        overall["Enrolled"] > 0,
        overall["Present"] / overall["Enrolled"] * 100,
        np.nan
    )

    overall["Attendance_Rate_Excluding_Released"] = np.where(
        (overall["Present"] + overall["Absent"]) > 0,
        overall["Present"] /
        (overall["Present"] + overall["Absent"]) * 100,
        np.nan
    )

    # School-wise totals across all dates.
    school_summary = (
        df.groupby("School DBN", as_index=False)
        [["Enrolled", "Present", "Absent", "Released"]]
        .sum()
    )

    school_summary["Attendance_Rate"] = np.where(
        school_summary["Enrolled"] > 0,
        school_summary["Present"] /
        school_summary["Enrolled"] * 100,
        np.nan
    )

    school_summary["Attendance_Rate_Excluding_Released"] = np.where(
        (school_summary["Present"] + school_summary["Absent"]) > 0,
        school_summary["Present"] /
        (school_summary["Present"] + school_summary["Absent"]) * 100,
        np.nan
    )

    school_summary["Attendance_Flag"] = np.where(
        school_summary["Attendance_Rate"] < ATTENDANCE_THRESHOLD,
        "Below threshold",
        "At/above threshold"
    )

    # Add the number of daily records available for each school.
    record_counts = (
        df.groupby("School DBN")
        .size()
        .rename("Days_Recorded")
        .reset_index()
    )

    school_summary = school_summary.merge(
        record_counts, on="School DBN", how="left"
    )

    return overall, school_summary


# ------------------------- STEP 7 --------------------------------
# Display key statistics in the terminal.

def show_statistics(df, school_summary):
    print("\nSTEP 5: OVERALL ATTENDANCE STATISTICS")
    print("-" * 65)

    total_enrolled = df["Enrolled"].sum()
    total_present = df["Present"].sum()
    total_absent = df["Absent"].sum()
    total_released = df["Released"].sum()

    overall_rate = (
        total_present / total_enrolled * 100
        if total_enrolled else 0
    )

    print("Total daily school records:", len(df))
    print("Number of schools:", df["School DBN"].nunique())
    print("Date range:",
          df["Date"].min().date(), "to", df["Date"].max().date())
    print("Total enrolled counts across daily records:",
          f"{total_enrolled:,.0f}")
    print("Total present counts:", f"{total_present:,.0f}")
    print("Total absent counts:", f"{total_absent:,.0f}")
    print("Total released counts:", f"{total_released:,.0f}")
    print("Overall presence rate:", f"{overall_rate:.2f}%")

    below = (
        school_summary["Attendance_Flag"] == "Below threshold"
    ).sum()

    print("Schools below the selected aggregate threshold:", below)
    print("Threshold used:", ATTENDANCE_THRESHOLD, "%")

    print("\nTop 10 schools by aggregate presence rate:")
    print(
        school_summary.nlargest(10, "Attendance_Rate")
        [["School DBN", "Attendance_Rate", "Days_Recorded"]]
        .to_string(index=False)
    )


# ------------------------- STEP 8 --------------------------------
# Search for a school using its School DBN code.

def search_school(df):
    print("\nSCHOOL SEARCH")
    school_code = input(
        "Enter School DBN (example: 01M015): "
    ).strip().upper()

    result = df[
        df["School DBN"].str.upper() == school_code
    ].sort_values("Date")

    if result.empty:
        print("No records found for this school.")
        return

    print("\nDaily records for", school_code)
    print(result.to_string(index=False))

    enrolled = result["Enrolled"].sum()
    present = result["Present"].sum()
    absent = result["Absent"].sum()

    rate = present / enrolled * 100 if enrolled else np.nan

    print("\nSchool summary")
    print("Days recorded:", len(result))
    print("Total enrolled counts:", f"{enrolled:,.0f}")
    print("Total present counts:", f"{present:,.0f}")
    print("Total absent counts:", f"{absent:,.0f}")
    print("Aggregate presence rate:", f"{rate:.2f}%")


# ------------------------- STEP 9 --------------------------------
# Show the lowest-attendance school-days.

def show_low_attendance_days(df):
    print("\nLOW ATTENDANCE SCHOOL-DAYS")
    low_days = (
        df[df["Attendance_Rate"] < ATTENDANCE_THRESHOLD]
        .sort_values("Attendance_Rate")
    )

    if low_days.empty:
        print("No school-days are below the selected threshold.")
    else:
        print(
            low_days[
                ["School DBN", "Date", "Enrolled",
                 "Present", "Absent", "Released", "Attendance_Rate"]
            ].head(30).to_string(index=False)
        )

    print("\nShowing at most 30 lowest-attendance records.")


# ------------------------- STEP 10 -------------------------------
# Generate charts using Matplotlib and Seaborn.

def generate_charts(df, overall, school_summary):
    print("\nSTEP 6: GENERATING VISUALIZATIONS")
    print("-" * 65)

    # CHART 1: Overall attendance trend by date.
    plt.figure(figsize=(13, 6))
    sns.lineplot(
        data=overall,
        x="Date",
        y="Attendance_Rate"
    )
    plt.axhline(
        ATTENDANCE_THRESHOLD,
        linestyle="--",
        label=f"{ATTENDANCE_THRESHOLD}% threshold"
    )
    plt.title("Overall Daily School Attendance Rate")
    plt.xlabel("Date")
    plt.ylabel("Presence Rate (%)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "overall_attendance_trend.png", dpi=150)
    plt.show()
    plt.close()

    # CHART 2: Ten schools with the lowest aggregate attendance rates.
    lowest = school_summary.nsmallest(10, "Attendance_Rate")

    plt.figure(figsize=(11, 6))
    sns.barplot(
        data=lowest,
        x="Attendance_Rate",
        y="School DBN"
    )
    plt.axvline(
        ATTENDANCE_THRESHOLD,
        linestyle="--",
        label=f"{ATTENDANCE_THRESHOLD}% threshold"
    )
    plt.title("10 Schools with Lowest Aggregate Presence Rate")
    plt.xlabel("Presence Rate (%)")
    plt.ylabel("School DBN")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "lowest_attendance_schools.png", dpi=150)
    plt.show()
    plt.close()

    # CHART 3: Overall present vs absent vs released counts.
    totals = pd.Series({
        "Present": df["Present"].sum(),
        "Absent": df["Absent"].sum(),
        "Released": df["Released"].sum()
    })

    plt.figure(figsize=(8, 8))
    plt.pie(
        totals,
        labels=totals.index,
        autopct="%1.1f%%",
        startangle=90
    )
    plt.title("Distribution of Daily Attendance Counts")
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "attendance_distribution.png", dpi=150)
    plt.show()
    plt.close()

    # CHART 4: Attendance rate distribution across school-day records.
    plt.figure(figsize=(10, 6))
    sns.histplot(
        data=df,
        x="Attendance_Rate",
        bins=30,
        kde=True
    )
    plt.axvline(
        ATTENDANCE_THRESHOLD,
        linestyle="--",
        label=f"{ATTENDANCE_THRESHOLD}% threshold"
    )
    plt.title("Distribution of School-Day Attendance Rates")
    plt.xlabel("Presence Rate (%)")
    plt.ylabel("Number of School-Day Records")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_FOLDER / "attendance_rate_distribution.png", dpi=150)
    plt.show()
    plt.close()

    print("Four charts saved in:", OUTPUT_FOLDER)


# ------------------------- STEP 11 -------------------------------
# Export the cleaned dataset and analysis reports to CSV files.

def export_reports(df, overall, school_summary):
    print("\nSTEP 7: EXPORTING REPORTS")
    print("-" * 65)

    df.to_csv(
        OUTPUT_FOLDER / "cleaned_attendance_data.csv",
        index=False
    )

    overall.to_csv(
        OUTPUT_FOLDER / "daily_overall_summary.csv",
        index=False
    )

    school_summary.to_csv(
        OUTPUT_FOLDER / "school_attendance_summary.csv",
        index=False
    )

    print("Reports exported successfully.")
    print("Location:", OUTPUT_FOLDER)


# ------------------------- STEP 12 -------------------------------
# Main function: run the complete project in the correct order.

def main():
    print("=" * 65)
    print("          SCHOOL ATTENDANCE TRACKER & ANALYTICS")
    print("=" * 65)

    # 1. Load original data.
    original_df = load_dataset()

    if original_df is None:
        return

    # 2. Explore original data.
    explore_dataset(original_df)

    # 3. Clean the dataset.
    cleaned_df = clean_dataset(original_df)

    if cleaned_df.empty:
        print("No valid records available after cleaning.")
        return

    # 4. Calculate summaries.
    overall, school_summary = calculate_summaries(cleaned_df)

    # 5. Display initial statistics.
    show_statistics(cleaned_df, school_summary)

    # 6. Interactive menu.
    while True:
        print("\n" + "=" * 65)
        print("                  MAIN MENU")
        print("=" * 65)
        print("1. View overall statistics")
        print("2. Search school by DBN")
        print("3. View low-attendance school-days")
        print("4. Generate attendance charts")
        print("5. Export cleaned data and reports")
        print("6. Exit")

        choice = input("\nEnter your choice (1-6): ").strip()

        if choice == "1":
            show_statistics(cleaned_df, school_summary)

        elif choice == "2":
            search_school(cleaned_df)

        elif choice == "3":
            show_low_attendance_days(cleaned_df)

        elif choice == "4":
            generate_charts(cleaned_df, overall, school_summary)

        elif choice == "5":
            export_reports(cleaned_df, overall, school_summary)

        elif choice == "6":
            print("\nThank you for using the School Attendance Tracker!")
            break

        else:
            print("Invalid choice. Please enter a number from 1 to 6.")


# ------------------------- STEP 13 -------------------------------
# This condition runs main() only when this file is executed
# directly, not when it is imported into another Python file.

if __name__ == "__main__":
    main()
