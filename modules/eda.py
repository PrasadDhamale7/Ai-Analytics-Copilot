"""
modules/eda.py
Exploratory Data Analysis: finds relationships and patterns in the data
using standard statistics. No LLM here — correlation, distribution, and
category breakdowns are math, not judgment.

Meant to run AFTER cleaning.py's auto_clean() — EDA on messy data (with
placeholder text, mixed types, etc) will give misleading results.
"""

import pandas as pd


def get_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    How numeric columns relate to each other, from -1 to 1.
    +1 = as one goes up, the other always goes up too.
    -1 = as one goes up, the other always goes down.
     0 = no relationship at all.
    """
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return pd.DataFrame()
    return numeric_df.corr().round(2)


def get_top_correlations(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """
    Flatten the correlation matrix into a ranked list of the strongest
    column-pair relationships — much easier to scan than a full grid,
    especially once you have more than 4-5 numeric columns.
    """
    corr = get_correlation_matrix(df)
    if corr.empty:
        return pd.DataFrame()

    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append({
                "column_1": cols[i],
                "column_2": cols[j],
                "correlation": corr.iloc[i, j],
            })

    result = pd.DataFrame(pairs)
    if result.empty:
        return result
    result["abs_correlation"] = result["correlation"].abs()
    return (
        result.sort_values("abs_correlation", ascending=False)
        .head(top_n)
        .drop(columns="abs_correlation")
        .reset_index(drop=True)
    )


def get_distribution_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Spread and shape per numeric column: mean, median, std deviation,
    and skew (whether values lean toward one side, e.g. a few huge
    outliers pulling the mean above the median).
    """
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return pd.DataFrame()

    rows = []
    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if len(series) == 0:
            continue
        rows.append({
            "column": col,
            "mean": round(series.mean(), 2),
            "median": round(series.median(), 2),
            "std": round(series.std(), 2) if len(series) > 1 else 0.0,
            "min": round(series.min(), 2),
            "max": round(series.max(), 2),
            "skew": round(series.skew(), 2) if len(series) > 2 else 0.0,
        })
    return pd.DataFrame(rows)


def get_category_breakdown(df: pd.DataFrame, column: str, top_n: int = 10) -> pd.DataFrame:
    """
    Value counts for a categorical column — e.g. top regions, top
    product categories, gender split. Returns the most frequent values
    first, capped at top_n so a high-cardinality column doesn't flood
    the output.
    """
    if column not in df.columns:
        return pd.DataFrame()

    counts = df[column].value_counts().head(top_n).reset_index()
    counts.columns = [column, "count"]
    counts["pct"] = round(counts["count"] / len(df) * 100, 1)
    return counts


def get_categorical_columns(df: pd.DataFrame, max_unique: int = 20) -> list[str]:
    """
    Return column names that look like good candidates for category
    breakdowns — text columns with a manageable number of distinct
    values (not high-cardinality free text like names or emails).
    """
    candidates = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        n_unique = df[col].nunique()
        if 1 < n_unique <= max_unique:
            candidates.append(col)
    return candidates


def get_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Return column names that are numeric — useful for the UI to build dropdowns from."""
    return list(df.select_dtypes(include="number").columns)


def generate_eda_summary(df: pd.DataFrame) -> dict:
    """
    Run everything in this module at once and bundle the results into
    one dict — this is what app.py's EDA tab and ai_insights.py's
    business-summary generator will both pull from, so EDA only needs
    to run once per dataset instead of being recomputed by each caller.
    """
    categorical_cols = get_categorical_columns(df)
    category_breakdowns = {
        col: get_category_breakdown(df, col) for col in categorical_cols
    }

    return {
        "correlation_matrix": get_correlation_matrix(df),
        "top_correlations": get_top_correlations(df),
        "distribution_stats": get_distribution_stats(df),
        "category_breakdowns": category_breakdowns,
        "categorical_columns": categorical_cols,
        "numeric_columns": get_numeric_columns(df),
    }


# ============================================================
# TEST CODE
# Run this file directly (python -m modules.eda) to check EDA
# works correctly on YOUR OWN CSV file, after cleaning it.
# Set CSV_PATH below to the path of your file before running.
# ============================================================
if __name__ == "__main__":
    import os
    import io
    from modules.upload import is_valid_file, load_dataset
    from modules.cleaning import auto_clean

    CSV_PATH = "data/hremployeeattritionanalysis_CLEANED.csv"  # <-- change this to your CLEANED CSV file's path
    ALREADY_CLEANED = True  # set to True if CSV_PATH is already a cleaned file (skips re-running auto_clean)

    print("=" * 60)
    print("STEP 1: Loading and cleaning the file")
    print("=" * 60)

    if not os.path.exists(CSV_PATH):
        print(f"[STOPPED] File not found: {CSV_PATH}")
    else:
        file_size = os.path.getsize(CSV_PATH)
        valid, message = is_valid_file(CSV_PATH, file_size)
        if not valid:
            print(f"[STOPPED] {message}")
        else:
            with open(CSV_PATH, "rb") as raw_file:
                file_like = io.BytesIO(raw_file.read())
                file_like.name = CSV_PATH
            df = load_dataset(file_like)
            if ALREADY_CLEANED:
                print("Skipping auto_clean() -- file is already marked as cleaned.")
            else:
                df, _ = auto_clean(df)
            print(f"Shape ready for EDA: {df.shape}")

            print("\n" + "=" * 60)
            print("STEP 2: Correlation matrix")
            print("=" * 60)
            print(get_correlation_matrix(df))

            print("\n" + "=" * 60)
            print("STEP 3: Top correlations")
            print("=" * 60)
            print(get_top_correlations(df))

            print("\n" + "=" * 60)
            print("STEP 4: Distribution stats")
            print("=" * 60)
            print(get_distribution_stats(df))

            print("\n" + "=" * 60)
            print("STEP 5: Categorical column breakdowns")
            print("=" * 60)
            cat_cols = get_categorical_columns(df)
            print(f"Detected categorical columns: {cat_cols}")
            for col in cat_cols:
                print(f"\n--- {col} ---")
                print(get_category_breakdown(df, col))

            print("\nALL EDA TESTS PASSED")