"""
modules/profiling.py
Answers: "what does this dataset look like?"
Row/column counts, missing values, data types, basic stats per column.
No LLM here — this is counting and math, not judgment.
"""

import pandas as pd


def get_basic_info(df: pd.DataFrame) -> dict:
    """High-level shape of the dataset."""
    return {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
    }


def get_column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per column: type, missing %, unique count, and a sample value.
    This table is the main thing you'd show the user, and it's also what
    gets fed to the LLM later (in cleaning.py / ai_insights.py) as context.
    """
    rows = []
    for col in df.columns:
        series = df[col]
        rows.append({
            "column": col,
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_pct": round(series.isna().mean() * 100, 1),
            "unique_values": int(series.nunique()),
            "sample_value": _first_non_null(series),
        })
    return pd.DataFrame(rows)


def _first_non_null(series: pd.Series):
    non_null = series.dropna()
    return non_null.iloc[0] if len(non_null) > 0 else None


def get_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Standard describe() stats (mean, std, min, max, etc) for numeric columns only."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return pd.DataFrame()
    return numeric_df.describe().T.round(2)


def profile_to_text(df: pd.DataFrame) -> str:
    """
    Compress the profile into a short text block.
    This is used later when we need to hand the dataset's 'shape' to the LLM
    as context (e.g. in cleaning.py or chat.py) without sending the whole file.
    """
    info = get_basic_info(df)
    col_profile = get_column_profile(df)

    lines = [f"Rows: {info['n_rows']}, Columns: {info['n_columns']}"]
    for _, row in col_profile.iterrows():
        lines.append(
            f"- {row['column']} ({row['dtype']}): "
            f"{row['missing_pct']}% missing, {row['unique_values']} unique values"
        )
    return "\n".join(lines)


# ============================================================
# TEST CODE
# Run this file directly (python modules/profiling.py) to check
# every function in this module works, using a small fake dataset.
# No CSV, no API key, no other modules needed — fully self-contained.
# ============================================================
if __name__ == "__main__":
    import numpy as np

    # ---- build a tiny fake dataset with some missing values on purpose ----
    test_df = pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5, 6],
        "name": ["Alice", "Bob", "Charlie", None, "Eve", "Frank"],
        "age": [25, np.nan, 31, 45, 29, np.nan],
        "signup_date": pd.to_datetime(
            ["2024-01-01", "2024-01-05", None, "2024-02-10", "2024-02-15", "2024-03-01"]
        ),
        "region": ["North", "South", "North", "East", "East", "South"],
    })

    print("=" * 60)
    print("TEST: get_basic_info()")
    print("=" * 60)
    basic_info = get_basic_info(test_df)
    print(basic_info)
    assert basic_info["n_rows"] == 6, "Expected 6 rows"
    assert basic_info["n_columns"] == 5, "Expected 5 columns"
    print("PASSED\n")

    print("=" * 60)
    print("TEST: get_column_profile()")
    print("=" * 60)
    col_profile = get_column_profile(test_df)
    print(col_profile)
    # 'age' should show 2 missing values (we set 2 as np.nan above)
    age_missing = col_profile.loc[col_profile["column"] == "age", "missing_count"].iloc[0]
    assert age_missing == 2, f"Expected 2 missing in 'age', got {age_missing}"
    print("PASSED\n")

    print("=" * 60)
    print("TEST: get_numeric_summary()")
    print("=" * 60)
    numeric_summary = get_numeric_summary(test_df)
    print(numeric_summary)
    assert "age" in numeric_summary.index, "Expected 'age' in numeric summary"
    print("PASSED\n")

    print("=" * 60)
    print("TEST: profile_to_text()")
    print("=" * 60)
    text_summary = profile_to_text(test_df)
    print(text_summary)
    assert "Rows: 6" in text_summary, "Expected row count in text summary"
    print("PASSED\n")

    print("=" * 60)
    print("TEST: get_numeric_summary() with no numeric columns")
    print("=" * 60)
    no_numeric_df = pd.DataFrame({"name": ["A", "B"], "region": ["X", "Y"]})
    empty_result = get_numeric_summary(no_numeric_df)
    assert empty_result.empty, "Expected empty DataFrame when no numeric columns exist"
    print("Returned empty DataFrame as expected. PASSED\n")

    print("ALL PROFILING TESTS PASSED")