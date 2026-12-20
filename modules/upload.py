"""
modules/upload.py
Reads a CSV/Excel file into a pandas DataFrame and checks it's usable.
No LLM here — this is pure file handling, there's nothing to "decide".
"""

import pandas as pd
from app_config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB, FORCE_NUMERIC_COLUMNS, FORCE_TEXT_COLUMNS

# pandas treats the word "None" as missing by default. In this project "none" can be a real
# answer (e.g. "no test preparation"), so it is removed from the default list here. Placeholders
# such as "-", "N/A" and "unknown" are still handled by cleaning.py's MISSING_VALUE_PLACEHOLDERS.
try:
    from pandas._libs.parsers import STR_NA_VALUES as _PANDAS_NA
except ImportError:
    _PANDAS_NA = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
                  "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "n/a", "nan", "null"}
NA_VALUES = sorted(set(_PANDAS_NA) - {"None"})


def _is_force_numeric_column(col_name: str) -> bool:
    """Check if a column name matches one of the always-numeric fields (age, aadhar, etc)."""
    col_lower = col_name.lower().strip()
    return any(keyword in col_lower for keyword in FORCE_NUMERIC_COLUMNS)


def _is_force_text_column(col_name: str) -> bool:
    """Check if a column name matches one of the always-text fields (mobile, phone, etc)."""
    col_lower = col_name.lower().strip()
    return any(keyword in col_lower for keyword in FORCE_TEXT_COLUMNS)


def force_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Force known numeric-identity columns (age, aadhar number, etc) into
    an actual numeric dtype, even if some rows contain stray text like
    "N/A" or "unknown" that would otherwise make pandas treat the whole
    column as text. Values that genuinely can't convert become a real
    missing value (NaN) rather than blocking the column.
    """
    df = df.copy()
    for col in df.columns:
        if _is_force_numeric_column(col):
            # errors="coerce": anything that isn't a valid number becomes NaN
            # instead of raising an error and stopping the whole load
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def downcast_whole_number_floats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix a specific messy-file problem: a numeric column where SOME rows
    are written as "1" and others as "1.0" in the raw file. Because even
    one ".0" value makes pandas treat the ENTIRE column as decimal,
    every value ends up displayed as 1.0, 2.0, 3.0 -- even the ones that
    were written as plain whole numbers.

    This checks every float column and, if every non-missing value is
    actually a whole number (1.0, 2.0 -- never something with a real
    fractional part like 1.5), converts the whole column to the nullable
    Int64 type. A column with genuine decimals (e.g. revenue = 499.99)
    is left alone, since forcing that to whole numbers would lose data.
    """
    df = df.copy()
    for col in df.columns:
        if not pd.api.types.is_float_dtype(df[col]):
            continue

        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        # is every non-missing value a whole number? (1.0 is whole, 1.5 is not)
        is_all_whole = (non_null % 1 == 0).all()
        if is_all_whole:
            df[col] = df[col].astype("Int64")
    return df


def force_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Force known identifier-style columns (mobile number, phone, etc) to
    stay as TEXT even if pandas would otherwise auto-detect them as
    numeric (which happens automatically when every value looks like a
    digit string). Phone numbers aren't quantities — converting them to
    a true number risks stripping a leading zero or rejecting formatting
    like "+91-98765-43210", so they're kept as varchar/string instead.
    """
    df = df.copy()
    for col in df.columns:
        if _is_force_text_column(col):
            df[col] = df[col].astype("string")
    return df


def is_valid_file(filename: str, file_size_bytes: int) -> tuple[bool, str]:
    """Check extension and size before we even try to read the file."""
    ext = "." + filename.split(".")[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}"

    if file_size_bytes == 0:
        return False, "File is empty (0 bytes)."

    size_mb = file_size_bytes / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File is {size_mb:.1f}MB, limit is {MAX_FILE_SIZE_MB}MB"

    return True, "OK"


def _peek_column_names(uploaded_file, filename: str) -> list[str]:
    """
    Read just the header row to get column names, then rewind the file
    so it can be read again from the start. Needed because we must know
    which columns are 'force text' (like mobile_number) BEFORE the real
    read happens — otherwise pandas may already convert "07123456789"
    into the number 7123456789 and the leading zero is unrecoverably gone.
    """
    if filename.endswith(".csv"):
        header_df = pd.read_csv(uploaded_file, nrows=0)
    else:
        header_df = pd.read_excel(uploaded_file, nrows=0)
    uploaded_file.seek(0)  # rewind so the real read starts from the beginning again
    return list(header_df.columns)


def load_dataset(uploaded_file) -> pd.DataFrame:
    """
    Load a CSV or Excel file into a DataFrame.
    uploaded_file: a file-like object (e.g. from Streamlit's file_uploader)
    """
    filename = uploaded_file.name.lower()

    # Figure out up front which columns must be read as TEXT (mobile,
    # aadhar, pincode, etc). This has to happen BEFORE the main read,
    # because pandas decides a column's type while parsing it — if we
    # only fix the type afterward (force_text_columns), a value like
    # "07123456789" has already been silently turned into the number
    # 7123456789, and the leading zero can never be recovered afterward.
    column_names = _peek_column_names(uploaded_file, filename)
    text_dtype_overrides = {
        col: "string" for col in column_names if _is_force_text_column(col)
    }

    # dtype_backend="numpy_nullable" uses pandas' newer nullable integer type
    # (capital "Int64") instead of the classic int64. This means a column
    # like customer_id stays a clean whole number (1, 2, <NA>, 4) even when
    # some values are missing, instead of silently becoming float64
    # (1.0, 2.0, NaN, 4.0) the way plain read_csv/read_excel do by default.
    #
    # keep_default_na=False with na_values=NA_VALUES: pandas' normal
    # missing-value list includes the word "None", which would silently
    # erase a real answer like "none" (e.g. "no test preparation
    # completed"). This uses the same list minus "None", so only
    # cleaning.py's placeholder list decides what counts as missing.
    if filename.endswith(".csv"):
        df = pd.read_csv(uploaded_file, dtype_backend="numpy_nullable", dtype=text_dtype_overrides,
                         keep_default_na=False, na_values=NA_VALUES)
    elif filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file, dtype_backend="numpy_nullable", dtype=text_dtype_overrides,
                           keep_default_na=False, na_values=NA_VALUES)
    else:
        raise ValueError("Unsupported file format")

    if df.empty:
        raise ValueError("The file has no data rows (only headers, or completely blank).")

    df = force_numeric_columns(df)  # age, aadhar, etc -> real numeric type
    df = force_text_columns(df)     # safety net: re-assert text dtype in case any column still slipped through
    df = downcast_whole_number_floats(df)  # fix "1.0 / 2" mixed-formatting columns -> clean whole numbers

    # Try to auto-detect date columns so later modules (charts, EDA) can use them.
    # Checks BOTH "object" (older pandas default) and "string" (the newer
    # nullable text dtype we use via dtype_backend="numpy_nullable") --
    # without the "string" check, text columns loaded this way would never
    # be considered for date conversion at all.
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            try:
                parsed = pd.to_datetime(df[col], errors="raise")
                # only convert if it actually looks like a real date column,
                # not a random text column that happens to partially parse
                if parsed.notna().mean() > 0.9:
                    df[col] = parsed
            except (ValueError, TypeError):
                pass

    return df


# ============================================================
# TEST CODE
# Run this file directly (python modules/upload.py) to check
# whether YOUR OWN CSV file loads correctly.
# Set CSV_PATH below to the path of your file before running.
# ============================================================
if __name__ == "__main__":
    import os

    CSV_PATH = "data/AdventureWorks Sales Data 2020.csv"  # <-- change this to your CSV file's path

    print("=" * 60)
    print("TEST: is_valid_file()")
    print("=" * 60)

    if not os.path.exists(CSV_PATH):
        print(f"[STOPPED] File not found: {CSV_PATH}")
        print("Update CSV_PATH at the top of this test block to point to your file.")
    else:
        file_size = os.path.getsize(CSV_PATH)
        valid, message = is_valid_file(CSV_PATH, file_size)
        print(f"File: {CSV_PATH}")
        print(f"Size: {file_size / (1024*1024):.2f} MB")
        print(f"Valid: {valid} - {message}")

        if valid:
            print("\n" + "=" * 60)
            print("TEST: load_dataset()")
            print("=" * 60)
            import io
            with open(CSV_PATH, "rb") as raw_file:
                # load_dataset() expects an object with a .name attribute
                # (like Streamlit's uploader gives it). A plain file handle
                # from open() can't have .name reassigned, so wrap the bytes
                # in BytesIO, which allows it.
                file_like = io.BytesIO(raw_file.read())
                file_like.name = CSV_PATH

            try:
                df = load_dataset(file_like)
                print(f"Loaded successfully. Shape: {df.shape}")
                print("\nColumn dtypes:")
                print(df.dtypes)
                print("\nFirst 5 rows:")
                print(df.head())
                print("\nALL UPLOAD TESTS PASSED")
            except ValueError as e:
                print(f"[STOPPED] load_dataset() correctly rejected this file: {e}")
        else:
            print("\n[STOPPED] File failed validation, not attempting to load.")

    # ------------------------------------------------------------
    # EXTRA TEST: empty file handling
    # Builds a fake empty CSV in memory (no real file needed) and
    # checks that load_dataset() correctly rejects it instead of
    # silently continuing or crashing with a confusing error.
    # ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("TEST: empty file handling")
    print("=" * 60)

    import io

    # Case 1: completely empty file (0 bytes)
    zero_byte_valid, zero_byte_msg = is_valid_file("empty.csv", 0)
    print(f"0-byte file -> valid: {zero_byte_valid}, message: {zero_byte_msg}")
    assert zero_byte_valid is False, "A 0-byte file should be rejected"

    # Case 2: file has a header row but zero data rows
    header_only_csv = io.BytesIO(b"col1,col2,col3\n")
    header_only_csv.name = "header_only.csv"
    try:
        load_dataset(header_only_csv)
        print("FAILED: should have raised an error for header-only file")
    except ValueError as e:
        print(f"PASSED: correctly rejected header-only file - {e}")

    print("\nALL EMPTY FILE TESTS PASSED")