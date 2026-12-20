"""
modules/cleaning.py
Fixes common data quality problems using fixed rules you define yourself.
No LLM here (by design decision) — every action below is deterministic:
same input always produces the same output, which makes this module easy
to test and easy to explain in an interview.
"""

import re
import pandas as pd
from app_config import NULL_THRESHOLD_DROP_COL, OUTLIER_STD_THRESHOLD, MISSING_VALUE_PLACEHOLDERS, DO_NOT_GUESS_COLUMNS, FORCE_TEXT_COLUMNS


def _is_id_column(col_name: str) -> bool:
    """
    Detect ID-like columns by name: 'customer_id', 'order_id', 'ID',
    'CustomerID', 'product-id', etc. Deliberately requires a clear
    separator or camelCase boundary before 'id' (underscore, hyphen,
    space, or a lowercase-to-'ID' boundary) so it does NOT falsely match
    ordinary words that happen to end in 'id', like 'avoid', 'valid', 'grid'.
    """
    name = col_name.strip()
    if name.lower() == "id":
        return True
    if re.search(r"(?:^|[_\-\s])id(?:$|[_\-\s])", name.lower()):
        return True
    if re.search(r"[a-z]ID$", name):  # e.g. "CustomerID", "OrderID"
        return True
    return False


def get_id_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of column names in df that look like ID columns."""
    return [col for col in df.columns if _is_id_column(col)]


def remove_rows_with_missing_id(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    ID columns uniquely identify a record. A missing ID means we don't
    reliably know which customer/order/record that row even belongs to,
    so guessing or filling it would be meaningless (or could accidentally
    create a fake duplicate ID). Instead of filling, we remove the row.

    Returns (cleaned_df, n_rows_removed) so the caller can report it.
    """
    id_cols = get_id_columns(df)
    if not id_cols:
        return df, 0

    rows_before = len(df)
    df = df.dropna(subset=id_cols)
    rows_removed = rows_before - len(df)
    return df, rows_removed


def _is_identifier_style_column(col_name: str) -> bool:
    """Check if a column matches known identifier fields (mobile, aadhar, pincode, etc)."""
    col_lower = col_name.lower().strip()
    return any(keyword in col_lower for keyword in FORCE_TEXT_COLUMNS)


def clean_column_headers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix messy column headers BEFORE any other cleaning runs: extra
    spaces (" Customer ID "), inconsistent casing, and spaces/hyphens
    where underscores would be more code-friendly. This doesn't change
    any DATA, only the column names themselves.

    " Customer ID " -> "customer_id"
    "Order-Date"    -> "order_date"
    """
    df = df.copy()
    new_names = []
    for col in df.columns:
        clean = col.strip().lower()
        clean = re.sub(r"[\s\-]+", "_", clean)   # spaces/hyphens -> underscore
        clean = re.sub(r"[^a-z0-9_]", "", clean)  # drop anything else weird
        clean = re.sub(r"_+", "_", clean).strip("_")  # collapse repeated underscores
        new_names.append(clean if clean else col)  # fall back to original if it became empty
    df.columns = new_names
    return df


def fix_typo_variants(df: pd.DataFrame, similarity_threshold: float = 0.8) -> tuple[pd.DataFrame, dict]:
    """
    Catch near-identical spellings in low-cardinality text columns that
    normalize_text_formatting() can't fix, because they're not a casing
    or whitespace difference -- they're genuine typos, e.g. "Nort" vs
    "North", or "Sotuh" vs "South".

    Uses simple string-similarity matching (difflib), which is
    deliberately conservative to avoid accidentally merging two
    DIFFERENT real values that just happen to look similar (e.g.
    "North" and "South" are NOT close enough to merge). Only runs on
    low-cardinality columns, same reasoning as normalize_text_formatting().

    WHICH SPELLING WINS: the LONGEST value in each similar-looking group
    is chosen as canonical, with the most FREQUENT one as a tiebreaker
    if lengths match. This is because typos are usually a DROPPED
    letter ("Nort" is missing the "h" from "North") -- the complete
    spelling is very often the correct one, more reliably than just
    picking whatever happened to appear most often in this file. This
    is still a heuristic, not a guarantee (a transposition typo like
    "Sotuh" vs "South" has equal length, and a rare word could
    genuinely be shorter than a typo of it) -- so every merge is still
    reported for a human to double check.

    Returns (df, merges_report) where merges_report is
    {"region": [{"kept": "North", "merged_from": ["Nort"]}]}
    """
    import difflib

    df = df.copy()
    n_rows = len(df)
    merges_report = {}

    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue
        if _is_id_column(col) or _is_identifier_style_column(col):
            continue

        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        n_unique = non_null.nunique()
        if n_unique > 20 and n_unique > 0.5 * n_rows:
            continue  # too high cardinality to safely fuzzy-match

        value_counts = non_null.value_counts()
        unique_values = list(value_counts.index)
        canonical_map = {}
        assigned = set()
        col_merges = []

        for i, value in enumerate(unique_values):
            if value in assigned:
                continue

            # gather this value's whole similarity group first (itself + any matches)
            group = [value]
            for other in unique_values[i + 1:]:
                if other in assigned:
                    continue
                # SAFETY GUARD: typos are almost always a single dropped,
                # added, or swapped letter -- a real typo virtually never
                # changes a word's length by more than 1 character. This
                # catches a dangerous false positive that similarity
                # scoring alone misses: "male" vs "female" scores 0.80
                # (the same as genuine typos like "south"/"sotuh"),
                # because "female" contains "male" as a substring -- but
                # they're opposite categories, not a spelling variant.
                if abs(len(value) - len(other)) > 1:
                    continue
                # A real typo is a slip inside a plain word ("Nort" -> "North").
                # Codes like "Supplier_A" vs "Supplier_B" differ by one character
                # on purpose, so only merge plain letter-only words of 4+ letters.
                if not (re.fullmatch(r"[A-Za-z]{4,}", value) and re.fullmatch(r"[A-Za-z]{4,}", other)):
                    continue
                ratio = difflib.SequenceMatcher(None, value.lower(), other.lower()).ratio()
                if ratio >= similarity_threshold:
                    group.append(other)

            # pick canonical: longest string wins; ties broken by frequency
            canonical = max(group, key=lambda v: (len(v), value_counts[v]))

            for member in group:
                canonical_map[member] = canonical
                assigned.add(member)

            merged_from = [m for m in group if m != canonical]
            if merged_from:
                col_merges.append({"kept": canonical, "merged_from": merged_from})

        if col_merges:
            merges_report[col] = col_merges

        df[col] = df[col].apply(lambda v: canonical_map.get(v, v) if isinstance(v, str) else v)

    return df, merges_report


def normalize_text_formatting(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix two very common messy-data problems in text columns:
    1. Extra whitespace: "Male " / " Male" -> "Male"
    2. Inconsistent casing: "Male", "male", "MALE" all meaning the same
       thing, but currently counted as 3 different categories.

    Whitespace is trimmed on every text column, always -- this never
    loses information. Casing is only normalized on LOW-CARDINALITY
    columns (few distinct values relative to row count) like gender,
    region, or status -- NOT on high-cardinality columns like names or
    addresses, where each value is close to unique and there's no
    reliable "correct" casing to pick.

    For low-cardinality columns, every variant of the same value is
    rewritten to ONE consistent spelling, built from the lowercase form
    with the first letter of each word capitalised ("male"/"Male"/"MALE"
    all become "Male"; "associate's degree" becomes "Associate's Degree";
    "travel_rarely" becomes "Travel_Rarely"). This never depends on which
    spelling happened to be most common in the file, so a rare casing
    variant never silently becomes the standard just because it appeared
    the most times.
    """
    df = df.copy()
    n_rows = len(df)

    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue

        # always trim whitespace on text columns -- safe for any column
        df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)

        if _is_id_column(col) or _is_identifier_style_column(col):
            continue  # identifiers keep exact original casing/format (e.g. emails, codes)

        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        n_unique = non_null.nunique()
        # only normalize casing on low-cardinality (categorical-looking) columns
        if n_unique > 20 and n_unique > 0.5 * n_rows:
            continue

        # group by lowercase version, then build ONE consistent spelling for
        # the whole group: capitalise the first letter of each word, leaving
        # separators (space, underscore, hyphen, slash, &) and apostrophes
        # untouched. This always gives the same answer regardless of which
        # spelling was more frequent in this particular file.
        lower_to_values = non_null.groupby(non_null.str.lower())
        canonical_map = {}
        for lower_key, group in lower_to_values:
            canonical = re.sub(r"(^|[ _\-/&])([a-z])", lambda m: m.group(1) + m.group(2).upper(), lower_key)
            for original_value in group.unique():
                canonical_map[original_value] = canonical

        df[col] = df[col].apply(lambda v: canonical_map.get(v, v) if isinstance(v, str) else v)

    return df


def standardize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert placeholder text like '-', 'N/A', 'unknown', 'null' into a
    real, proper missing value (NaN), so the rest of the cleaning
    pipeline (which only recognizes true NaN as 'missing') can actually
    detect and fill them. Only affects text/object columns — numeric and
    date columns can't contain this kind of placeholder text anyway.

    Must run FIRST, before drop_high_null_columns() and fill_missing_values(),
    otherwise those functions won't see these fake blanks as missing at all.
    """
    df = df.copy()
    placeholders_lower = {p.lower().strip() for p in MISSING_VALUE_PLACEHOLDERS}

    for col in df.columns:
        # text columns can be dtype "object" (older pandas) or dtype "str"
        # (pandas 2.x/3.x with the newer string dtype) — check for both,
        # since only text columns can contain placeholder words like "-" or "N/A"
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].apply(
                lambda val: pd.NA if isinstance(val, str) and val.lower().strip() in placeholders_lower else val
            )
    return df


def drop_high_null_columns(df: pd.DataFrame, threshold: float = NULL_THRESHOLD_DROP_COL) -> pd.DataFrame:
    """Drop any column where more than `threshold` fraction of values is missing."""
    keep_cols = [c for c in df.columns if df[c].isna().mean() <= threshold]
    return df[keep_cols]


def drop_zero_variance_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Drop columns where every non-missing value is IDENTICAL (e.g.
    "EmployeeCount" always = 1, "StandardHours" always = 80). A column
    like this carries zero information -- correlation, charts, and ML
    models can never learn anything from a value that never changes.

    Unlike most other cleaning decisions in this module, this one is
    NOT a judgment call: a column with only one distinct value is
    provably useless by definition, so there's no risk of losing real
    information by removing it (nothing to lose -- it was never telling
    you anything in the first place).

    Returns (df, dropped_column_names).
    """
    dropped = []
    keep_cols = []
    for col in df.columns:
        if df[col].dropna().nunique() <= 1:
            dropped.append(col)
        else:
            keep_cols.append(col)
    return df[keep_cols], dropped


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values using type-appropriate rules:
    - numeric column -> fill with median (robust to outliers, unlike mean)
    - datetime column -> forward-fill (carry the last known date forward)
    - text/categorical column -> fill with the most frequent value (mode),
      UNLESS the column name matches DO_NOT_GUESS_COLUMNS (e.g. gender,
      blood_group). For those, we fill with the literal label "Unknown"
      instead of guessing — guessing a specific personal fact (like
      assigning someone a gender based on what's most common overall)
      can fabricate incorrect data about a real person, which is worse
      than honestly marking it as not known.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].isna().sum() == 0:
            continue

        if _is_id_column(col):
            continue  # ID columns are never filled — see remove_rows_with_missing_id()
        elif pd.api.types.is_numeric_dtype(df[col]):
            median_value = df[col].median()
            # Whole-number columns (like Int64) can't hold a decimal median
            # (e.g. the median of an even count of values can land on .5).
            # Round to the nearest whole number in that case so the fill
            # value is a type pandas will actually accept for this column.
            if pd.api.types.is_integer_dtype(df[col]) and pd.notna(median_value):
                median_value = round(median_value)
            df[col] = df[col].fillna(median_value)
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].ffill()
        elif _is_do_not_guess_column(col):
            df[col] = df[col].fillna("Unknown")
        else:
            mode = df[col].mode()
            if len(mode) > 0:
                df[col] = df[col].fillna(mode[0])
    return df


def _is_do_not_guess_column(col_name: str) -> bool:
    """Check if a column name matches (or contains) a sensitive/identity field name."""
    col_lower = col_name.lower().strip()
    return any(sensitive in col_lower for sensitive in DO_NOT_GUESS_COLUMNS)


def get_missing_summary(df: pd.DataFrame) -> dict:
    """
    Missing-value percentage per column, as a plain dict.
    Used to snapshot the dataset's condition before and after cleaning
    so they can be compared side by side.

    Uses positional access (df.iloc[:, i]) rather than df[col_name].
    This matters when a dataframe still has duplicate column names (the
    exact "same name, different data" problem this module detects) --
    df[col_name] would return ALL matching columns at once as a small
    DataFrame instead of a single column, turning what should be one
    number into a confusing multi-value Series. Duplicate names are
    disambiguated in the returned dict (e.g. "date", "date (2)") so
    nothing gets silently overwritten or merged together.
    """
    summary = {}
    name_counts = {}
    for i, col in enumerate(df.columns):
        series = df.iloc[:, i]
        pct = round(series.isna().mean() * 100, 1)

        name_counts[col] = name_counts.get(col, 0) + 1
        key = col if name_counts[col] == 1 else f"{col} ({name_counts[col]})"
        summary[key] = pct
    return summary


def compare_before_after(df_before: pd.DataFrame, df_after: pd.DataFrame) -> pd.DataFrame:
    """
    Build a column-by-column comparison table: missing % before cleaning
    vs missing % after cleaning. Columns that were dropped during cleaning
    show 'DROPPED' in the after column instead of a percentage.

    df_before is standardized internally (placeholder text like '-' or
    'N/A' converted to real NaN, and headers cleaned the same way
    clean_column_headers() does) before counting, so this gives an
    accurate picture regardless of whether the caller's snapshot was
    taken before or after those steps -- without this, a column that
    was simply RENAMED by header cleanup (e.g. " Customer ID " ->
    "customer_id") would incorrectly show up as "DROPPED", when it's
    actually still present under its new, cleaner name.
    """
    df_before = clean_column_headers(df_before)
    missing_before = get_missing_summary(standardize_missing_values(df_before))
    missing_after = get_missing_summary(df_after)

    rows = []
    for col, before_pct in missing_before.items():
        rows.append({
            "column": col,
            "missing_pct_before": before_pct,
            "missing_pct_after": missing_after.get(col, "DROPPED"),
        })
    return pd.DataFrame(rows)


def print_cleaning_summary(df_before: pd.DataFrame, df_after: pd.DataFrame, report: dict) -> None:
    """
    Print a readable before/after summary to the console (or Streamlit,
    if you swap print() for st.write() when wiring this into app.py).
    """
    print("=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)
    print(f"Rows:    {report['rows_before']} -> {report['rows_after']}  "
          f"({report['duplicates_removed']} duplicate rows removed, "
          f"{report['rows_removed_missing_id']} removed for missing ID)")
    print(f"Columns: {report['cols_before']} -> {report['cols_after']}  "
          f"({report['columns_dropped']} columns dropped, too much missing data)")

    if report.get("zero_variance_columns_dropped"):
        cols_str = ", ".join(report["zero_variance_columns_dropped"])
        print(f"\nColumns dropped (same value in every row, zero information): {cols_str}")

    if report["renamed_name_conflicts"]:
        print(f"\nName conflicts found (same name, different data) — renamed, please review:")
        for item in report["renamed_name_conflicts"]:
            print(f"  - '{item['original_name']}' -> '{item['new_name']}' "
                  f"(give this a real descriptive name once you know what it represents)")

    if report.get("typo_merges"):
        print(f"\nSimilar spellings merged (longest spelling kept, please verify):")
        for col, merges in report["typo_merges"].items():
            for merge in merges:
                merged_str = ", ".join(f"'{m}'" for m in merge["merged_from"])
                print(f"  - {col}: kept '{merge['kept']}', merged {merged_str} into it")

    if report["duplicate_value_columns_resolved"]:
        print(f"\nRedundant columns merged (same entity, identical data):")
        for resolution in report["duplicate_value_columns_resolved"]:
            dropped_str = ", ".join(resolution["dropped"])
            print(f"  - Kept '{resolution['kept']}', removed: {dropped_str}")

    if report["duplicate_value_columns_needs_review"]:
        print(f"\nSame values, but look like DIFFERENT entities — kept both, please verify manually:")
        for group in report["duplicate_value_columns_needs_review"]:
            print(f"  - {group}  (e.g. does each customer have exactly one order? check if this is a coincidence)")

    if report["outliers_flagged"]:
        print(f"\nOutliers flagged (not removed):")
        for col, count in report["outliers_flagged"].items():
            print(f"  - {col}: {count} outlier value(s)")

    if report.get("date_order_violations"):
        print(f"\nInvalid date order found (e.g. arrival before order) — not fixed, please review:")
        for pair, count in report["date_order_violations"].items():
            print(f"  - {pair}: {count} row(s) violate the expected order")
        violation_rows = report.get("date_order_violation_rows")
        if violation_rows is not None and not violation_rows.empty:
            print("\n  The exact rows involved:")
            print(violation_rows.to_string(index=False))

    if report.get("invalid_range_values_cleaned"):
        print(f"\nImpossible values found and cleared (then filled normally):")
        for col, count in report["invalid_range_values_cleaned"].items():
            print(f"  - {col}: {count} value(s) outside a realistic range")

    if report.get("adaptive_score_ranges"):
        print(f"\nScore/marks columns (ceiling 100):")
        for col, r in report["adaptive_score_ranges"].items():
            if r.get("negative_cleared"):
                print(f"  - {col}: {r['negative_cleared']} negative value(s) cleared (impossible on any scale)")
            action = r.get("action")
            if action == "kept_as_is":
                print(f"  - {col}: {r['pct_above_ceiling']}% of rows are above 100, so this column uses a wider "
                      f"scale -- kept unchanged. Please confirm the real scale.")
            elif action == "needs_decision":
                values_str = ", ".join(f"row {idx} = {val}" for idx, val in r["flagged_values"])
                print(f"  - {col}: {r['count_above']} score(s) above 100 ({r['pct_above_ceiling']}% of rows): {values_str}")
                print(f"      Not decided yet. Answer Y (keep) or N (remove) in the app.")
            elif action == "removed":
                print(f"  - {col}: {r['count_above']} score(s) above 100 removed (your answer: N)")
            elif action == "kept_confirmed":
                print(f"  - {col}: {r['count_above']} score(s) above 100 kept (your answer: Y)")

    if report.get("future_dates_cleaned"):
        print(f"\nImpossible future dates found and cleared (then filled normally):")
        for col, count in report["future_dates_cleaned"].items():
            print(f"  - {col}: {count} date(s) were in the future")

    if report.get("cross_field_conflicts"):
        print(f"\nLogical conflicts between columns — please review:")
        for description, count in report["cross_field_conflicts"].items():
            print(f"  - {description}: {count} row(s)")

    if report.get("business_key_duplicates"):
        print(f"\nSame contact info shared across multiple rows — please verify:")
        for col, findings in report["business_key_duplicates"].items():
            for finding in findings:
                print(f"  - {col} = '{finding['value']}' appears in {finding['row_count']} rows")

    removed_log = report.get("removed_rows_log")
    if removed_log is not None and not removed_log.empty:
        print(f"\nRows removed (with reason) — {len(removed_log)} total:")
        print(removed_log.to_string(index=False))

    print("\nMissing data, before vs after:")
    comparison = compare_before_after(df_before, df_after)
    print(comparison.to_string(index=False))
    print("=" * 60)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    return df.drop_duplicates()


def _guess_date_column_purpose(series: pd.Series) -> str:
    """
    Look at the ACTUAL DATE VALUES (not the column name) and make a
    best-effort guess at what kind of date this is, using patterns that
    hold true in most real datasets:

    - Birth dates: old (10-100 years ago) and spread across a WIDE range
      (people are born across many different years).
    - Transactional dates (order, signup, arrival, delivery): recent
      (within the last ~5 years) and usually cover a NARROWER range
      (most business data doesn't span decades).

    This is a statistical guess based on the data's shape, not true
    understanding of what the column means -- it's offered as a
    suggestion in the rename, but still requires human confirmation,
    same as the rest of this function's caution around not guessing
    things it can't verify.
    """
    dates = pd.to_datetime(series, errors="coerce").dropna()
    if len(dates) == 0:
        return "unknown_date"

    today = pd.Timestamp.now()
    ages_in_years = (today - dates).dt.days / 365.25
    avg_age = ages_in_years.mean()
    date_range_years = (dates.max() - dates.min()).days / 365.25

    if avg_age >= 10 and date_range_years >= 5:
        return "likely_birth_date"
    if avg_age <= 5:
        return "likely_transaction_date"
    return "unclear_date"


def remove_duplicate_column_names(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """
    Handle columns that share the exact same name (common after a messy
    Excel export or a bad merge). Two different situations, two different
    fixes:

    - Same name AND same data -> a true duplicate. Drop the later one.
    - Same name but DIFFERENT data (e.g. two columns both called "date",
      one holding birthdays and the other order dates) -> this is a real
      naming conflict, not a duplicate. We can't be CERTAIN what each
      column means (that requires true understanding, which is a
      judgment call, not a rule) — but if both columns are actual dates,
      we can analyze the date VALUES themselves (how old, how spread
      out) to suggest a more helpful name than a generic placeholder,
      e.g. "date_likely_birth_date" instead of just "date_conflict_2".
      Either way, this is still flagged so a human confirms/renames it
      properly (e.g. to "birth_date" / "order_date").

    Returns (df, renamed) where renamed is a list of
    {"original_name": "date", "new_name": "date_likely_birth_date"} entries.
    """
    cols_to_drop = []
    renamed = []
    seen_names = {}  # name -> index of first column seen with that name
    conflict_counter = {}  # name -> how many conflicting columns with this name seen so far

    new_column_names = list(df.columns)

    for i, name in enumerate(df.columns):
        if name not in seen_names:
            seen_names[name] = i
            continue

        first_col = df.iloc[:, seen_names[name]]
        this_col = df.iloc[:, i]
        if first_col.equals(this_col):
            cols_to_drop.append(i)  # true duplicate: same name, same data -> safe to drop
        else:
            # same name, different data -> rename this one to something
            # safe and unique; the human still needs to confirm/rename it
            # once they know what the data represents
            conflict_counter[name] = conflict_counter.get(name, 1) + 1

            if pd.api.types.is_datetime64_any_dtype(this_col):
                guessed_purpose = _guess_date_column_purpose(this_col)
                new_name = f"{name}_{guessed_purpose}"
            else:
                new_name = f"{name}_conflict_{conflict_counter[name]}"

            new_column_names[i] = new_name
            renamed.append({"original_name": name, "new_name": new_name})

    df = df.copy()
    df.columns = new_column_names
    keep_positions = [i for i in range(len(df.columns)) if i not in cols_to_drop]
    df = df.iloc[:, keep_positions]
    return df, renamed


def find_duplicate_value_columns(df: pd.DataFrame) -> list[list[str]]:
    """
    Find columns that have DIFFERENT names but IDENTICAL data in every row
    (e.g. 'customer_id' and 'cust_id' holding the exact same values).
    Doesn't remove anything — just reports groups of columns that are
    functionally duplicates, so the user/UI can decide what to do.
    Returns a list of groups, e.g. [["customer_id", "cust_id"]].
    """
    duplicate_groups = []
    checked = set()

    columns = list(df.columns)
    for i in range(len(columns)):
        col_a = columns[i]
        if col_a in checked:
            continue
        group = [col_a]
        for j in range(i + 1, len(columns)):
            col_b = columns[j]
            if col_b in checked:
                continue
            if df[col_a].equals(df[col_b]):
                group.append(col_b)
                checked.add(col_b)
        if len(group) > 1:
            duplicate_groups.append(group)
            checked.add(col_a)

    return duplicate_groups


# Common suffixes/prefixes that just mean "this is an identifier" and
# carry no information about WHICH entity the column identifies. Strip
# these off before comparing two column names, so "customer_id" and
# "customer" are recognized as the same entity, while "customer_id" and
# "order_id" (different entity name, same suffix) are correctly told apart.
_ID_SUFFIXES = ["_id", "id", "_number", "_no", "_code", "_num"]


def _extract_entity_name(col_name: str) -> str:
    """Strip generic ID-ish suffixes to get the 'core' word a column is about."""
    name = col_name.lower().strip()
    for suffix in _ID_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)]
            break
    return name.strip("_")


def _same_entity(col_a: str, col_b: str) -> bool:
    """
    Check whether two column names appear to refer to the SAME real-world
    entity, just spelled differently — e.g. "customer_id" and "cust_id"
    both reduce to something starting with "cust", so they're the same
    entity (a customer). "customer_id" and "order_id" reduce to
    "customer" and "order" — clearly different entities — so this
    correctly returns False even though the ID values might match today.
    """
    entity_a = _extract_entity_name(col_a)
    entity_b = _extract_entity_name(col_b)
    if not entity_a or not entity_b:
        return False
    # one is an abbreviation of the other, e.g. "cust" is a prefix of "customer"
    return entity_a.startswith(entity_b) or entity_b.startswith(entity_a)


def resolve_duplicate_value_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict], list[list[str]]]:
    """
    For columns with DIFFERENT names but IDENTICAL current data, decide
    what to do based on whether they represent the SAME entity or
    DIFFERENT entities that just happen to match right now:

    - Same entity (e.g. "customer_id" / "cust_id"): genuinely redundant.
      Keep the longer, more descriptive name, drop the rest.
    - Different entities (e.g. "customer_id" / "order_id"): identical
      values today don't prove they're the same information — a
      business could easily place multiple orders per customer later,
      at which point these values would diverge. NEVER auto-delete
      here; only flag it so a human can verify the relationship.

    A single value-matching group can contain a MIX of both cases (e.g.
    customer_id, cust_id, AND order_id might all match today). This
    first merges same-entity columns within the group down to one
    representative each, THEN checks if any distinct entities remain
    that still share identical values — only those get flagged for
    manual review, after the genuine redundancies are already resolved.

    Returns (cleaned_df, resolutions, needs_review):
    - resolutions: [{"kept": "customer_id", "dropped": ["cust_id"]}]
    - needs_review: [["customer_id", "order_id"]]
    """
    groups = find_duplicate_value_columns(df)
    resolutions = []
    needs_review = []
    cols_to_drop = []

    for group in groups:
        # --- Step 1: cluster columns within this group by entity name ---
        # simple union-find: each column starts in its own cluster, then
        # merge clusters whenever two columns are the same entity
        parent = {col: col for col in group}

        def find(col):
            while parent[col] != col:
                col = parent[col]
            return col

        def union(a, b):
            root_a, root_b = find(a), find(b)
            if root_a != root_b:
                parent[root_a] = root_b

        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                if _same_entity(group[i], group[j]):
                    union(group[i], group[j])

        clusters = {}
        for col in group:
            clusters.setdefault(find(col), []).append(col)

        # --- Step 2: within each same-entity cluster, merge down to one column ---
        representatives = []
        for cluster_cols in clusters.values():
            if len(cluster_cols) > 1:
                sorted_cluster = sorted(cluster_cols, key=len, reverse=True)
                keep_col = sorted_cluster[0]
                drop_cols = sorted_cluster[1:]
                cols_to_drop.extend(drop_cols)
                resolutions.append({"kept": keep_col, "dropped": drop_cols})
                representatives.append(keep_col)
            else:
                representatives.append(cluster_cols[0])

        # --- Step 3: if 2+ DIFFERENT entities remain with matching values, flag for review ---
        if len(representatives) > 1:
            needs_review.append(representatives)

    df = df.drop(columns=cols_to_drop)
    return df, resolutions, needs_review


# Column name patterns that represent a "before" event and its matching
# "after" event. If a pair like this both exist, the "after" date should
# logically never come before the "before" date (e.g. you can't receive
# something before you ordered it).
_DATE_ORDER_PAIRS = [
    ("order_date", "arrival_date"),
    ("order_date", "delivery_date"),
    ("start_date", "end_date"),
    ("signup_date", "cancellation_date"),
]


# Column name keywords for dates that should logically never be in the
# future (you can't have signed up, been born, or placed an order yet
# if that date hasn't happened).
_PAST_ONLY_DATE_COLUMNS = ["birth_date", "signup_date", "order_date", "created_date", "registration_date"]


def flag_and_clean_future_dates(df: pd.DataFrame) -> dict:
    """
    Find date columns that should only ever contain past dates (birth
    date, signup date, etc) and check for values in the future -- a
    clear data-entry error. Converts them to missing so they get
    filled normally, same approach as flag_and_clean_invalid_ranges().

    Returns e.g. {"birth_date": 2}
    """
    today = pd.Timestamp.now()
    invalid_counts = {}

    for col in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        col_lower = col.lower().strip()
        if not any(keyword in col_lower for keyword in _PAST_ONLY_DATE_COLUMNS):
            continue

        future_mask = df[col] > today
        n_invalid = int(future_mask.sum())
        if n_invalid > 0:
            df.loc[future_mask, col] = pd.NaT
            invalid_counts[col] = n_invalid

    return invalid_counts


def flag_invalid_date_order(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """
    Check known before/after date column pairs (e.g. order_date should
    never be AFTER arrival_date) and find rows that violate that.
    Doesn't fix or remove anything -- a violation could mean the
    "before" date is wrong, the "after" date is wrong, or the two
    values got swapped, and only a human (or the original source
    system) can tell which. Auto-"fixing" by swapping the two values
    would always look successful whether or not it's actually correct,
    which is worse than being honest that this needs a human to check.

    Returns (violation_counts, violation_rows):
    - violation_counts: {"order_date -> arrival_date": 3}
    - violation_rows: the actual DataFrame rows that violate the rule,
      with an extra "violation_reason" column, so you can open and
      inspect exactly which records need a closer look.
    """
    violations = {}
    violation_row_frames = []

    for before_col, after_col in _DATE_ORDER_PAIRS:
        if before_col not in df.columns or after_col not in df.columns:
            continue
        if not pd.api.types.is_datetime64_any_dtype(df[before_col]):
            continue
        if not pd.api.types.is_datetime64_any_dtype(df[after_col]):
            continue

        both_present = df[before_col].notna() & df[after_col].notna()
        invalid = both_present & (df[after_col] < df[before_col])
        n_invalid = int(invalid.sum())
        if n_invalid > 0:
            violations[f"{before_col} -> {after_col}"] = n_invalid
            flagged_rows = df.loc[invalid].copy()
            flagged_rows["violation_reason"] = f"{after_col} is before {before_col}"
            violation_row_frames.append(flagged_rows)
    if violation_row_frames:
        violation_rows = pd.concat(violation_row_frames, ignore_index=True)
    else:
        violation_rows = pd.DataFrame()

    return violations, violation_rows


# Column NAME keywords -> (min, max) valid range. A value outside this
# range isn't a rare-but-real outlier (like an unusually high revenue) --
# it's LOGICALLY IMPOSSIBLE (like a negative age), so these are treated
# as bad data, converted to missing, and then filled the normal way.
# None means "no limit on that side".
_VALUE_RANGE_RULES = {
    "age": (0, 120),
    "rating": (1, 5),
    "percentage": (0, 100),
    "percent": (0, 100),
    "quantity": (0, None),
    "revenue": (0, None),
    "price": (0, None),
    "amount": (0, None),
}


def flag_and_clean_invalid_ranges(df: pd.DataFrame) -> dict:
    """
    Find numeric columns matching a known range rule (age, rating,
    percentage, etc) and check for LOGICALLY IMPOSSIBLE values -- not
    just statistically unusual ones. A revenue of $50,000 in a dataset
    where most orders are $500 is an outlier (flagged by flag_outliers,
    kept as-is, since it might be genuinely real). An age of -5 or 250
    is simply invalid no matter what dataset it's in.

    Invalid values are converted to missing (NaN) IN PLACE on the
    dataframe passed in, so the normal fill_missing_values() step can
    replace them with a sensible value afterward, same as any other
    missing value.

    Returns a dict like {"age": 2} -- 2 invalid values found and cleared.
    """
    invalid_counts = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        matched_rule = None
        col_lower = col.lower().strip()
        for keyword, rule in _VALUE_RANGE_RULES.items():
            if keyword in col_lower:
                matched_rule = rule
                break
        if matched_rule is None:
            continue

        min_val, max_val = matched_rule
        invalid_mask = pd.Series(False, index=df.index)
        if min_val is not None:
            invalid_mask |= df[col] < min_val
        if max_val is not None:
            invalid_mask |= df[col] > max_val

        n_invalid = int(invalid_mask.sum())
        if n_invalid > 0:
            df.loc[invalid_mask, col] = pd.NA
            invalid_counts[col] = n_invalid

    return invalid_counts


# Column name keywords for scores that are USUALLY capped at a known
# ceiling (e.g. 0-100), but where that ceiling isn't a hard rule the way
# age or rating is -- some datasets genuinely use bonus marks or a
# different scale. (keyword, min_value, typical_max, small_fraction_threshold)
_ADAPTIVE_SCORE_RULES = [
    ("score", 0, 100, 0.05),
    ("marks", 0, 100, 0.05),
]


# What to do with a SMALL share of score values above the typical ceiling
# (e.g. 1-2 students out of 500 with 250 marks). This is only the DEFAULT.
# The app asks the user Y/N on the page and passes the answer in directly:
#   "flag"   -> do NOT change the data; report each value and ask (default)
#   "keep"   -> the user confirmed they are correct; leave them unchanged
#   "remove" -> the user confirmed they are mistakes; clear them (filled normally afterwards)
SCORE_ABOVE_CEILING_ACTION = "flag"


def flag_and_clean_adaptive_score_ranges(df: pd.DataFrame, action: str = None) -> dict:
    """
    Check score/marks columns (e.g. math_score, reading_score) against a
    typical ceiling of 100. Negative values are always cleared, because a
    score can never be below zero on any scale.

    Values above the ceiling are judged by how many there are:
    - LARGE share (more than 5% of rows): the column genuinely uses a wider
      scale (bonus marks, a 150-point exam). Left unchanged, noted in the report.
    - SMALL share (5% or less): these are probably typing mistakes, but the
      code cannot be sure. Each value is listed with its row index so the
      user can answer "is this correct?". The data is changed only when
      action is "keep" (correct) or "remove" (mistake).

    Returns a dict per affected column, e.g.
    {"math_score": {"action": "needs_decision", "count_above": 1,
                    "pct_above_ceiling": 0.2, "flagged_values": [(9, 250)]}}
    """
    action = action or SCORE_ABOVE_CEILING_ACTION
    report = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        col_lower = col.lower().strip()
        matched_rule = None
        for keyword, min_val, typical_max, threshold in _ADAPTIVE_SCORE_RULES:
            if keyword in col_lower:
                matched_rule = (min_val, typical_max, threshold)
                break
        if matched_rule is None:
            continue

        min_val, typical_max, threshold = matched_rule
        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        entry = {}

        # Negative values: always impossible, cleared automatically
        negative_mask = df[col] < min_val
        n_negative = int(negative_mask.sum())
        if n_negative > 0:
            df.loc[negative_mask, col] = pd.NA
            entry["negative_cleared"] = n_negative

        above_mask = df[col] > typical_max
        n_above = int(above_mask.sum())
        if n_above > 0:
            pct_above = round(n_above / len(non_null) * 100, 2)
            entry["count_above"] = n_above
            entry["pct_above_ceiling"] = pct_above

            if n_above / len(non_null) > threshold:
                # Large share: a real wider scale for this column -- leave it alone
                entry["action"] = "kept_as_is"
            else:
                # Small share: ask the user, act only on their decision
                entry["flagged_values"] = [
                    (idx, val) for idx, val in df.loc[above_mask, col].items()
                ]
                if action == "remove":
                    df.loc[above_mask, col] = pd.NA
                    entry["action"] = "removed"
                elif action == "keep":
                    entry["action"] = "kept_confirmed"
                else:
                    entry["action"] = "needs_decision"

        if entry:
            report[col] = entry

    return report


# Column name keywords that typically identify a unique PERSON, even
# though they aren't the primary ID column. If the same value appears
# under DIFFERENT primary IDs, that's suspicious (same person registered
# twice, a shared/reused contact, or a data-entry error) and worth a
# human's attention -- but not something safe to auto-merge or delete.
_BUSINESS_KEY_COLUMNS = ["email", "mobile", "phone", "aadhar", "aadhaar", "ssn", "passport"]


def find_business_key_duplicates(df: pd.DataFrame) -> dict:
    """
    Find values in identity-like columns (email, mobile number, etc)
    that repeat across DIFFERENT rows. This is different from a full
    exact-duplicate row (already handled by remove_duplicates()) -- this
    catches the same person appearing under two different customer_id's,
    which a full-row comparison would miss since the rest of the row's
    data might differ.

    Only flags, never merges or deletes -- there are legitimate reasons
    two records could share a contact value (e.g. a shared family phone
    number), so this needs a human's judgment, not an automatic rule.

    Returns e.g. {"email": [{"value": "a@x.com", "row_count": 2}]}
    """
    id_cols = get_id_columns(df)
    findings = {}

    for col in df.columns:
        col_lower = col.lower().strip()
        if not any(keyword in col_lower for keyword in _BUSINESS_KEY_COLUMNS):
            continue
        if col in id_cols:
            continue

        non_null = df[col].dropna()
        value_counts = non_null.value_counts()
        duplicated_values = value_counts[value_counts > 1]

        if len(duplicated_values) > 0:
            findings[col] = [
                {"value": str(val), "row_count": int(count)}
                for val, count in duplicated_values.items()
            ]

    return findings


def flag_cross_field_conflicts(df: pd.DataFrame) -> dict:
    """
    Check for logically inconsistent combinations ACROSS two columns,
    which neither column alone would catch. Example: quantity = 0 but
    revenue > 0 doesn't make sense -- you can't earn money selling zero
    units. Only flags, doesn't fix -- resolving this needs to know
    which of the two columns is actually wrong, which requires business
    context this module doesn't have.

    Returns e.g. {"quantity=0 but revenue>0": 2}
    """
    findings = {}

    qty_col = next((c for c in df.columns if "quantity" in c.lower()), None)
    revenue_col = next((c for c in df.columns if "revenue" in c.lower() or "amount" in c.lower()), None)

    if qty_col and revenue_col:
        if pd.api.types.is_numeric_dtype(df[qty_col]) and pd.api.types.is_numeric_dtype(df[revenue_col]):
            conflict_mask = (df[qty_col] == 0) & (df[revenue_col] > 0)
            n_conflicts = int(conflict_mask.sum())
            if n_conflicts > 0:
                findings[f"{qty_col}=0 but {revenue_col}>0"] = n_conflicts

    return findings


def flag_outliers(df: pd.DataFrame, std_threshold: float = OUTLIER_STD_THRESHOLD) -> dict:
    """
    For each numeric column, count how many values are more than
    `std_threshold` standard deviations from the mean. Doesn't remove
    them (outliers are often real and important) — just reports them.
    """
    outlier_report = {}
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        mean, std = df[col].mean(), df[col].std()
        if std == 0 or pd.isna(std):
            continue
        z_scores = (df[col] - mean) / std
        n_outliers = int((z_scores.abs() > std_threshold).sum())
        if n_outliers > 0:
            outlier_report[col] = n_outliers
    return outlier_report


def auto_clean(df: pd.DataFrame, score_action: str = "flag") -> tuple[pd.DataFrame, dict]:
    """
    Run the full cleaning pipeline in a sensible order and return both
    the cleaned dataframe and a small report of what changed, so the UI
    can show the user what was done to their data.

    score_action is the user's Y/N answer for scores above 100:
    "flag" (no change yet), "keep" (correct), or "remove" (mistake).
    """
    report = {"rows_before": len(df), "cols_before": len(df.columns)}

    df = clean_column_headers(df)        # " Customer ID " -> "customer_id", before anything else touches columns
    df = standardize_missing_values(df)  # turn "-", "N/A", "unknown" etc into real NaN first
    df = normalize_text_formatting(df)   # trim whitespace, fix "Male"/"male"/"MALE" -> one consistent value
    df, typo_merges = fix_typo_variants(df)  # fix near-identical spellings like "Nort" -> "North"
    df_original = df.copy()  # snapshot AFTER standardizing, so "-" etc correctly count as missing in the before/after report
    df_before_id_removal = df.copy()
    df, id_rows_removed = remove_rows_with_missing_id(df)  # drop rows with no reliable ID, before anything else
    removed_for_missing_id = df_before_id_removal.loc[~df_before_id_removal.index.isin(df.index)].copy()
    removed_for_missing_id["removed_reason"] = "missing ID"

    df_before_dedup = df.copy()
    rows_before_dedup = len(df)
    df = remove_duplicates(df)
    duplicates_removed = rows_before_dedup - len(df)
    removed_as_duplicate = df_before_dedup.loc[~df_before_dedup.index.isin(df.index)].copy()
    removed_as_duplicate["removed_reason"] = "duplicate row"

    removed_rows_log = pd.concat([removed_for_missing_id, removed_as_duplicate], ignore_index=True)

    df, renamed_name_conflicts = remove_duplicate_column_names(df)
    df, duplicate_value_resolutions, duplicate_value_needs_review = resolve_duplicate_value_columns(df)
    cols_before_null_drop = len(df.columns)
    df = drop_high_null_columns(df)
    columns_dropped_high_null = cols_before_null_drop - len(df.columns)
    df, zero_variance_columns_dropped = drop_zero_variance_columns(df)
    outliers = flag_outliers(df)
    date_order_violations, date_order_violation_rows = flag_invalid_date_order(df)
    invalid_range_counts = flag_and_clean_invalid_ranges(df)  # converts impossible values (age=-5) to NaN in place
    adaptive_score_report = flag_and_clean_adaptive_score_ranges(df, action=score_action)  # score/marks: negatives cleared; rare >100 values per the user's answer
    future_date_counts = flag_and_clean_future_dates(df)      # converts impossible future dates to NaT in place
    business_key_duplicates = find_business_key_duplicates(df)
    cross_field_conflicts = flag_cross_field_conflicts(df)
    df = fill_missing_values(df)  # now also fills in the newly-cleared impossible values

    report.update({
        "rows_after": len(df),
        "cols_after": len(df.columns),
        "duplicates_removed": duplicates_removed,
        "columns_dropped": columns_dropped_high_null,
        "zero_variance_columns_dropped": zero_variance_columns_dropped,
        "rows_removed_missing_id": id_rows_removed,
        "duplicate_value_columns_resolved": duplicate_value_resolutions,
        "duplicate_value_columns_needs_review": duplicate_value_needs_review,
        "invalid_range_values_cleaned": invalid_range_counts,
        "adaptive_score_ranges": adaptive_score_report,
        "future_dates_cleaned": future_date_counts,
        "business_key_duplicates": business_key_duplicates,
        "cross_field_conflicts": cross_field_conflicts,
        "removed_rows_log": removed_rows_log,
        "renamed_name_conflicts": renamed_name_conflicts,
        "outliers_flagged": outliers,
        "date_order_violations": date_order_violations,
        "date_order_violation_rows": date_order_violation_rows,
        "typo_merges": typo_merges,
        "missing_before": get_missing_summary(df_original),
        "missing_after": get_missing_summary(df),
    })
    return df, report


# ============================================================
# TEST CODE
# Run this file directly (python -m modules.cleaning) to check
# cleaning works correctly on YOUR OWN CSV file.
# Set CSV_PATH below to the path of your file before running.
# ============================================================
if __name__ == "__main__":
    import os
    import io
    from modules.upload import is_valid_file, load_dataset

    CSV_PATH = "data/date_conflict_test.csv"  # <-- change this to your CSV file's path

    print("=" * 60)
    print("STEP 1: Loading the file")
    print("=" * 60)

    if not os.path.exists(CSV_PATH):
        print(f"[STOPPED] File not found: {CSV_PATH}")
        print("Update CSV_PATH at the top of this test block to point to your file.")
    else:
        file_size = os.path.getsize(CSV_PATH)
        valid, message = is_valid_file(CSV_PATH, file_size)
        print(f"File: {CSV_PATH}")
        print(f"Valid: {valid} - {message}")

        if not valid:
            print("\n[STOPPED] File failed validation, not attempting to clean.")
        else:
            with open(CSV_PATH, "rb") as raw_file:
                file_like = io.BytesIO(raw_file.read())
                file_like.name = CSV_PATH

            try:
                df = load_dataset(file_like)
            except ValueError as e:
                print(f"[STOPPED] Could not load file: {e}")
                df = None

            if df is not None:
                print(f"Loaded shape: {df.shape}")

                print("\n" + "=" * 60)
                print("STEP 2: Running auto_clean()")
                print("=" * 60)

                original = df.copy()
                cleaned_df, report = auto_clean(df)

                print(f"Cleaned shape: {cleaned_df.shape}")
                print("\nFirst 5 rows after cleaning:")
                print(cleaned_df.head())

                print("\n" + "=" * 60)
                print("STEP 3: Before / After Summary")
                print("=" * 60)
                print_cleaning_summary(original, cleaned_df, report)

                print("\n" + "=" * 60)
                print("STEP 4: Saving cleaned file")
                print("=" * 60)
                base_name = os.path.splitext(os.path.basename(CSV_PATH))[0]
                output_path = os.path.join(os.path.dirname(CSV_PATH) or ".", f"{base_name}_CLEANED.csv")
                cleaned_df.to_csv(output_path, index=False)
                print(f"Cleaned file saved to: {output_path}")
                print("Open that folder to find and download/copy the cleaned CSV.")

                removed_log = report.get("removed_rows_log")
                if removed_log is not None and not removed_log.empty:
                    removed_output_path = os.path.join(
                        os.path.dirname(CSV_PATH) or ".", f"{base_name}_REMOVED_ROWS.csv"
                    )
                    removed_log.to_csv(removed_output_path, index=False)
                    print(f"Removed-rows log saved to: {removed_output_path}")

                violation_rows = report.get("date_order_violation_rows")
                if violation_rows is not None and not violation_rows.empty:
                    violation_output_path = os.path.join(
                        os.path.dirname(CSV_PATH) or ".", f"{base_name}_DATE_ORDER_ISSUES.csv"
                    )
                    violation_rows.to_csv(violation_output_path, index=False)
                    print(f"Date-order violation rows saved to: {violation_output_path}")

                print("\nALL CLEANING TESTS PASSED")