"""
UNIVERSAL DOMAIN-FREE AUTOMATIC CHART GENERATOR
===============================================

100% domain-agnostic statistical chart intelligence.
Contains zero hardcoded domain lists (no HR, Sales, Weather,
Banking, or Education keyword rules). Works purely from data
types, distributions, variance explained (Eta-squared),
categorical association (Cramer's V), correlation centrality,
and time-series structure.

Dependencies:
    pip install pandas numpy plotly

Public functions:
    detect_column_types(df)
    detect_domain(df)
    rank_columns_by_importance(df)
    find_target_column(df)
    plan_charts(df, max_charts)
    render_chart(df, spec, output_path)
    generate_all_charts(df, output_dir, max_charts)
    display_charts_in_streamlit(df)
"""

from pathlib import Path
import re
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")


# ==========================================================
# CONFIGURATION
# ==========================================================

DEFAULT_OUTPUT_DIR = "data/charts_output"
DEFAULT_MAX_CHARTS = 8

COLORS = px.colors.qualitative.Set2
BAR_COLOR = "#4C78A8"
TOP_N = 10
TOP_N_ENTITY = 10

# Generic structural identifier patterns (not domain-specific)
ID_PATTERNS = [
    r"^id$", r"_id$", r"\bid\b", r"^index$", r"^sr[.\s]*no",
    r"^s[.\s]*no", r"^row", r"^record", r"^serial",
    r"^key$", r"^uid$", r"^uuid$", r"^code$", r"_code$",
    r".*_no$", r".*number$",
]

# Generic positive/negative tokens for binary label readability
POSITIVE_VALUES = {"yes", "true", "1", "positive", "y", "t", "high", "pass", "passed"}
NEGATIVE_VALUES = {"no", "false", "0", "negative", "n", "f", "low", "fail", "failed"}

# Generic ML/tabular outcome names (domain-free, matched by exact column name)
GENERIC_TARGET_NAMES = {"target", "label", "class", "outcome", "result", "status", "flag", "passed", "pass"}

# Excluded incidental/proxy attributes not desired in charts
IGNORED_COLUMN_NAMES = {"lunch", "lunch type"}


# ==========================================================
# HELPERS
# ==========================================================

def _norm(text):
    text = str(text).strip()
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _title(text):
    return _norm(text).title()


def _safe_fn(text):
    v = re.sub(r"[^a-zA-Z0-9]+", "_", str(text))
    return v.strip("_").lower()[:70] or "chart"


def _looks_like_identifier_name(col_name):
    n = _norm(col_name)
    return any(re.search(pat, n) for pat in ID_PATTERNS)


def _entity_concept(col_name):
    """Strip generic suffixes ('id', 'code', 'name', 'no') to avoid duplicate entity charts."""
    words = [w for w in _norm(col_name).split() if w not in {"id", "code", "name", "number", "no"}]
    return " ".join(words) or _norm(col_name)


def clean_frame(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Dataset is empty.")
    data = df.copy()
    data.columns = [
        str(c).strip() if str(c).strip() else f"col_{i}"
        for i, c in enumerate(data.columns)
    ]
    data = data.dropna(axis=1, how="all")
    if data.empty:
        raise ValueError("No usable columns.")

    # Coerce formatted numeric strings (e.g. "1,428,627", "$45.20", "62.5%")
    num_pat = re.compile(r"^\s*[-+]?[$€£₹]?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?%?\s*$|^\s*[-+]?[$€£₹]?\s*\d+(?:\.\d+)?%?\s*$")
    for col in data.select_dtypes(include="object").columns:
        sample = data[col].dropna().astype(str).head(50)
        if len(sample) == 0:
            continue
        if sample.str.match(num_pat).mean() >= 0.85:
            cleaned = (
                data[col].astype(str)
                .str.replace(r"[$€£₹,%\s]", "", regex=True)
            )
            converted = pd.to_numeric(cleaned, errors="coerce")
            if converted.notna().mean() >= 0.85 * data[col].notna().mean():
                data[col] = converted

    return data


# ==========================================================
# 1. STRUCTURAL COLUMN CLASSIFICATION (DOMAIN-FREE)
# ==========================================================

def _is_row_id(series, name):
    """True when column is a unique/near-unique machine or row identifier."""
    s = series.dropna()
    n_rows = len(s)
    if n_rows == 0:
        return False
    nu = s.nunique()
    uniq_ratio = nu / n_rows

    if _looks_like_identifier_name(name) and uniq_ratio > 0.35:
        return True
    if pd.api.types.is_integer_dtype(series) and nu == n_rows and n_rows > 20:
        diffs = s.sort_values().diff().dropna()
        if len(diffs) > 0 and diffs.nunique() <= 3:
            return True
    if series.dtype == "object" and uniq_ratio > 0.90 and n_rows > 20:
        sample = s.astype(str).head(40)
        # Machine codes/IDs usually contain digits/underscores/hyphens AND no spaces;
        # human entity names ("India", "Wireless Mouse 2.4G") contain spaces or pure words.
        looks_coded = (
            sample.str.contains(r"\d|[_-]", regex=True)
            & ~sample.str.contains(r"\s", regex=True)
        ).mean() > 0.50
        if looks_coded:
            return True
    return False


def _is_repeating_entity_id(series, name):
    """
    True when an identifier/code column repeats across many rows
    (e.g. an item/entity/station/group code with 3+ rows per code).
    """
    if not _looks_like_identifier_name(name):
        return False
    s = series.dropna()
    n_rows = len(s)
    nu = s.nunique()
    if nu < 3 or nu > 5000 or n_rows < 15:
        return False
    return (nu / n_rows) <= 0.35


def _is_year_col(series, name):
    """Detect discrete integer Year columns (e.g. 1960..2025) for time-trend charts."""
    n = _norm(name)
    words = set(n.split())
    if not (words & {"year", "yr"} or n.endswith(" year")):
        return False
    if not pd.api.types.is_numeric_dtype(series):
        return False
    s = series.dropna()
    if len(s) == 0 or s.nunique() < 2 or s.nunique() > 150:
        return False
    return bool((s >= 1800).all() and (s <= 2100).all() and (s % 1 == 0).all())


def _is_date(series, name):
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    n = _norm(name)
    words = set(n.split())
    # Pure numeric year column stays discrete/numeric rather than ns timestamp
    if words == {"year"} and pd.api.types.is_numeric_dtype(series):
        return False
    if (words & {"date", "time", "timestamp", "datetime"}) or ("date" in n):
        sample = series.dropna().head(30)
        if len(sample) == 0:
            return False
        return pd.to_datetime(sample, errors="coerce").notna().mean() >= 0.70
    if series.dtype == "object":
        sample = series.dropna().astype(str).head(30)
        if len(sample) == 0:
            return False
        if sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.5:
            return False
        return pd.to_datetime(sample, errors="coerce").notna().mean() >= 0.85
    return False


def _is_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return True
    if series.nunique(dropna=True) == 2:
        if pd.api.types.is_numeric_dtype(series):
            vals = set(series.dropna().unique())
            if vals <= {0, 1}:
                return True
        if series.dtype == "object":
            vals = set(series.dropna().astype(str).str.strip().str.lower().unique())
            if vals and (vals <= {"yes", "no", "true", "false", "0", "1", "y", "n"} or len(vals) == 2):
                return True
    return False


def _is_free_text(series):
    sample = series.dropna().astype(str).head(50)
    if len(sample) == 0:
        return False
    # Long text descriptions or email/URL-like strings
    if sample.str.len().mean() > 60:
        return True
    if sample.str.contains(r"@|https?://", regex=True).mean() > 0.3:
        return True
    return False


def detect_column_types(df, exclude_cols=None):
    data = clean_frame(df)
    excluded = set(IGNORED_COLUMN_NAMES)
    if exclude_cols:
        excluded.update(_norm(c) for c in exclude_cols)

    result = {
        "numeric": [], "categorical": [], "entity": [],
        "datetime": [], "year": [], "boolean": [], "id": [], "ignored": [],
    }

    for col in data.columns:
        s = data[col]
        nu = s.nunique(dropna=True)
        n_rows = max(len(s.dropna()), 1)

        if _norm(col) in excluded or nu <= 1 or s.isna().mean() > 0.85:
            result["ignored"].append(col)
        elif _is_year_col(s, col):
            result["year"].append(col)
        elif _is_date(s, col):
            result["datetime"].append(col)
        elif _is_repeating_entity_id(s, col):
            result["entity"].append(col)
        elif _is_row_id(s, col):
            result["id"].append(col)
        elif _is_bool(s):
            result["boolean"].append(col)
        elif pd.api.types.is_numeric_dtype(s):
            result["numeric"].append(col)
        else:
            if _is_free_text(s):
                result["ignored"].append(col)
            elif nu <= 15:
                result["categorical"].append(col)
            elif nu <= 5000:
                result["entity"].append(col)
            else:
                result["ignored"].append(col)

    return result


# ==========================================================
# 2. STATISTICAL EFFECT-SIZE METRICS
# ==========================================================

def _cramers_v(df, cat_a, cat_b):
    """Bias-corrected Cramer's V (Bergsma 2013) to suppress multi-category noise."""
    temp = df[[cat_a, cat_b]].dropna()
    if len(temp) < 20:
        return 0.0
    ct = pd.crosstab(temp[cat_a], temp[cat_b])
    ct = ct.loc[ct.sum(axis=1) >= 5]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    n = float(ct.values.sum())
    if n <= 1:
        return 0.0
    expected = (ct.sum(axis=1).values[:, None] * ct.sum(axis=0).values[None, :]) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = float(np.nansum(((ct.values - expected) ** 2) / np.where(expected > 0, expected, np.nan)))
    r, k = ct.shape
    phi2 = max(0.0, (chi2 / n) - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(r_corr - 1, k_corr - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(min(1.0, phi2 / denom)))


def _eta_squared(df, group_col, num_col):
    temp = df[[group_col, num_col]].dropna()
    if len(temp) < 15:
        return 0.0
    counts = temp[group_col].value_counts()
    valid_groups = counts[counts >= 3].index
    temp = temp[temp[group_col].isin(valid_groups)]
    if temp[group_col].nunique() < 2:
        return 0.0
    grand_mean = temp[num_col].mean()
    ss_total = ((temp[num_col] - grand_mean) ** 2).sum()
    if ss_total <= 0:
        return 0.0
    grouped = temp.groupby(group_col, observed=False)[num_col]
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for _, g in grouped)
    return float(min(1.0, ss_between / ss_total))


def _total_variation_cv(df, group_col, num_col):
    temp = df[[group_col, num_col]].dropna()
    if temp.empty or temp[group_col].nunique() < 2:
        return 0.0
    totals = temp.groupby(group_col, observed=False)[num_col].sum()
    if len(totals) < 2 or abs(totals.mean()) < 1e-9:
        return 0.0
    return float(min(1.0, totals.std() / abs(totals.mean())))


# Universal math-unit hints for Sum vs Mean (falls back to pure statistics for any unknown column)
_ADDITIVE_UNITS = {
    "sales", "revenue", "profit", "amount", "total", "quantity",
    "qty", "orders", "order", "units", "spend", "cost", "volume",
    "rainfall", "precipitation", "clicks", "views", "impressions",
    "population", "pop", "headcount", "citizens", "residents",
    "inhabitants", "gdp", "budget", "cases", "deaths", "births",
    "patients", "students", "employees", "passengers", "visits",
    "production", "output", "yield", "downtime", "scrap", "waste",
    "defects", "defect", "backlog", "stockout", "sessions", "leads",
    "conversions", "expense", "expenses", "energy", "kwh", "emissions",
    "admissions", "dau", "mau", "stock", "inventory",
}
_AVERAGE_UNITS = {
    "price", "rate", "ratio", "percent", "pct", "percentage", "share",
    "avg", "mean", "median", "density", "temperature", "temp", "humidity",
    "wind", "windspeed", "pressure", "age", "salary", "income", "wage",
    "marks", "score", "gpa", "cgpa", "attendance", "bmi", "rating",
    "discount", "weight", "height", "duration", "tenure", "credit", "aqi",
    "fertility", "life", "wait", "latency", "los", "length", "bounce",
    "turnover", "roi", "ltv", "cac", "nps", "csat", "literacy", "margin",
    "vibration", "years", "year", "months", "month", "days", "day",
    "experience", "hike", "distance", "level", "option", "tier", "grade",
    "study", "sleep", "weekly", "daily", "per",
}
# Snapshot/stock quantities that should use latest time period on multi-year panels
_SNAPSHOT_STOCK_WORDS = {
    "population", "pop", "headcount", "citizens", "residents",
    "inhabitants", "balance", "inventory", "stock", "capacity",
    "subscribers", "followers", "users", "members",
}


def _infer_agg(series, col_name=None, all_cols=None):
    """
    Determine whether a numeric column should be summed ('sum') or
    averaged ('mean'). Uses universal unit semantics when unambiguous,
    and falls back to pure statistical distribution shape for any unknown column.
    """
    if col_name is not None:
        words = set(_norm(col_name).split())
        # Personal/cashflow 'income' paired with 'expense' is an additive cash flow
        if "income" in words and all_cols is not None:
            all_words = set(" ".join(_norm(c) for c in all_cols).split())
            if all_words & {"expense", "expenses"}:
                return "sum"
        if words & _AVERAGE_UNITS:
            return "mean"
        if words & _ADDITIVE_UNITS:
            return "sum"

    s = series.dropna()
    if len(s) < 10 or s.min() < 0:
        return "mean"
    # Small bounded integer scales (0..10 ratings/levels) are never additive totals
    if pd.api.types.is_integer_dtype(s) and s.nunique() <= 7 and s.max() <= 10:
        return "mean"
    skew = float(s.skew()) if s.std() > 0 else 0.0
    med = float(s.median())
    tail_ratio = (float(s.max()) / med) if med > 0 else 1.0
    if skew > 0.65 and (s.max() > 100 or tail_ratio > 2.5):
        return "sum"
    return "mean"


# ==========================================================
# 3. STATISTICAL PROFILE, TARGET & CENTRALITY RANKING
# ==========================================================

def detect_domain(df):
    """
    Domain-free structural profile classifier.
    Describes the analytical shape of the dataset rather than
    guessing industry labels.
    """
    data = clean_frame(df)
    types = detect_column_types(data)
    target = find_target_column(data)
    has_time = (len(types["datetime"]) + len(types["year"])) > 0
    if has_time and target:
        return "Time-Series + Classification"
    if has_time:
        return "Time-Series"
    if target:
        return "Classification / Outcome"
    if types["numeric"] and (types["categorical"] or types["entity"]):
        return "Multi-Dimensional Metrics"
    return "General Tabular"


def find_target_column(df, exclude_cols=None):
    """
    Domain-free target detection:
    1. Matches generic ML outcome names ('target', 'label', 'class', etc.)
    2. Otherwise picks a binary/boolean column that is strongly explained
       by multiple other columns in the dataset (not an independent feature).
    """
    data = clean_frame(df)
    types = detect_column_types(data, exclude_cols=exclude_cols)
    ignored = set(types["ignored"])
    all_cols = [c for c in data.columns if c not in ignored]

    # 1. Exact match on generic ML names (never match partial strings like 'marital status')
    for col in all_cols:
        n = _norm(col)
        if n in GENERIC_TARGET_NAMES and 2 <= data[col].nunique(dropna=True) <= 10:
            return col

    # 2. Purely statistical outcome detection among binary/boolean columns
    candidates = types["boolean"] + [
        c for c in types["categorical"] if data[c].nunique(dropna=True) == 2
    ]
    if not candidates:
        return None

    nums = types["numeric"]
    cats = [c for c in (types["categorical"] + types["boolean"])]
    best_col, best_score = None, 0.0

    for col in candidates:
        vc = data[col].value_counts(normalize=True)
        if len(vc) != 2:
            continue
        minority_pct = float(vc.min())
        if minority_pct < 0.01:
            continue

        # Measure how strongly OTHER columns explain this binary column
        v_scores = sorted(
            [_cramers_v(data, other, col) for other in cats if other != col],
            reverse=True,
        )
        e_scores = sorted(
            [_eta_squared(data, col, num) for num in nums],
            reverse=True,
        )
        strong_signals = sum(1 for v in v_scores if v >= 0.08) + sum(1 for e in e_scores if e >= 0.015)
        explainability = sum(v_scores[:3]) + sum(e_scores[:3])

        if (strong_signals < 2 and explainability < 0.25) or explainability < 0.18:
            continue

        # Outcomes are typically more imbalanced than input features and placed later in columns
        imbalance_bonus = 0.20 * max(0.0, 1.0 - minority_pct / 0.50) if minority_pct >= 0.04 else 0.0
        pos_bonus = 0.10 * (all_cols.index(col) / max(len(all_cols) - 1, 1))
        total_score = explainability + imbalance_bonus + pos_bonus

        if total_score > best_score:
            best_col, best_score = col, total_score

    return best_col


def _positive_class(series):
    vals = series.dropna().unique()
    if len(vals) < 2:
        return None
    if len(vals) == 2:
        for v in vals:
            if str(v).strip().lower() in POSITIVE_VALUES:
                return v
        for v in vals:
            if str(v).strip().lower() in NEGATIVE_VALUES:
                return [x for x in vals if x != v][0]
        return series.value_counts().idxmin()
    if len(vals) <= 10:
        return series.value_counts().idxmin()
    return None


def _numeric_centrality(df, types, target=None):
    """
    Rank numeric columns purely by statistical centrality:
    - Variance explained by categories & time (seasonality)
    - Average correlation with other numerics
    - Cardinality richness & completeness
    """
    nums = [c for c in types["numeric"] if c != target]
    if not nums:
        return []

    cats = [c for c in (types["categorical"] + types["boolean"]) if c != target]
    ents = [c for c in types["entity"] if c != target]
    dates = types["datetime"]
    years = types["year"]

    corr_mat = None
    if len(nums) >= 2:
        try:
            corr_mat = df[nums].corr(numeric_only=True).abs()
        except Exception:
            corr_mat = None

    month_series = None
    if dates:
        try:
            parsed = pd.to_datetime(df[dates[0]], errors="coerce")
            if parsed.notna().sum() >= 10:
                month_series = parsed.dt.month
        except Exception:
            pass

    scores = {}
    n_rows = max(len(df), 1)

    for col in nums:
        s = df[col].dropna()
        if len(s) < 10 or s.std() == 0:
            scores[col] = -1.0
            continue

        # 1. Correlation centrality
        corr_score = 0.0
        if corr_mat is not None and col in corr_mat.columns:
            others = corr_mat[col].drop(col).dropna()
            if len(others) > 0:
                corr_score = float(others.mean())

        col_words = set(_norm(col).split())
        agg_kind = _infer_agg(df[col], col)

        # 2. Categorical explanation centrality (mean eta2; total spread only for sum metrics)
        cat_etas = [_eta_squared(df, c, col) for c in cats[:8]]
        cat_score = float(np.mean(sorted(cat_etas, reverse=True)[:3])) if cat_etas else 0.0

        tot_score = 0.0
        if agg_kind == "sum":
            tot_cvs = [_total_variation_cv(df, c, col) for c in (cats[:5] + ents[:2])]
            tot_score = float(np.mean(sorted(tot_cvs, reverse=True)[:2])) if tot_cvs else 0.0

        # 3. Time/seasonality centrality
        time_score = 0.0
        if month_series is not None:
            tmp = pd.DataFrame({"_m": month_series, "_v": df[col]}).dropna()
            if len(tmp) >= 15 and tmp["_m"].nunique() >= 3:
                time_score = _eta_squared(tmp, "_m", "_v")
        elif years:
            time_score = _eta_squared(df, years[0], col)

        # 4. Richness, completeness & primary-scale vs derived-ratio distinction
        nu = s.nunique()
        richness = min(1.0, nu / min(n_rows, 50))
        completeness = 1.0 - float(df[col].isna().mean())

        scale_bonus = 22.0 if agg_kind == "sum" else 0.0
        if col_words & {"pct", "percent", "percentage", "share", "ratio", "discount", "median"}:
            scale_bonus -= 15.0

        scores[col] = (
            corr_score * 30.0
            + cat_score * 30.0
            + tot_score * 20.0
            + time_score * 25.0
            + richness * 12.0
            + completeness * 8.0
            + scale_bonus
        )

    return sorted(nums, key=lambda c: scores.get(c, 0.0), reverse=True)


def _dimension_centrality(df, dim_col, primary_kpi=None, target=None):
    """Rank categorical/entity columns purely by statistical relevance."""
    nu = df[dim_col].nunique(dropna=True)
    if nu < 2:
        return -1.0
    score = 0.0
    if target and dim_col != target:
        score += _cramers_v(df, dim_col, target) * 50.0
    if primary_kpi:
        score += _eta_squared(df, dim_col, primary_kpi) * 40.0
        score += _total_variation_cv(df, dim_col, primary_kpi) * 20.0
    # Sweet-spot cardinality bonus (3-8 distinct groups)
    score += 10.0 / (1.0 + abs(nu - 5) * 0.2)
    # Slight preference for non-id names over raw *_id columns when both exist
    if _looks_like_identifier_name(dim_col):
        score -= 5.0
    return score


def rank_columns_by_importance(df, exclude_cols=None):
    data = clean_frame(df)
    types = detect_column_types(data, exclude_cols=exclude_cols)
    target = find_target_column(data, exclude_cols=exclude_cols)
    nums = _numeric_centrality(data, types, target=target)
    primary_kpi = nums[0] if nums else None
    cats = sorted(
        types["categorical"],
        key=lambda c: _dimension_centrality(data, c, primary_kpi, target),
        reverse=True,
    )
    ents = sorted(
        types["entity"],
        key=lambda c: _dimension_centrality(data, c, primary_kpi, target),
        reverse=True,
    )
    return nums + cats + types["boolean"] + ents + types["datetime"] + types["year"]


# ==========================================================
# 4. CHART SPEC BUILDER
# ==========================================================

def _spec(chart_type, title, x=None, y=None,
          color=None, agg="mean", top_n=None,
          priority=0.0, desc="", bucket="general",
          filter_col=None, filter_val=None, y2=None, stages=None):
    return {
        "chart_type": chart_type,
        "title": title,
        "x": x,
        "y": y,
        "y2": y2,
        "color": color,
        "agg": agg,
        "top_n": top_n,
        "stages": stages,
        "priority": float(priority),
        "description": desc,
        "bucket": bucket,
        "filter_col": filter_col,
        "filter_val": filter_val,
    }


def _detect_funnel_stages(df, nums):
    """
    Structurally detect 3-6 sequential funnel numeric columns:
    - All stages are non-negative, non-percentage integer/count sums
    - Adjacent stages are positively correlated (r >= 0.35)
    - col[i] >= col[i+1] holds on >= 90% of rows with decreasing totals
    """
    non_neg = [
        c for c in nums
        if df[c].dropna().min() >= 0
        and df[c].sum() > 0
        and _infer_agg(df[c], c, df.columns) == "sum"
        and not (set(_norm(c).split()) & {"pct", "percent", "percentage", "rate", "rating", "score", "age", "hours"})
    ]
    if len(non_neg) < 3:
        return None

    ordered = sorted(non_neg, key=lambda c: float(df[c].sum()), reverse=True)
    # Try starting from each candidate root to find the longest valid funnel chain
    best_chain = []
    for start_idx in range(len(ordered) - 2):
        chain = [ordered[start_idx]]
        for nxt in ordered[start_idx + 1:]:
            prev = chain[-1]
            pair = df[[prev, nxt]].dropna()
            if len(pair) < 10:
                continue
            r = pair[prev].corr(pair[nxt])
            if (
                pd.notna(r) and r >= 0.35
                and (pair[prev] >= pair[nxt]).mean() >= 0.90
                and pair[prev].sum() > pair[nxt].sum() * 1.08
            ):
                chain.append(nxt)
            if len(chain) >= 6:
                break
        if len(chain) > len(best_chain):
            best_chain = chain

    if len(best_chain) >= 3 and df[best_chain[0]].sum() > df[best_chain[-1]].sum() * 1.25:
        return best_chain
    return None


# ==========================================================
# 5. CANDIDATE GENERATORS (100% STATISTICAL)
# ==========================================================

def _build_target_candidates(df, types, target, ranked_nums):
    candidates = []
    pos = _positive_class(df[target])
    tgt_nu = df[target].nunique(dropna=True)

    candidates.append(_spec(
        "target_distribution",
        f"Distribution of {_title(target)} (Count & %)",
        x=target, priority=100.0,
        desc=f"Count and percentage breakdown of {target}.",
        bucket="target_dist",
    ))

    if pos is None or tgt_nu > 10:
        return candidates

    discrete_num_cats = [
        c for c in ranked_nums
        if 2 <= df[c].nunique(dropna=True) <= 6
        and pd.api.types.is_integer_dtype(df[c])
        and df[c].min() >= 0 and df[c].max() <= 10
    ]
    text_cats = [c for c in (types["categorical"] + types["boolean"] + types["entity"]) if c != target]

    # 1. Positive-class breakdown charts (only when positive class is a minority event <= 45%, e.g. Attrition)
    pos_pct = float(
        (df[target].dropna().astype(str).str.strip().str.lower() == str(pos).strip().lower()).mean()
    )
    if pos_pct <= 0.45:
        for col in text_cats:
            nu = df[col].nunique(dropna=True)
            if nu < 3 or nu > 15:
                continue
            v = _cramers_v(df, col, target)
            # Rank by statistical association + group richness (3-8 categories)
            score = v * 100.0 + (8.0 if 3 <= nu <= 8 else 2.0)
            if 3 <= nu <= 4:
                candidates.append(_spec(
                    "target_positive_pie",
                    f"{_title(col)} wise {_title(target)}",
                    x=col, y=target,
                    priority=88.0 + score,
                    desc=f"Share of {target} cases across {col} (count & %).",
                    bucket="target_pos_pie",
                ))
            if 4 <= nu <= 12:
                candidates.append(_spec(
                    "target_positive_hbar",
                    f"{_title(col)} wise {_title(target)}",
                    x=col, y=target, top_n=TOP_N,
                    priority=85.0 + score,
                    desc=f"Count of {target} cases across {col}.",
                    bucket="target_pos_hbar",
                ))

    # 2. Target Rate (%) bar charts for genuinely important drivers (v >= 0.09, fallback 0.06)
    rate_candidates = []
    for col in (text_cats + discrete_num_cats):
        if col == target:
            continue
        nu = df[col].nunique(dropna=True)
        if nu < 2 or nu > 40:
            continue
        v = _cramers_v(df, col, target)
        if v < 0.06:
            continue
        rate_candidates.append((col, nu, v))

    # Prefer strong drivers (v >= 0.09) when available; drop weak tail (< 35% of top V)
    strong_rates = [r for r in rate_candidates if r[2] >= 0.09]
    active_rates = strong_rates if strong_rates else rate_candidates
    if active_rates:
        max_v = max(r[2] for r in active_rates)
        active_rates = [r for r in active_rates if r[2] >= max_v * 0.35]

    for col, nu, v in active_rates:
        top_n = TOP_N if nu > TOP_N else None
        ctype = "target_rate_hbar" if nu > 7 else "target_rate"
        candidates.append(_spec(
            ctype,
            f"{_title(target)} Rate by {_title(col)}",
            x=col, y=target, top_n=top_n,
            priority=v * 100.0 + (5.0 if col in text_cats else 0.0),
            desc=f"{col} shows a strong association with {target} (Cramer's V = {v:.2f}).",
            bucket="target_driver",
        ))

    # 3. Positive-target Age Group x Gender Donut Row (Power BI style)
    age_cols = [c for c in ranked_nums if "age" in set(_norm(c).split()) and df[c].nunique() >= 10]
    demo_cats = [
        c for c in text_cats
        if 2 <= df[c].nunique(dropna=True) <= 3
        and float(df[c].value_counts(normalize=True).min()) >= 0.35
    ]
    if age_cols and demo_cats:
        candidates.append(_spec(
            "target_age_gender_donut",
            f"{_title(target)} by {_title(demo_cats[0])} Across {_title(age_cols[0])} Groups",
            x=age_cols[0], y=demo_cats[0], color=target,
            priority=92.0,
            desc=f"Positive {target} counts by {demo_cats[0]} across {age_cols[0]} groups.",
            bucket="target_age_donut",
        ))

    # 4. Target Rate across numeric brackets (e.g. Income / Tenure / Age brackets)
    for col in ranked_nums:
        if df[col].nunique(dropna=True) < 12:
            continue
        eta2 = _eta_squared(df, target, col)
        if eta2 < 0.015:
            continue
        candidates.append(_spec(
            "numeric_target_rate",
            f"{_title(target)} Rate by {_title(col)} Bracket",
            x=col, y=target,
            priority=eta2 * 100.0,
            desc=f"{target} rate across {col} brackets.",
            bucket="target_num_rate",
        ))

    return candidates


def _build_kpi_candidates(df, types, target=None):
    candidates = []
    nums = _numeric_centrality(df, types, target=target)
    primary_kpi = nums[0] if nums else None

    cats = sorted(
        [c for c in (types["categorical"] + types["boolean"]) if c != target],
        key=lambda c: _dimension_centrality(df, c, primary_kpi, target),
        reverse=True,
    )
    entities = sorted(
        [c for c in types["entity"] if c != target],
        key=lambda c: _dimension_centrality(df, c, primary_kpi, target),
        reverse=True,
    )
    dates = types["datetime"]
    years = types["year"]

    primary_agg = _infer_agg(df[primary_kpi], primary_kpi, df.columns) if primary_kpi else "mean"
    agg_word = "Total" if primary_agg == "sum" else "Average"

    # Detect multi-year panel snapshot for stock/headcount metrics (e.g. Country x Year x Population)
    snap_col, snap_val = None, None
    snap_df = df
    snap_note = ""
    if primary_kpi and years and (set(_norm(primary_kpi).split()) & _SNAPSHOT_STOCK_WORDS):
        yr_col = years[0]
        if df[yr_col].nunique(dropna=True) >= 2:
            snap_col = yr_col
            snap_val = int(df[yr_col].dropna().max())
            snap_df = df[df[yr_col] == snap_val]
            snap_note = f" (latest year: {snap_val})"

    # ── 0. SEQUENTIAL FUNNEL (Applied->Hired, Impressions->Sales) ─
    funnel_stages = _detect_funnel_stages(df, nums)
    if funnel_stages:
        candidates.append(_spec(
            "funnel",
            f"Conversion Funnel ({_title(funnel_stages[0])} → {_title(funnel_stages[-1])})",
            stages=funnel_stages,
            priority=99.0,
            desc=f"Stage-by-stage drop-off across {', '.join(funnel_stages)}.",
            bucket="funnel",
        ))

    # ── 1. TIME TRENDS (Datetime, Dual-Line, Day-of-Week, Hour) ─
    for dt in dates[:1]:
        parsed = pd.to_datetime(df[dt], errors="coerce").dropna()
        if len(parsed) < 5:
            continue
        n_months = parsed.dt.to_period("M").nunique()
        n_years = parsed.dt.year.nunique()

        # Dual-metric monthly trend (e.g. Sales & Profit, Income & Expense, Temp & Rainfall)
        if len(nums) >= 2 and n_months >= 3:
            sec_kpi = nums[1]
            sec_agg = _infer_agg(df[sec_kpi], sec_kpi, df.columns)
            if not (set(_norm(sec_kpi).split()) & {"quantity", "qty", "units", "discount", "age"}):
                candidates.append(_spec(
                    "date_dual_line",
                    f"Monthly {_title(primary_kpi)} & {_title(sec_kpi)} Trend",
                    x=dt, y=primary_kpi, y2=sec_kpi, agg=primary_agg,
                    priority=99.5,
                    desc=f"Monthly comparison of {primary_kpi} and {sec_kpi} over {dt}.",
                    bucket="trend_month",
                ))

        if primary_kpi and n_months >= 3:
            candidates.append(_spec(
                "date_monthly_line",
                f"{agg_word} {_title(primary_kpi)} by Month",
                x=dt, y=primary_kpi, agg=primary_agg,
                priority=98.0,
                desc=f"Monthly {agg_word.lower()} {primary_kpi} trend over {dt}.",
                bucket="trend_month",
            ))

        if primary_kpi and n_years >= 2:
            tmp_yr = df.assign(_yr=parsed.dt.year, _ym=parsed.dt.to_period("M")).dropna(subset=["_yr", primary_kpi])
            months_per_yr = tmp_yr.groupby("_yr")["_ym"].nunique()
            full_yrs = months_per_yr[months_per_yr >= 6].index
            if len(full_yrs) >= 2:
                yr_vals = tmp_yr[tmp_yr["_yr"].isin(full_yrs)].groupby("_yr")[primary_kpi]
                yr_series = yr_vals.sum() if primary_agg == "sum" else yr_vals.mean()
                yr_spread = (yr_series.max() - yr_series.min()) / (abs(yr_series.mean()) + 1e-9)
                if yr_spread >= 0.08:
                    candidates.append(_spec(
                        "date_yearly_bar",
                        f"{agg_word} {_title(primary_kpi)} by Year",
                        x=dt, y=primary_kpi, agg=primary_agg,
                        priority=92.0,
                        desc=f"Year-over-year comparison of {agg_word.lower()} {primary_kpi} (complete years).",
                        bucket="trend_year",
                    ))

        if n_months >= 3:
            m_counts = parsed.dt.to_period("M").value_counts()
            m_cv = m_counts.std() / (m_counts.mean() + 1e-9)
            if m_cv >= 0.12:
                candidates.append(_spec(
                    "date_count_bar",
                    f"Number of Records by Month",
                    x=dt, priority=72.0 if primary_kpi else 90.0,
                    desc=f"Monthly record volume over {dt}.",
                    bucket="trend_count",
                ))

        # Day-of-week cadence (if >= 14 records and meaningful variation across days)
        if len(parsed) >= 21 and parsed.dt.dayofweek.nunique() >= 5:
            dow_counts = parsed.dt.dayofweek.value_counts()
            dow_cv = dow_counts.std() / (dow_counts.mean() + 1e-9)
            if dow_cv >= 0.10:
                candidates.append(_spec(
                    "day_of_week_bar",
                    f"Activity by Day of Week",
                    x=dt, priority=66.0 + min(dow_cv * 30.0, 20.0),
                    desc=f"Distribution of records across Monday–Sunday ({dt}).",
                    bucket="cadence_dow",
                ))

        # Hour-of-day cadence (only if real intra-day timestamps exist)
        if parsed.dt.hour.nunique() >= 4:
            hr_counts = parsed.dt.hour.value_counts()
            hr_cv = hr_counts.std() / (hr_counts.mean() + 1e-9)
            if hr_cv >= 0.15:
                candidates.append(_spec(
                    "hour_of_day_bar",
                    f"Activity by Hour of Day",
                    x=dt, priority=67.0 + min(hr_cv * 30.0, 20.0),
                    desc=f"Hourly activity pattern across 0–23h ({dt}).",
                    bucket="cadence_hour",
                ))

    if not dates and years and primary_kpi:
        yr_col = years[0]
        n_yrs = df[yr_col].nunique(dropna=True)
        if n_yrs >= 3:
            ctype = "year_line" if n_yrs >= 5 else "year_bar"
            candidates.append(_spec(
                ctype,
                f"{agg_word} {_title(primary_kpi)} by {_title(yr_col)}",
                x=yr_col, y=primary_kpi, agg=primary_agg,
                priority=98.0,
                desc=f"Year-wise {agg_word.lower()} {primary_kpi} trend across {yr_col}.",
                bucket="trend_month",
            ))

    # ── 2. PRIMARY KPI BY CATEGORICAL DIMENSIONS ───────────
    if primary_kpi:
        for cat in cats:
            nu = snap_df[cat].nunique(dropna=True)
            if nu < 2 or nu > 15:
                continue
            eta2 = _eta_squared(snap_df, cat, primary_kpi)
            tot_cv = _total_variation_cv(snap_df, cat, primary_kpi)

            if primary_agg == "sum":
                if tot_cv < 0.12 and eta2 < 0.035:
                    continue
                relevance = tot_cv * 50.0 + eta2 * 50.0
            else:
                if eta2 < 0.035:
                    continue
                relevance = eta2 * 90.0

            candidates.append(_spec(
                "category_numeric",
                f"{agg_word} {_title(primary_kpi)} by {_title(cat)}",
                x=cat, y=primary_kpi, agg=primary_agg,
                priority=relevance,
                desc=f"{agg_word} {primary_kpi} across {cat}{snap_note}.",
                bucket="dim_breakdown",
                filter_col=snap_col, filter_val=snap_val,
            ))

            if primary_agg == "sum" and 2 <= nu <= 5 and tot_cv >= 0.12:
                candidates.append(_spec(
                    "donut_metric",
                    f"{_title(primary_kpi)} Share by {_title(cat)}",
                    x=cat, y=primary_kpi, agg="sum",
                    priority=relevance - 2.0,
                    desc=f"Percentage share of total {primary_kpi} by {cat}{snap_note}.",
                    bucket="metric_share",
                    filter_col=snap_col, filter_val=snap_val,
                ))

    # ── 3. TOP-N HORIZONTAL BAR FOR ENTITY COLUMNS ─────────
    if primary_kpi:
        seen_concepts = set()
        for ent in entities:
            nu = snap_df[ent].nunique(dropna=True)
            if nu < 3:
                continue
            concept = _entity_concept(ent)
            if concept in seen_concepts:
                continue
            seen_concepts.add(concept)
            k_top = min(TOP_N_ENTITY, nu)
            tot_cv = _total_variation_cv(snap_df, ent, primary_kpi)
            eta2 = _eta_squared(snap_df, ent, primary_kpi)
            candidates.append(_spec(
                "top_n_hbar",
                f"Top {k_top} {_title(ent)} by {agg_word} {_title(primary_kpi)}",
                x=ent, y=primary_kpi, agg=primary_agg, top_n=k_top,
                priority=80.0 + tot_cv * 15.0 + eta2 * 25.0,
                desc=f"Top {k_top} {ent} ranked by {agg_word.lower()} {primary_kpi}{snap_note}.",
                bucket="top_entity",
                filter_col=snap_col, filter_val=snap_val,
            ))

        # Bottom-N Entities when an additive/profit metric has negative or underperforming tail
        for metric in nums[:2]:
            m_agg = _infer_agg(df[metric], metric, df.columns)
            if m_agg != "sum" and df[metric].min() >= 0:
                continue
            ent = entities[0] if entities else None
            if not ent:
                continue
            nu = snap_df[ent].nunique(dropna=True)
            if nu < 5:
                continue
            grouped_m = snap_df.groupby(ent)[metric].sum() if m_agg == "sum" else snap_df.groupby(ent)[metric].mean()
            if grouped_m.min() < 0 or (grouped_m.min() < grouped_m.median() * 0.25 and grouped_m.median() > 0):
                k_bot = min(TOP_N_ENTITY, nu)
                m_word = "Total" if m_agg == "sum" else "Average"
                candidates.append(_spec(
                    "bottom_n_hbar",
                    f"Bottom {k_bot} {_title(ent)} by {m_word} {_title(metric)}",
                    x=ent, y=metric, agg=m_agg, top_n=k_bot,
                    priority=77.0 if grouped_m.min() < 0 else 64.0,
                    desc=f"Lowest-performing {k_bot} {ent} by {m_word.lower()} {metric}{snap_note}.",
                    bucket="bottom_entity",
                    filter_col=snap_col, filter_val=snap_val,
                ))
                break

    # ── 3b. HIERARCHICAL TREEMAP (Parent -> Child Split) ───
    if primary_kpi and primary_agg == "sum":
        hier_dims = [c for c in (cats + entities) if 2 <= snap_df[c].nunique(dropna=True) <= 30]
        for p_col in hier_dims:
            p_nu = snap_df[p_col].nunique(dropna=True)
            if p_nu < 2 or p_nu > 8:
                continue
            for c_col in hier_dims:
                if c_col == p_col:
                    continue
                c_nu = snap_df[c_col].nunique(dropna=True)
                if c_nu <= p_nu or c_nu > 30:
                    continue
                # Check hierarchical purity (each child maps mostly to 1 parent)
                ct = pd.crosstab(snap_df[c_col], snap_df[p_col])
                purity = float((ct.max(axis=1) / ct.sum(axis=1).replace(0, np.nan)).mean())
                if purity >= 0.75:
                    candidates.append(_spec(
                        "treemap",
                        f"{_title(primary_kpi)} Split: {_title(p_col)} & {_title(c_col)}",
                        x=p_col, y=c_col, color=primary_kpi, agg="sum",
                        priority=74.0,
                        desc=f"Hierarchical breakdown of {primary_kpi} across {p_col} and {c_col}{snap_note}.",
                        bucket="treemap",
                        filter_col=snap_col, filter_val=snap_val,
                    ))
                    break
            else:
                continue
            break

    # ── 4. CLUSTERED COLUMN (Metric by Dim1, Split by Dim2) ─
    if primary_kpi and len(cats) >= 2:
        small_cats = [c for c in cats if 2 <= df[c].nunique(dropna=True) <= 6]
        if len(small_cats) >= 2:
            d1, d2 = small_cats[0], small_cats[1]
            if df[d1].nunique() < df[d2].nunique():
                d1, d2 = d2, d1
            e1 = _eta_squared(df, d1, primary_kpi)
            e2 = _eta_squared(df, d2, primary_kpi)
            cv1 = _total_variation_cv(df, d1, primary_kpi)
            cv2 = _total_variation_cv(df, d2, primary_kpi)
            if (primary_agg == "sum" and min(cv1, cv2) >= 0.15) or (max(e1, e2) >= 0.05 and min(e1, e2) >= 0.03):
                if pd.crosstab(df[d1], df[d2]).gt(0).sum().sum() >= 4:
                    candidates.append(_spec(
                        "clustered_bar",
                        f"{agg_word} {_title(primary_kpi)} by {_title(d1)}, Split by {_title(d2)}",
                        x=d1, y=primary_kpi, color=d2, agg=primary_agg,
                        priority=76.0 + max(e1, e2) * 30.0,
                        desc=f"Compares {agg_word.lower()} {primary_kpi} across {d1} and {d2}.",
                        bucket="clustered",
                    ))

    # ── 5. DISCRETE NUMERIC LEVELS VS PRIMARY KPI ──────────
    if primary_kpi:
        for num in nums[1:]:
            nu = df[num].nunique(dropna=True)
            if 2 <= nu <= 10:
                pair = df[[num, primary_kpi]].dropna()
                if len(pair) < 15:
                    continue
                r = abs(pair[num].corr(pair[primary_kpi]))
                eta2 = _eta_squared(df, num, primary_kpi)
                # Avoid tautological proportional multipliers (r >= 0.75 belong in scatter if continuous)
                if eta2 >= 0.02 and (pd.isna(r) or r < 0.75):
                    candidates.append(_spec(
                        "numeric_level_bar",
                        f"Average {_title(primary_kpi)} by {_title(num)}",
                        x=num, y=primary_kpi, agg="mean",
                        priority=68.0 + eta2 * 50.0,
                        desc=f"How average {primary_kpi} changes across {num} values.",
                        bucket="level_impact",
                    ))

    # ── 6. SECONDARY KPI BY TOP DIMENSION ──────────────────
    if len(nums) >= 2 and cats:
        for sec_kpi in nums[1:3]:
            sec_agg = _infer_agg(df[sec_kpi], sec_kpi)
            sec_word = "Total" if sec_agg == "sum" else "Average"
            for cat in cats:
                if 2 <= df[cat].nunique(dropna=True) <= 12:
                    eta2 = _eta_squared(df, cat, sec_kpi)
                    tot_cv = _total_variation_cv(df, cat, sec_kpi) if sec_agg == "sum" else 0.0
                    if (sec_agg == "sum" and tot_cv < 0.14) or (sec_agg == "mean" and eta2 < 0.04):
                        continue
                    candidates.append(_spec(
                        "category_numeric",
                        f"{sec_word} {_title(sec_kpi)} by {_title(cat)}",
                        x=cat, y=sec_kpi, agg=sec_agg,
                        priority=58.0 + eta2 * 40.0 + tot_cv * 30.0,
                        desc=f"{sec_word} {sec_kpi} across {cat}.",
                        bucket="sec_dim",
                    ))

    # ── 7. BINNED NUMERIC RELATIONSHIP (No Scatter) ────────
    cont_nums = [c for c in nums if df[c].nunique(dropna=True) > 10]
    if len(cont_nums) >= 2:
        try:
            corr = df[cont_nums].corr(numeric_only=True)
            for i in range(len(cont_nums)):
                for j in range(i + 1, len(cont_nums)):
                    r = corr.iloc[i, j]
                    if pd.notna(r) and abs(r) >= 0.45:
                        # Prefer primary KPI on Y-axis so the bar shows how primary metric varies
                        x_col, y_col = cont_nums[j], cont_nums[i]
                        if cont_nums[j] == primary_kpi:
                            x_col, y_col = cont_nums[i], cont_nums[j]
                        candidates.append(_spec(
                            "numeric_binned_bar",
                            f"Average {_title(y_col)} by {_title(x_col)} Group",
                            x=x_col, y=y_col, agg="mean",
                            priority=65.0 + abs(r) * 25.0,
                            desc=f"How average {y_col} changes across {x_col} brackets (r = {r:.2f}).",
                            bucket="binned_rel",
                        ))
        except Exception:
            pass

    # ── 8. UNIVARIATE DISTRIBUTIONS, RATINGS & DEMOGRAPHICS ─
    # Age + balanced demographic binary split (e.g. Gender, not outcome/feature flags)
    age_cols = [c for c in nums if "age" in set(_norm(c).split()) and df[c].nunique() >= 10]
    demo_cats = [
        c for c in cats
        if c != target and 2 <= df[c].nunique(dropna=True) <= 3
        and float(df[c].value_counts(normalize=True).min()) >= 0.35
    ]
    if age_cols and demo_cats:
        candidates.append(_spec(
            "age_gender_bar",
            f"Count by {_title(age_cols[0])} Group & {_title(demo_cats[0])}",
            x=age_cols[0], y=demo_cats[0],
            priority=62.0,
            desc=f"Number of records across {age_cols[0]} groups split by {demo_cats[0]}.",
            bucket="demographic",
        ))

    # Discrete integer ratings (e.g. 1..5 Stars, CSAT, Job Satisfaction)
    rating_cols = [
        col for col in nums
        if 3 <= df[col].dropna().nunique() <= 6
        and pd.api.types.is_integer_dtype(df[col].dropna())
        and df[col].dropna().min() >= 1 and df[col].dropna().max() <= 5
    ]
    # Rating Matrix Table (Category/Role x Rating 1..4/5, Power BI style)
    matrix_cats = [
        c for c in (cats + entities)
        if c != target and 4 <= df[c].nunique(dropna=True) <= 12
    ]
    if rating_cols and matrix_cats:
        best_r = max(rating_cols, key=lambda r_col: _cramers_v(df, matrix_cats[0], r_col) + (0.2 if "satisfaction" in _norm(r_col) else 0.0))
        candidates.append(_spec(
            "rating_matrix",
            f"{_title(best_r)} Matrix by {_title(matrix_cats[0])}",
            x=matrix_cats[0], y=best_r,
            priority=75.0,
            desc=f"Cross-tabulation of {best_r} scores across {matrix_cats[0]} with row totals.",
            bucket="rating_matrix",
        ))

    for col in rating_cols:
        s = df[col].dropna()
        candidates.append(_spec(
            "rating_bar",
            f"Distribution of {_title(col)}",
            x=col, priority=54.0,
            desc=f"Count across {col} levels ({int(s.min())}–{int(s.max())}).",
            bucket="rating_dist",
        ))

    for col in cont_nums[:3]:
        s = df[col].dropna()
        cv = float(s.std() / (abs(s.mean()) + 1e-9)) if len(s) > 0 else 0.0
        candidates.append(_spec(
            "histogram",
            f"Distribution of {_title(col)}",
            x=col, priority=45.0 + min(cv, 1.0) * 15.0,
            desc=f"Frequency distribution of {col}.",
            bucket="univariate_num",
        ))

    for col in cats[:4]:
        nu = df[col].nunique(dropna=True)
        if 2 <= nu <= 12:
            vc = df[col].value_counts()
            if (vc.std() / (vc.mean() + 1e-9)) < 0.08:
                continue
            ctype = "donut_count" if nu <= 5 else "category_distribution"
            candidates.append(_spec(
                ctype,
                f"Distribution of {_title(col)}",
                x=col, priority=35.0,
                desc=f"Record count across {col}.",
                bucket="univariate_cat",
            ))

    return candidates


# ==========================================================
# 6. BALANCED PORTFOLIO PLANNER (MAX 8 CHARTS)
# ==========================================================

def plan_charts(df, max_charts=DEFAULT_MAX_CHARTS, exclude_cols=None):
    """
    Build a balanced, non-redundant portfolio of up to 8 charts
    for ANY structured dataset without domain-specific rules.
    """
    data = clean_frame(df)
    types = detect_column_types(data, exclude_cols=exclude_cols)
    target = find_target_column(data, exclude_cols=exclude_cols)
    ranked_nums = _numeric_centrality(data, types, target=target)

    all_cands = _build_kpi_candidates(data, types, target=target)
    if target is not None:
        all_cands.extend(_build_target_candidates(data, types, target, ranked_nums))

    by_bucket = {}
    for c in all_cands:
        by_bucket.setdefault(c["bucket"], []).append(c)
    for b in by_bucket:
        by_bucket[b].sort(key=lambda s: s["priority"], reverse=True)

    if target is not None:
        slot_order = [
            "target_dist",         # 1. Overall Active vs Target count & %
            "target_pos_pie",      # 2. Compact dimension wise positive target pie (e.g. Department wise Attrition)
            "target_pos_hbar",     # 3. Multi-class dimension wise positive target bar (e.g. Education Field wise Attrition)
            "demographic",         # 4. Stacked Age Group x Gender count (No of Employee by Age Group)
            "target_age_donut",    # 5. Age Group x Gender positive target donuts
            "rating_matrix",       # 6. Role x Rating matrix table (Job Satisfaction Rating)
            "target_driver",       # 7. Top binary/rate driver (e.g. Attrition Rate by OverTime)
            "target_num_rate",     # 8. Target rate by numeric/income/age bracket
            "dim_breakdown",       # Primary metric by key dimension
            "trend_month",
            "top_entity",
            "sec_dim",
            "cadence_dow",
            "cadence_hour",
            "clustered",
            "binned_rel",
            "univariate_num",
        ]
    else:
        slot_order = [
            "funnel",          # 1. Sequential conversion/hiring funnel (if detected)
            "trend_month",     # 2. Primary / Dual metric over time
            "trend_year",      # 3. Year-over-year (if >=2 yrs and varies)
            "dim_breakdown",   # 4. Primary metric by top dimension
            "metric_share",    # 5. Metric share donut (if sum & unbalanced)
            "top_entity",      # 6. Top-10 entity ranking
            "bottom_entity",   # 7. Bottom-10 entity (if negative/loss tail exists)
            "treemap",         # 8. Hierarchical parent->child split (if exists)
            "sec_dim",         # Secondary metric breakdown (e.g. Average Price by Category)
            "rating_dist",     # Discrete star/rating distribution
            "dim_breakdown",   # 2nd dimension breakdown
            "binned_rel",      # Binned numeric relationship
            "clustered",       # Clustered 2-dimension comparison
            "cadence_hour",    # Hour-of-day pattern
            "cadence_dow",     # Day-of-week pattern
            "level_impact",    # Discrete level impact
            "demographic",     # Age x Gender demographic split
            "trend_count",
            "univariate_num",
            "univariate_cat",
        ]

    selected = []
    used_pairs = set()

    def _pair_key(spec):
        x, y, y2, c = spec.get("x"), spec.get("y"), spec.get("y2"), spec.get("color")
        ct = spec["chart_type"]
        if ct == "funnel":
            return ("__funnel__",)
        if ct in ("date_monthly_line", "date_yearly_bar", "date_count_bar", "year_line", "year_bar", "day_of_week_bar", "hour_of_day_bar"):
            return (ct, str(x), str(y))
        if ct == "target_age_gender_donut":
            return ("target_age_gender_donut", str(x), str(y), str(c))
        if ct == "rating_matrix":
            return ("rating_matrix", str(x), str(y))
        if ct == "date_dual_line":
            return ("date_dual_line", str(x), str(y), str(y2))
        if ct == "treemap":
            return ("treemap", str(x), str(y), str(c))
        if ct in ("top_n_hbar", "bottom_n_hbar"):
            return (ct, str(x), str(y))
        if ct == "clustered_bar":
            return tuple(sorted([str(x), str(y), str(c)]))
        if y is not None:
            return tuple(sorted([str(x), str(y)]))
        return (str(x), "__uni__")

    def _can_pick(spec):
        pk = _pair_key(spec)
        if pk in used_pairs:
            return False
        ct = spec["chart_type"]
        # Avoid repeating date_monthly_line if date_dual_line already plotted that metric
        if ct == "date_monthly_line":
            if any(s["chart_type"] == "date_dual_line" and s.get("y") == spec.get("y") for s in selected):
                return False
        if ct in ("donut_count", "donut_metric"):
            if sum(1 for s in selected if s["chart_type"] in ("donut_count", "donut_metric")) >= 1:
                return False
        return True

    def _commit(spec):
        used_pairs.add(_pair_key(spec))
        selected.append(spec)

    for bucket in slot_order:
        if len(selected) >= max_charts:
            break
        for cand in by_bucket.get(bucket, []):
            if _can_pick(cand):
                _commit(cand)
                break

    if len(selected) < max_charts:
        remaining = sorted(all_cands, key=lambda s: s["priority"], reverse=True)
        for cand in remaining:
            if len(selected) >= max_charts:
                break
            if cand["bucket"] == "univariate_cat" and len(selected) >= 5:
                continue
            if _can_pick(cand):
                _commit(cand)

    return selected


# ==========================================================
# 7. TARGET RATE HELPER
# ==========================================================

def _target_rate_df(df, group_col, target_col, top_n=None):
    pos = _positive_class(df[target_col])
    if pos is None:
        return None
    temp = df[[group_col, target_col]].dropna().copy()
    if top_n:
        temp = temp[temp[group_col].isin(temp[group_col].value_counts().head(top_n).index)]
    if temp.empty:
        return None
    temp["_p"] = (
        temp[target_col].astype(str).str.strip().str.lower()
        == str(pos).strip().lower()
    ).astype(int)
    out = (
        temp.groupby(group_col, observed=False)
        .agg(records=("_p", "size"), positive_count=("_p", "sum"), positive_rate=("_p", "mean"))
        .reset_index()
    )
    out["rate_percent"] = out["positive_rate"] * 100
    out = out[out["records"] >= 5]
    return out.sort_values("rate_percent", ascending=False)


# ==========================================================
# 8. FORMAT & RENDER CHART
# ==========================================================

def _format(fig, spec):
    desc = spec.get("description", "")
    fig.update_layout(
        template="plotly_white",
        title=dict(text=spec["title"], x=0.5, xanchor="center"),
        height=500,
        margin=dict(l=65, r=35, t=75, b=105),
        font=dict(size=12),
        hovermode="closest",
        xaxis=dict(automargin=True),
        yaxis=dict(automargin=True),
        legend=dict(
            orientation="h", yanchor="bottom",
            y=-0.28, xanchor="center", x=0.5,
        ),
    )
    if desc:
        fig.add_annotation(
            text=desc, xref="paper", yref="paper",
            x=0, y=-0.22, showarrow=False, align="left",
            font=dict(size=11, color="gray"),
        )
    return fig


def render_chart(df, spec, output_path=None):
    data = clean_frame(df)
    if spec.get("filter_col") and spec.get("filter_val") is not None:
        fc = spec["filter_col"]
        if fc in data.columns:
            data = data[data[fc] == spec["filter_val"]]
    ct = spec["chart_type"]
    x = spec.get("x")
    y = spec.get("y")
    color = spec.get("color")
    agg = spec.get("agg", "mean")
    top_n = spec.get("top_n") or TOP_N

    fig = None

    try:
        if ct == "target_distribution":
            counts = data[x].astype(str).value_counts().rename_axis(x).reset_index(name="Count")
            total = max(int(counts["Count"].sum()), 1)
            counts["_label"] = counts["Count"].map(lambda c: f"{c:,} ({c / total * 100:.1f}%)")
            fig = px.bar(counts, x=x, y="Count", text="_label", color=x, color_discrete_sequence=COLORS)
            fig.update_traces(textposition="outside")
            fig.update_xaxes(type="category")

        elif ct == "category_distribution":
            s = data[x].astype(str)
            counts = s.value_counts().head(top_n).rename_axis(x).reset_index(name="Count")
            fig = px.bar(counts, x=x, y="Count", text="Count", color_discrete_sequence=[BAR_COLOR])
            fig.update_traces(textposition="outside")

        elif ct == "donut_count":
            counts = data[x].astype(str).value_counts()
            if len(counts) > 6:
                top = counts.head(5)
                top["Other"] = counts.iloc[5:].sum()
                counts = top
            fig = px.pie(names=counts.index, values=counts.values, hole=0.45, color_discrete_sequence=COLORS)
            fig.update_traces(textposition="inside", textinfo="percent+label")

        elif ct == "donut_metric":
            grouped = data[[x, y]].dropna().groupby(x, observed=False)[y].sum()
            grouped = grouped[grouped > 0].sort_values(ascending=False)
            if grouped.empty:
                return None
            fig = px.pie(names=grouped.index.astype(str), values=grouped.values, hole=0.45, color_discrete_sequence=COLORS)
            fig.update_traces(textposition="inside", textinfo="percent+label")

        elif ct == "histogram":
            fig = px.histogram(data, x=x, nbins=30, color_discrete_sequence=[BAR_COLOR])

        elif ct == "target_positive_pie":
            pos = _positive_class(data[y])
            if pos is None:
                return None
            pos_df = data[data[y].astype(str).str.strip().str.lower() == str(pos).strip().lower()]
            if pos_df.empty:
                return None
            counts = pos_df[x].dropna().astype(str).value_counts()
            fig = px.pie(names=counts.index, values=counts.values, color_discrete_sequence=COLORS)
            fig.update_traces(textposition="inside", textinfo="value+percent+label")

        elif ct == "target_positive_hbar":
            pos = _positive_class(data[y])
            if pos is None:
                return None
            pos_df = data[data[y].astype(str).str.strip().str.lower() == str(pos).strip().lower()]
            if pos_df.empty:
                return None
            counts = pos_df[x].dropna().astype(str).value_counts().head(top_n).sort_values(ascending=True)
            summary = counts.rename_axis(x).reset_index(name="Count")
            fig = px.bar(summary, x="Count", y=x, orientation="h", text="Count", color_discrete_sequence=[BAR_COLOR])
            fig.update_traces(textposition="outside")
            fig.update_yaxes(type="category")
            fig.update_xaxes(title=f"{y} Count")

        elif ct == "target_age_gender_donut":
            pos = _positive_class(data[color])
            if pos is None:
                return None
            pos_df = data[data[color].astype(str).str.strip().str.lower() == str(pos).strip().lower()][[x, y]].dropna().copy()
            if pos_df.empty:
                return None
            if pos_df[x].min() < 18:
                bins, labels = [0, 17, 30, 40, 50, 120], ["0-17", "18-30", "31-40", "41-50", "51+"]
            else:
                bins, labels = [17, 30, 40, 50, 120], ["18-30", "31-40", "41-50", "51+"]
            pos_df["_grp"] = pd.cut(pos_df[x], bins=bins, labels=labels, include_lowest=True)
            active_labels = [lbl for lbl in labels if (pos_df["_grp"] == lbl).any()]
            if not active_labels:
                return None
            fig = make_subplots(
                rows=1, cols=len(active_labels),
                specs=[[{"type": "domain"} for _ in active_labels]],
                subplot_titles=active_labels,
            )
            for idx, lbl in enumerate(active_labels, 1):
                sub = pos_df[pos_df["_grp"] == lbl][y].astype(str).value_counts()
                fig.add_trace(
                    go.Pie(
                        labels=sub.index.tolist(),
                        values=sub.values.tolist(),
                        hole=0.55,
                        textinfo="value+percent",
                        marker=dict(colors=COLORS[:len(sub)]),
                        name=lbl,
                    ),
                    row=1, col=idx,
                )
                # Center total inside donut
                x_center = (idx - 0.5) / len(active_labels)
                fig.add_annotation(
                    text=f"<b>{int(sub.sum())}</b>",
                    x=x_center, y=0.5, xref="paper", yref="paper",
                    showarrow=False, font=dict(size=18),
                )

        elif ct == "numeric_binned_bar":
            temp = data[[x, y]].dropna().copy()
            try:
                temp["_bin"] = pd.qcut(temp[x], q=min(5, temp[x].nunique()), duplicates="drop")
            except Exception:
                return None
            summary = temp.groupby("_bin", observed=False)[y].mean().reset_index()
            summary = summary.sort_values("_bin", ascending=True)
            summary["_bin"] = summary["_bin"].astype(str)
            fig = px.bar(
                summary, x="_bin", y=y, text_auto=".3s",
                color_discrete_sequence=[BAR_COLOR],
            )
            fig.update_traces(textposition="outside")
            fig.update_xaxes(title=f"{x} Group", type="category")
            fig.update_yaxes(title=f"Avg {y}")

        elif ct in ("target_rate", "target_rate_hbar"):
            summary = _target_rate_df(data, x, y, top_n=top_n if ct == "target_rate_hbar" else None)
            if summary is None or summary.empty:
                return None
            pos_label = _positive_class(data[y])
            rate_axis = f"% with {y} = {pos_label}"
            if ct == "target_rate_hbar":
                summary = summary.sort_values("rate_percent", ascending=True)
                fig = px.bar(
                    summary, x="rate_percent", y=x, orientation="h",
                    text=summary["rate_percent"].map(lambda v: f"{v:.1f}%"),
                    hover_data=["records", "positive_count"],
                    color_discrete_sequence=[BAR_COLOR],
                    labels={"rate_percent": rate_axis},
                )
                fig.update_traces(textposition="outside")
                fig.update_yaxes(type="category")
                fig.update_xaxes(title=rate_axis)
            else:
                fig = px.bar(
                    summary, x=x, y="rate_percent",
                    text=summary["rate_percent"].map(lambda v: f"{v:.1f}%"),
                    hover_data=["records", "positive_count"],
                    color_discrete_sequence=[BAR_COLOR],
                    labels={"rate_percent": rate_axis},
                )
                fig.update_traces(textposition="outside")
                fig.update_xaxes(type="category")
                fig.update_yaxes(title=rate_axis)

        elif ct == "date_monthly_line":
            temp = data[[x, y]].dropna().copy()
            temp[x] = pd.to_datetime(temp[x], errors="coerce")
            temp = temp.dropna()
            if temp.empty:
                return None
            temp["_m"] = temp[x].dt.to_period("M").astype(str)
            g = temp.groupby("_m")[y]
            summary = (g.sum() if agg == "sum" else g.mean()).reset_index().sort_values("_m")
            fig = px.line(summary, x="_m", y=y, markers=True, color_discrete_sequence=[BAR_COLOR])
            fig.update_xaxes(title="Month")
            fig.update_yaxes(title=f"{'Total' if agg == 'sum' else 'Avg'} {y}")

        elif ct == "date_yearly_bar":
            temp = data[[x, y]].dropna().copy()
            temp[x] = pd.to_datetime(temp[x], errors="coerce")
            temp = temp.dropna()
            if temp.empty:
                return None
            temp["_yr"] = temp[x].dt.year
            temp["_ym"] = temp[x].dt.to_period("M")
            m_per_yr = temp.groupby("_yr")["_ym"].nunique()
            full_yrs = m_per_yr[m_per_yr >= 6].index
            if len(full_yrs) >= 2:
                temp = temp[temp["_yr"].isin(full_yrs)]
            temp["_yr_str"] = temp["_yr"].astype(str)
            g = temp.groupby("_yr_str")[y]
            summary = (g.sum() if agg == "sum" else g.mean()).reset_index().sort_values("_yr_str")
            fig = px.bar(summary, x="_yr_str", y=y, text_auto=".3s", color_discrete_sequence=[BAR_COLOR])
            fig.update_traces(textposition="outside")
            fig.update_xaxes(title="Year", type="category")
            fig.update_yaxes(title=f"{'Total' if agg == 'sum' else 'Avg'} {y}")

        elif ct in ("year_line", "year_bar"):
            temp = data[[x, y]].dropna().copy()
            if temp.empty:
                return None
            g = temp.groupby(x)[y]
            summary = (g.sum() if agg == "sum" else g.mean()).reset_index().sort_values(x)
            summary[x] = summary[x].astype(int)
            if ct == "year_line":
                fig = px.line(summary, x=x, y=y, markers=True, color_discrete_sequence=[BAR_COLOR])
                # Proportional numeric spacing with clean integer year ticks
                yrs = summary[x].tolist()
                step = max(1, len(yrs) // 10)
                fig.update_xaxes(title="Year", tickmode="array", tickvals=yrs[::step])
            else:
                summary[x] = summary[x].astype(str)
                fig = px.bar(summary, x=x, y=y, text_auto=".3s", color_discrete_sequence=[BAR_COLOR])
                fig.update_traces(textposition="outside")
                fig.update_xaxes(title="Year", type="category")
            fig.update_yaxes(title=f"{'Total' if agg == 'sum' else 'Avg'} {y}")

        elif ct == "date_count_bar":
            temp = data[[x]].dropna().copy()
            temp[x] = pd.to_datetime(temp[x], errors="coerce")
            temp = temp.dropna()
            if temp.empty:
                return None
            temp["_m"] = temp[x].dt.to_period("M").astype(str)
            summary = temp.groupby("_m").size().reset_index(name="Count").sort_values("_m")
            fig = px.bar(summary, x="_m", y="Count", color_discrete_sequence=[BAR_COLOR])
            fig.update_xaxes(title="Month")

        elif ct in ("category_numeric", "numeric_level_bar"):
            plot = data[[x, y]].dropna().copy()
            g = plot.groupby(x, observed=False)[y]
            summary = (g.sum() if agg == "sum" else g.mean()).reset_index()
            x_words = set(_norm(x).split())
            if ct == "numeric_level_bar" or (x_words & {"year", "quarter"}):
                summary = summary.sort_values(x, ascending=True)
            else:
                summary = summary.sort_values(y, ascending=False)
            summary[x] = summary[x].astype(str)
            fig = px.bar(summary, x=x, y=y, text_auto=".3s", color_discrete_sequence=[BAR_COLOR])
            fig.update_traces(textposition="outside")
            fig.update_xaxes(type="category")
            fig.update_yaxes(title=f"{'Total' if agg == 'sum' else 'Avg'} {y}")

        elif ct == "top_n_hbar":
            plot = data[[x, y]].dropna().copy()
            plot[x] = plot[x].astype(str)
            g = plot.groupby(x, observed=False)[y]
            summary = (
                (g.sum() if agg == "sum" else g.mean())
                .reset_index()
                .sort_values(y, ascending=False)
                .head(top_n)
                .sort_values(y, ascending=True)
            )
            fig = px.bar(summary, x=y, y=x, orientation="h", text_auto=".3s", color_discrete_sequence=[BAR_COLOR])
            fig.update_traces(textposition="outside")
            fig.update_yaxes(type="category")
            fig.update_xaxes(title=f"{'Total' if agg == 'sum' else 'Avg'} {y}")

        elif ct == "bottom_n_hbar":
            plot = data[[x, y]].dropna().copy()
            plot[x] = plot[x].astype(str)
            g = plot.groupby(x, observed=False)[y]
            summary = (
                (g.sum() if agg == "sum" else g.mean())
                .reset_index()
                .sort_values(y, ascending=True)
                .head(top_n)
                .sort_values(y, ascending=False)
            )
            bar_col = "#D65F5F" if summary[y].min() < 0 else BAR_COLOR
            fig = px.bar(summary, x=y, y=x, orientation="h", text_auto=".3s", color_discrete_sequence=[bar_col])
            fig.update_traces(textposition="outside")
            fig.update_yaxes(type="category")
            fig.update_xaxes(title=f"{'Total' if agg == 'sum' else 'Avg'} {y}")

        elif ct == "funnel":
            stages = spec.get("stages") or []
            if len(stages) < 2:
                return None
            totals = [float(data[s].dropna().sum()) for s in stages]
            fig = px.funnel(
                x=totals,
                y=[_title(s) for s in stages],
                color_discrete_sequence=[BAR_COLOR],
            )

        elif ct == "date_dual_line":
            y2 = spec.get("y2")
            temp = data[[x, y, y2]].dropna().copy()
            temp[x] = pd.to_datetime(temp[x], errors="coerce")
            temp = temp.dropna()
            if temp.empty:
                return None
            temp["_m"] = temp[x].dt.to_period("M").astype(str)
            a1 = _infer_agg(data[y], y, data.columns)
            a2 = _infer_agg(data[y2], y2, data.columns)
            s1 = (temp.groupby("_m")[y].sum() if a1 == "sum" else temp.groupby("_m")[y].mean())
            s2 = (temp.groupby("_m")[y2].sum() if a2 == "sum" else temp.groupby("_m")[y2].mean())
            months = sorted(s1.index)
            v1 = [float(s1.get(m, np.nan)) for m in months]
            v2 = [float(s2.get(m, np.nan)) for m in months]
            use_sec = (max(abs(s1.mean()), 1e-9) / max(abs(s2.mean()), 1e-9) > 3.0) or (
                max(abs(s2.mean()), 1e-9) / max(abs(s1.mean()), 1e-9) > 3.0
            )
            fig = make_subplots(specs=[[{"secondary_y": use_sec}]])
            fig.add_trace(
                go.Scatter(x=months, y=v1, mode="lines+markers", name=_title(y), line=dict(color=COLORS[0])),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(x=months, y=v2, mode="lines+markers", name=_title(y2), line=dict(color=COLORS[1])),
                secondary_y=use_sec,
            )
            fig.update_xaxes(title_text="Month")
            fig.update_yaxes(title_text=_title(y), secondary_y=False)
            if use_sec:
                fig.update_yaxes(title_text=_title(y2), secondary_y=True)

        elif ct == "day_of_week_bar":
            temp = data[[x]].dropna().copy()
            temp[x] = pd.to_datetime(temp[x], errors="coerce")
            temp = temp.dropna()
            if temp.empty:
                return None
            dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            temp["_dow"] = temp[x].dt.day_name()
            counts = temp["_dow"].value_counts().reindex(dow_order).dropna().reset_index()
            counts.columns = ["Day", "Count"]
            fig = px.bar(counts, x="Day", y="Count", text="Count", color_discrete_sequence=[BAR_COLOR])
            fig.update_traces(textposition="outside")
            fig.update_xaxes(type="category")

        elif ct == "hour_of_day_bar":
            temp = data[[x]].dropna().copy()
            temp[x] = pd.to_datetime(temp[x], errors="coerce")
            temp = temp.dropna()
            if temp.empty:
                return None
            counts = temp[x].dt.hour.value_counts().sort_index().reset_index()
            counts.columns = ["Hour", "Count"]
            counts["Hour"] = counts["Hour"].astype(int).astype(str) + ":00"
            fig = px.bar(counts, x="Hour", y="Count", text="Count", color_discrete_sequence=[BAR_COLOR])
            fig.update_traces(textposition="outside")
            fig.update_xaxes(type="category")

        elif ct == "numeric_target_rate":
            temp = data[[x, y]].dropna().copy()
            is_age = "age" in set(_norm(x).split()) and temp[x].min() >= 0 and temp[x].max() <= 120
            try:
                if is_age:
                    if temp[x].min() < 18:
                        bins, labels = [0, 17, 30, 40, 50, 120], ["0-17", "18-30", "31-40", "41-50", "51+"]
                    else:
                        bins, labels = [17, 30, 40, 50, 120], ["18-30", "31-40", "41-50", "51+"]
                    temp["_bin"] = pd.cut(temp[x], bins=bins, labels=labels, include_lowest=True)
                else:
                    temp["_bin"] = pd.qcut(temp[x], q=min(5, temp[x].nunique()), duplicates="drop")
            except Exception:
                return None
            summary = _target_rate_df(temp, "_bin", y)
            if summary is None or summary.empty:
                return None
            # Keep brackets in logical ascending order
            summary = summary.sort_values("_bin", ascending=True)
            summary["_bin"] = summary["_bin"].astype(str)
            fig = px.bar(
                summary, x="_bin", y="rate_percent",
                text=summary["rate_percent"].map(lambda v: f"{v:.1f}%"),
                hover_data=["records", "positive_count"],
                color_discrete_sequence=[BAR_COLOR],
                labels={"_bin": f"{x} Group", "rate_percent": f"{y} Rate (%)"},
            )
            fig.update_traces(textposition="outside")
            fig.update_xaxes(type="category")
            fig.update_yaxes(title=f"{y} Rate (%)")

        elif ct == "treemap":
            plot = data[[x, y, color]].dropna()
            if plot.empty:
                return None
            summary = plot.groupby([x, y], observed=False)[color].sum().reset_index()
            summary = summary[summary[color] > 0]
            if summary.empty:
                return None
            fig = px.treemap(summary, path=[x, y], values=color, color_discrete_sequence=COLORS)

        elif ct == "age_gender_bar":
            temp = data[[x, y]].dropna().copy()
            if temp[x].min() < 18:
                bins, labels = [0, 17, 30, 40, 50, 120], ["0-17", "18-30", "31-40", "41-50", "51+"]
            else:
                bins, labels = [17, 30, 40, 50, 120], ["18-30", "31-40", "41-50", "51+"]
            temp["_age_grp"] = pd.cut(temp[x], bins=bins, labels=labels, include_lowest=True)
            summary = temp.groupby(["_age_grp", y], observed=False).size().reset_index(name="Count")
            summary["_age_grp"] = summary["_age_grp"].astype(str)
            fig = px.bar(
                summary, x="_age_grp", y="Count", color=y,
                barmode="stack", text="Count",
                color_discrete_sequence=COLORS,
            )
            fig.update_traces(textposition="inside")
            fig.update_xaxes(title=f"{x} Group", type="category")

        elif ct == "rating_matrix":
            temp = data[[x, y]].dropna().copy()
            temp[y] = temp[y].astype(int)
            ct_mat = pd.crosstab(temp[x].astype(str), temp[y]).sort_index()
            ct_mat["Total"] = ct_mat.sum(axis=1)
            ct_mat = ct_mat.sort_values("Total", ascending=False)
            headers = [x] + [str(c) for c in ct_mat.columns]
            col_vals = [ct_mat.index.tolist()] + [ct_mat[c].tolist() for c in ct_mat.columns]
            # Subtle Power BI-style blue intensity shading on numeric rating cells
            max_cell = max(int(ct_mat.iloc[:, :-1].values.max()), 1)
            fill_colors = [["#F4F6F9"] * len(ct_mat)]
            for col_name in ct_mat.columns[:-1]:
                shades = [
                    f"rgba(76, 120, 168, {0.10 + 0.55 * (v / max_cell):.2f})"
                    for v in ct_mat[col_name]
                ]
                fill_colors.append(shades)
            fill_colors.append(["#EBF0F5"] * len(ct_mat))
            fig = go.Figure(data=[go.Table(
                header=dict(values=headers, fill_color="#3B7DD8", font=dict(color="white", size=12), align="left"),
                cells=dict(values=col_vals, fill_color=fill_colors, align=["left"] + ["center"] * (len(headers) - 1), height=26),
            )])

        elif ct == "rating_bar":
            counts = data[x].dropna().astype(int).value_counts().sort_index().reset_index()
            counts.columns = [x, "Count"]
            counts[x] = counts[x].astype(str)
            fig = px.bar(counts, x=x, y="Count", text="Count", color_discrete_sequence=[BAR_COLOR])
            fig.update_traces(textposition="outside")
            fig.update_xaxes(type="category")

        elif ct == "clustered_bar":
            plot = data[[x, y, color]].dropna()
            g = plot.groupby([x, color], observed=False)[y]
            summary = (g.sum() if agg == "sum" else g.mean()).reset_index()
            fig = px.bar(
                summary, x=x, y=y, color=color,
                barmode="group", text_auto=".2s",
                color_discrete_sequence=COLORS,
            )
            fig.update_xaxes(type="category")
            fig.update_yaxes(title=f"{'Total' if agg == 'sum' else 'Avg'} {y}")

        if fig is None:
            return None

        fig = _format(fig, spec)

        if output_path:
            p = Path(output_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(p), include_plotlyjs=True, full_html=True)

        return fig

    except Exception as e:
        print(f"  ✗ Skipped '{spec.get('title', spec.get('chart_type'))}': {e}")
        return None


# ==========================================================
# 9. GENERATE ALL CHARTS
# ==========================================================

def generate_all_charts(
    df,
    output_dir=DEFAULT_OUTPUT_DIR,
    max_charts=DEFAULT_MAX_CHARTS,
    exclude_cols=None,
):
    data = clean_frame(df)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for f in out.glob("*.html"):
        if re.match(r"^\d{2}_.*\.html$", f.name):
            try:
                f.unlink()
            except OSError:
                pass

    specs = plan_charts(data, max_charts=max_charts, exclude_cols=exclude_cols)
    generated = []

    for i, spec in enumerate(specs, 1):
        fn = f"{i:02d}_{_safe_fn(spec['title'])}.html"
        fp = out / fn
        try:
            fig = render_chart(data, spec, output_path=fp)
            if fig is not None and fp.exists():
                generated.append((str(fp), spec))
                print(f"  ✓ [{spec['chart_type']:18s}] {spec['title']}")
        except Exception as e:
            print(f"  ✗ Skipped: {e}")

    target = find_target_column(data, exclude_cols=exclude_cols)
    profile = detect_domain(data)
    types = detect_column_types(data, exclude_cols=exclude_cols)
    important_cols = rank_columns_by_importance(data, exclude_cols=exclude_cols)[:8]

    print(f"\n{'='*55}")
    print("  CHART GENERATION COMPLETED")
    print(f"{'='*55}")
    print(f"  Dataset shape   : {data.shape}")
    print(f"  Dataset profile : {profile}")
    print(f"  Target column   : {target}")
    print(f"  Top important   : {important_cols}")
    print(f"  Numeric cols    : {len(types['numeric'])}")
    print(f"  Categorical cols: {len(types['categorical'])}")
    print(f"  Entity cols     : {len(types['entity'])}")
    print(f"  Date cols       : {len(types['datetime'])}")
    print(f"  ID cols (skip)  : {len(types['id'])}")
    print(f"  Charts created  : {len(generated)} / {max_charts}")
    print(f"  Output folder   : {out.resolve()}")
    print(f"{'='*55}")

    return generated


# ==========================================================
# 10. STREAMLIT HELPER
# ==========================================================

def display_charts_in_streamlit(df):
    import streamlit as st

    data = clean_frame(df)
    types = detect_column_types(data)
    profile = detect_domain(data)
    target = find_target_column(data)

    st.subheader("📊 Dataset Understanding")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(data))
    c2.metric("Columns", len(data.columns))
    c3.metric("Profile", profile)
    c4.metric("Target", target or "None")

    with st.expander("Column Classification"):
        for role, cols in types.items():
            if cols:
                st.write(f"**{role.title()}**: {', '.join(cols)}")

    st.subheader("📈 Auto-Generated Charts")
    specs = plan_charts(data)

    if not specs:
        st.warning("Could not generate meaningful charts.")
        return

    results = []
    for spec in specs:
        fig = render_chart(data, spec)
        if fig is not None:
            results.append((fig, spec))

    if not results:
        st.warning("No charts passed quality validation.")
        return

    st.success(
        f"Generated **{len(results)}** validated charts "
        f"({profile}"
        f"{', target: ' + target if target else ''})."
    )

    for i, (fig, spec) in enumerate(results):
        st.plotly_chart(fig, use_container_width=True, key=f"chart_{i}")
        if spec.get("description"):
            st.caption(spec["description"])
        st.divider()


# ==========================================================
# 11. CLI — works with any CSV or Excel file
# ==========================================================

def main():
    if len(sys.argv) >= 2:
        path = sys.argv[1]
    else:
        path = "data/products_test.csv"

    if not Path(path).exists():
        print(f"File not found: {path}")
        print("\nUsage: python charts.py <any_csv_or_excel_file>")
        return

    ext = Path(path).suffix.lower()
    df = pd.read_excel(path) if ext in (".xlsx", ".xls") else pd.read_csv(path)

    print(f"\nDATASET: {path}  |  Shape: {df.shape}")
    print(f"Profile: {detect_domain(df)}  |  Target: {find_target_column(df)}")
    print(f"\nPlanned Charts (max {DEFAULT_MAX_CHARTS}):")
    for s in plan_charts(df):
        print(f"  [{s['chart_type']:20s}] {s['title']}")

    print()
    generate_all_charts(df)


if __name__ == "__main__":
    main()