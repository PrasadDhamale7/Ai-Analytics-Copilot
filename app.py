"""
app.py
AI Analytics Copilot. One step-by-step flow:
  1. Profile the file (before cleaning)
  2. Run cleaning and answer the score question (only if a score column needs it)
  3. Overview, cleaning details, charts, EDA, AI insights, questions,
     detailed report, cleaned data

Every page ends with Back and Next buttons.

Run from the project folder:
    streamlit run app.py
"""

import io
import re
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app_config import APP_TITLE, ALLOWED_EXTENSIONS
from modules.upload import is_valid_file, load_dataset
import modules.cleaning as cleaning
import modules.charts as charts_module
import modules.ai_insights as ai
import modules.eda as eda


KEEP_LABEL = "Y - Yes, keep them (they are correct)"
REMOVE_LABEL = "N - No, remove them (they are mistakes)"

PAGES = [
    ("🔍", "Profile before cleaning"),
    ("🧹", "Clean and answer"),
    ("🧾", "Overview"),
    ("📋", "Cleaning details"),
    ("📈", "Charts"),
    ("🔎", "EDA"),
    ("🤖", "AI insights"),
    ("💬", "Ask a question"),
    ("📝", "Detailed report"),
    ("💾", "Cleaned data"),
]

SCORE_KEYWORDS = ("score", "marks")

MAX_QUERY_ROWS = 200
FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum|reindex|truncate|grant)\b",
    re.IGNORECASE,
)

SUMMARY_SYSTEM_PROMPT = (
    "You answer questions about a data analysis for a non-technical reader. "
    "Use only the summary you are given. Do not invent figures. "
    "Reply in plain sentences, not JSON."
)
SQL_SYSTEM_PROMPT = (
    "You write SQLite queries for a non-technical user. "
    "Use only the table and columns described. Write one read-only SELECT query. "
    "Reply with JSON only, in this exact shape: {\"sql\": \"...\"}"
)
SQL_EXPLAIN_SYSTEM_PROMPT = (
    "You explain SQL queries to a non-technical reader in plain English. "
    "Never include numbers or figures."
)

APP_CSS = """
<style>
.hero {
    background: linear-gradient(135deg, #1f4e79 0%, #2e86c1 100%);
    color: white; padding: 1.4rem 1.8rem; border-radius: 16px; margin-bottom: 1.2rem;
    box-shadow: 0 4px 14px rgba(31, 78, 121, 0.25);
}
.hero h1 { color: white; margin: 0; font-size: 2.1rem; }
.hero p { margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 1.02rem; }
div[data-testid="stMetric"] {
    background: #f5f8fc; border: 1px solid #e3ebf5; border-radius: 12px; padding: 0.8rem 1rem;
}
.step-done { color: #1e8e3e; font-weight: 600; }
.step-now { color: #1f4e79; font-weight: 700; }
.step-todo { color: #9aa5b1; }
</style>
"""


# ---------------------------------------------------------------
# Page look and navigation
# ---------------------------------------------------------------

def render_header():
    st.markdown(
        f'<div class="hero"><h1>📊 {APP_TITLE}</h1>'
        '<p>Upload a file, check its profile, clean it, answer a quick question, '
        'then explore charts, insights, answers and a full report, one step at a time.</p></div>',
        unsafe_allow_html=True,
    )


def go_to(index):
    st.session_state["page"] = index


def reset_file(file_key):
    st.session_state["cleaned_files"].discard(file_key)
    st.session_state["page"] = 0
    st.session_state.pop(f"decision|{file_key}", None)
    st.session_state.pop(f"score_text|{file_key}", None)


def render_sidebar(page, uploaded=None, file_key=None):
    with st.sidebar:
        st.markdown("### 🧭 Your steps")
        for i, (icon, name) in enumerate(PAGES):
            if i < page:
                st.markdown(f"<span class='step-done'>✅ {name}</span>", unsafe_allow_html=True)
            elif i == page:
                st.markdown(f"<span class='step-now'>👉 {name}</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"<span class='step-todo'>⬜ {name}</span>", unsafe_allow_html=True)
        if uploaded is not None:
            st.divider()
            st.markdown("### 📁 Your file")
            st.write(uploaded.name)
            st.caption(f"{uploaded.size / 1024:.1f} KB")
            st.button("🔄 Start over with another file", key="reset",
                      on_click=reset_file, args=(file_key,))


def page_title(page):
    icon, name = PAGES[page]
    st.progress((page + 1) / len(PAGES), text=f"Step {page + 1} of {len(PAGES)}: {name}")
    st.subheader(f"{icon} {name}")


def nav_bar(page, can_next=True, hint=None):
    """Back and Next buttons at the bottom of every page."""
    last = len(PAGES) - 1
    st.divider()
    if hint and not can_next:
        st.caption(hint)
    left, _, right = st.columns([1, 2, 1])
    if page > 0:
        left.button("← Back", key=f"back_{page}", on_click=go_to, args=(page - 1,),
                    use_container_width=True)
    if page < last:
        right.button(
            f"Next: {PAGES[page + 1][1]} →",
            key=f"next_{page}",
            type="primary",
            on_click=go_to,
            args=(page + 1,),
            disabled=not can_next,
            use_container_width=True,
        )
    else:
        right.button("↩ Back to the start", key=f"start_{page}", on_click=go_to, args=(0,),
                     use_container_width=True)


def render_welcome():
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("#### 🧹 Clean")
        st.write("Fix spellings, blanks, duplicates and impossible values automatically.")
    with c2.container(border=True):
        st.markdown("#### 📈 Explore")
        st.write("Charts, correlations and category breakdowns for your data.")
    with c3.container(border=True):
        st.markdown("#### 🤖 Ask")
        st.write("Get plain-English insights, ask questions, or query the data with SQL.")


# ---------------------------------------------------------------
# Loading, profiling, cleaning and charts
# ---------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_raw(file_bytes, file_name):
    buffer = io.BytesIO(file_bytes)
    buffer.name = file_name
    return load_dataset(buffer)


def make_charts(df):
    """Works with either chart file in the project."""
    if hasattr(charts_module, "build_charts"):
        _, items = charts_module.build_charts(df)
        return [(title, fig, reason) for title, fig, reason in items]

    if hasattr(charts_module, "plan_charts") and hasattr(charts_module, "render_chart"):
        results = []
        for spec in charts_module.plan_charts(df):
            fig = charts_module.render_chart(df, spec)
            if fig is not None:
                results.append((spec["title"], fig, spec.get("description") or spec.get("reason", "")))
        return results

    raise RuntimeError("modules/charts.py has neither build_charts nor plan_charts.")


@st.cache_data(show_spinner=False)
def run_pipeline(file_bytes, file_name, decision):
    """
    Load, clean and chart the file. decision is "flag", "keep" or "remove".
    Returns (raw, cleaned, report, charts). Cached per file and answer.
    """
    raw = load_raw(file_bytes, file_name)
    cleaned, report = cleaning.auto_clean(raw, score_action=decision)
    charts = make_charts(cleaned)
    return raw, cleaned, report, charts


def score_columns(df):
    """Numeric columns whose name suggests scores or marks."""
    cols = []
    for col in df.columns:
        name = str(col).lower()
        if any(keyword in name for keyword in SCORE_KEYWORDS) and pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def pending_scores(report):
    """Scores above 100 that still need an answer: list of (column, row, value)."""
    items = []
    for col, r in report.get("adaptive_score_ranges", {}).items():
        if r.get("action") == "needs_decision":
            for idx, val in r["flagged_values"]:
                items.append((col, idx, val))
    return items


def score_decision_card(pending, file_key, stored):
    """
    Show the Y/N question. Returns (decision, text).
    decision is "keep", "remove", or "flag" until the user answers.
    The choice is pre-selected from the stored answer when the user comes back to this page.
    """
    index = {"keep": 0, "remove": 1}.get(stored)
    with st.container(border=True):
        st.markdown("#### ❓ Scores above 100 need your answer")
        st.write("Most scores in this file are 100 or lower. These few are above 100. Are they correct?")
        rows = [{"column": c, "row": i, "score": v} for c, i, v in pending]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=False)
        choice = st.radio(
            "One answer applies to all of them:",
            options=[KEEP_LABEL, REMOVE_LABEL],
            index=index,
            horizontal=True,
            key=f"score_choice_{file_key}",
        )

    if choice is None:
        st.info("Choose Y or N to continue. Until then the data is unchanged.")
        return "flag", "Not answered yet."
    if choice == KEEP_LABEL:
        st.success("Saved: the scores are kept.")
        return "keep", "Your answer: Y, kept as correct."
    st.success("Saved: the scores are removed.")
    return "remove", "Your answer: N, removed as mistakes."


def column_overview(df):
    """
    One row per column:
      type          = how the values are stored (Int64/float = numbers, object = text)
      missing_%     = share of empty cells in that column
      unique_values = how many different values the column contains
    """
    rows = []
    for col in df.columns:
        rows.append({
            "column": col,
            "type": str(df[col].dtype),
            "missing_%": round(df[col].isna().mean() * 100, 1),
            "unique_values": int(df[col].nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def render_profile_before(raw):
    total_cells = raw.shape[0] * raw.shape[1]
    empty = int(raw.isna().sum().sum())
    dups = int(raw.duplicated().sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(raw):,}")
    c2.metric("Columns", len(raw.columns))
    c3.metric("Empty cells", f"{empty:,}",
              f"{empty / total_cells * 100:.1f}% of all cells" if total_cells else None,
              delta_color="off")
    c4.metric("Duplicate rows", dups)

    st.caption("Placeholders such as '-' or 'N/A' are counted as empty once cleaning runs. "
               "Unique values = how many different values the column contains.")
    st.dataframe(column_overview(raw), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------
# Database built from the cleaned data (in memory, file never changed)
# ---------------------------------------------------------------

def _sql_name(name, used):
    base = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_").lower() or "col"
    if base[0].isdigit():
        base = "c_" + base
    candidate, i = base, 2
    while candidate in used:
        candidate = f"{base}_{i}"
        i += 1
    used.add(candidate)
    return candidate


def _maybe_numeric(s):
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return s
    non_null = s.dropna()
    if non_null.empty:
        return s
    as_text = non_null.astype(str).str.strip()
    if as_text.str.match(r"^0\d").any():
        return s
    converted = pd.to_numeric(s, errors="coerce")
    if converted.notna().sum() == len(non_null):
        return converted
    return s


def _to_sql_value(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, np.bool_):
        return int(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float, str)):
        return v
    return str(v)


def build_database(cleaned):
    used = set()
    columns = {}
    kinds = {}
    for col in cleaned.columns:
        name = _sql_name(col, used)
        s = _maybe_numeric(cleaned[col])
        if pd.api.types.is_datetime64_any_dtype(s):
            columns[name] = s.dt.strftime("%Y-%m-%d")
            kinds[name] = "date"
        elif pd.api.types.is_numeric_dtype(s):
            columns[name] = s
            kinds[name] = "number"
        else:
            columns[name] = s
            kinds[name] = "text"

    column_defs = []
    for name, s in columns.items():
        if kinds[name] == "number" and (pd.api.types.is_integer_dtype(s) or pd.api.types.is_bool_dtype(s)):
            sql_type = "INTEGER"
        elif kinds[name] == "number":
            sql_type = "REAL"
        else:
            sql_type = "TEXT"
        column_defs.append(f'"{name}" {sql_type}')

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute(f"CREATE TABLE data ({', '.join(column_defs)})")

    frame = pd.DataFrame(columns)
    placeholders = ",".join("?" * len(frame.columns))
    rows = [tuple(_to_sql_value(v) for v in row) for row in frame.itertuples(index=False, name=None)]
    conn.executemany(f"INSERT INTO data VALUES ({placeholders})", rows)
    return conn, kinds


def schema_text(conn, kinds):
    n_rows = conn.execute("SELECT COUNT(*) FROM data").fetchone()[0]
    lines = [f"Table name: data ({n_rows} rows)", "Columns (use these exact names):"]
    for col, kind in kinds.items():
        if kind in ("number", "date"):
            lo, hi = conn.execute(f'SELECT MIN("{col}"), MAX("{col}") FROM data').fetchone()
            label = "number" if kind == "number" else "date text (YYYY-MM-DD)"
            lines.append(f"- {col}: {label}, from {lo} to {hi}")
        else:
            values = [r[0] for r in conn.execute(
                f'SELECT DISTINCT "{col}" FROM data WHERE "{col}" IS NOT NULL LIMIT 16'
            )]
            if len(values) <= 15:
                lines.append(f"- {col}: text, values: " + ", ".join(repr(str(v)) for v in values))
            else:
                lines.append(f"- {col}: text")
    return "\n".join(lines)


# ---------------------------------------------------------------
# Questions: from the summary, or as SQL on the data
# ---------------------------------------------------------------

def answer_from_summary(question, summary):
    prompt = (
        "Here is the summary of an analysis.\n\n"
        f"{summary}\n\n"
        f"Question: {question}\n\n"
        "Answer in 2 to 4 plain sentences, using only the summary above. "
        "If the summary does not contain the answer, say that the results do not show it. "
        "Write every number exactly as it appears in the summary."
    )
    try:
        from utils.llm_client import ask_llm
        text = ask_llm(prompt, system=SUMMARY_SYSTEM_PROMPT, max_tokens=600)
    except RuntimeError as e:
        return str(e)
    except Exception as e:
        return f"The AI could not be reached: {e}"

    known = ai._extract_known_numbers(summary)
    checked, _ = ai._verify_numbers(text.strip(), known)
    return checked


def check_sql(sql_text):
    text = re.sub(r"^```(?:sql)?|```$", "", sql_text.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
    body = text.rstrip(";").strip()
    if ";" in body:
        raise ValueError("Only one query is allowed.")
    if not re.match(r"^(select|with)\b", body, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed.")
    if FORBIDDEN_SQL.search(body):
        raise ValueError("The query contains a word that changes data, so it was blocked.")
    return body


def run_query(conn, body):
    cur = conn.execute(f"SELECT * FROM ({body}) LIMIT {MAX_QUERY_ROWS}")
    columns = [d[0] for d in cur.description]
    rows = cur.fetchall()
    return pd.DataFrame(rows, columns=columns)


def answer_with_sql(question, conn, schema):
    base_prompt = (
        "Here is the table you can query.\n\n"
        f"{schema}\n\n"
        f"Question: {question}\n\n"
        "Write one SQLite SELECT query that answers the question using only the table and "
        "columns above. Use LIMIT when the question asks for top or bottom results. "
        "Reply with JSON only, in this exact shape: {\"sql\": \"...\"}"
    )
    try:
        from utils.llm_client import ask_llm
    except Exception as e:
        return {"sql": None, "table": None, "error": f"AI module not available: {e}"}

    last_sql, last_error = None, None
    for _ in range(2):
        prompt = base_prompt
        if last_error:
            prompt += (f"\n\nThe previous query was:\n{last_sql}\n"
                       f"It failed with: {last_error}\nWrite a corrected query.")
        try:
            reply = ask_llm(prompt, system=SQL_SYSTEM_PROMPT, max_tokens=600)
            last_sql = str(ai._parse_json(reply).get("sql", "")).strip()
            body = check_sql(last_sql)
            table = run_query(conn, body)
            return {"sql": body, "table": table, "error": None}
        except RuntimeError as e:
            return {"sql": last_sql, "table": None, "error": str(e)}
        except Exception as e:
            last_error = str(e)

    return {"sql": last_sql, "table": None, "error": f"The query could not be run: {last_error}"}


def explain_sql(sql_body, table):
    prompt = (
        "Explain this SQL query in 2 to 3 plain sentences for a non-technical reader. "
        "Say what it looks at, what it calculates, and how the result is sorted or limited. "
        "Do not include any numbers or figures.\n\n"
        f"SQL:\n{sql_body}"
    )
    try:
        from utils.llm_client import ask_llm
        text = ask_llm(prompt, system=SQL_EXPLAIN_SYSTEM_PROMPT, max_tokens=300)
    except Exception as e:
        return f"Explanation not available: {e}"

    known = ai._extract_known_numbers(table.to_string()) if table is not None else set()
    checked, _ = ai._verify_numbers(text.strip(), known)
    return checked


# ---------------------------------------------------------------
# Detailed report
# ---------------------------------------------------------------

def _fmt_cell(v):
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return f"{v:.2f}"
    return str(v)


def df_to_md(df, max_rows=40):
    """Turn a DataFrame into a Markdown table."""
    if df is None or len(df) == 0:
        return "_No rows._"
    shown = df.head(max_rows)
    cols = [str(c) for c in shown.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in shown.iterrows():
        cells = [_fmt_cell(v).replace("|", "\\|").replace("\n", " ") for v in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_Showing the first {max_rows} of {len(df)} rows._")
    return "\n".join(lines)


def build_report_text(ctx, ai_result, chat_items):
    raw, cleaned, report, charts = ctx["raw"], ctx["cleaned"], ctx["report"], ctx["charts"]
    file_name, score_text = ctx["file_name"], ctx["score_text"]
    ai_ok = bool(ai_result and ai_result.get("available"))
    eda_s = eda.generate_eda_summary(cleaned)

    L = []
    add = L.append

    add(f"# {APP_TITLE}: detailed analysis report")
    add("")
    add(f"**File:** {file_name}  ")
    add(f"**Generated:** {datetime.now().strftime('%d %B %Y, %H:%M')}  ")
    add(f"**Rows:** {len(raw):,} uploaded, {len(cleaned):,} after cleaning  ")
    add(f"**Columns:** {len(raw.columns)} uploaded, {len(cleaned.columns)} after cleaning")
    add("")

    # 1. Run summary
    add("## 1. Run summary")
    add(f"- Score decision: {score_text or 'No score column needed a decision.'}")
    add(f"- Charts created: {len(charts)}")
    add(f"- Questions asked: {len(chat_items)}")
    add(f"- AI insights: {'written for this run' if ai_ok else 'not generated for this run'}")
    add("")

    # 2. Profile before cleaning
    add("## 2. Profile before cleaning")
    add("Each column as it was uploaded. Type shows how values are stored. Missing % is the share "
        "of empty cells. Unique values is how many different values the column contains.")
    add("")
    add(df_to_md(column_overview(raw), max_rows=200))
    add("")

    # 3. Cleaning steps
    add("## 3. Cleaning steps")
    add(f"- Duplicate rows removed: {report.get('duplicates_removed', 0)}")
    add(f"- Rows removed because the ID was missing: {report.get('rows_removed_missing_id', 0)}")
    add(f"- Columns dropped (more than half empty): {report.get('columns_dropped', 0)}")
    zero_var = report.get("zero_variance_columns_dropped", [])
    add(f"- Columns dropped (same value in every row): {', '.join(zero_var) if zero_var else 'none'}")

    renamed = report.get("renamed_name_conflicts", [])
    if renamed:
        add("- Columns with the same name but different data (renamed for review):")
        for r in renamed:
            add(f"  - {r['original_name']} -> {r['new_name']}")
    else:
        add("- Columns with the same name but different data: none")

    resolved = report.get("duplicate_value_columns_resolved", [])
    if resolved:
        add("- Identical columns merged:")
        for r in resolved:
            add(f"  - {', '.join(r['dropped'])} merged into {r['kept']}")
    needs_review = report.get("duplicate_value_columns_needs_review", [])
    if needs_review:
        add("- Columns with identical values but different meaning (kept, please review):")
        for group in needs_review:
            add(f"  - {', '.join(group)}")

    typo = report.get("typo_merges", {})
    if typo:
        add("- Similar spellings merged (please check):")
        for col, merges in typo.items():
            for m in merges:
                add(f"  - {col}: {', '.join(repr(x) for x in m['merged_from'])} merged into '{m['kept']}'")
    else:
        add("- Similar spellings merged: none")

    invalid = report.get("invalid_range_values_cleaned", {})
    if invalid:
        add("- Impossible values cleared and filled:")
        for col, n in invalid.items():
            add(f"  - {col}: {n} value(s)")

    scores = report.get("adaptive_score_ranges", {})
    if scores:
        add("- Scores above 100:")
        for col, r in scores.items():
            if r.get("negative_cleared"):
                add(f"  - {col}: {r['negative_cleared']} negative value(s) cleared")
            action = r.get("action")
            if action == "kept_as_is":
                add(f"  - {col}: {r['pct_above_ceiling']}% of rows are above 100, so the column uses a "
                    "wider scale. Kept unchanged.")
            elif action == "needs_decision":
                add(f"  - {col}: {r['count_above']} value(s) above 100 not yet decided. Data unchanged.")
            elif action == "removed":
                add(f"  - {col}: {r['count_above']} value(s) above 100 removed (your answer: N)")
            elif action == "kept_confirmed":
                add(f"  - {col}: {r['count_above']} value(s) above 100 kept (your answer: Y)")

    future = report.get("future_dates_cleaned", {})
    if future:
        add("- Dates in the future cleared:")
        for col, n in future.items():
            add(f"  - {col}: {n}")

    date_order = report.get("date_order_violations", {})
    if date_order:
        add("- Rows where the dates are in the wrong order (not changed, please review):")
        for pair, n in date_order.items():
            add(f"  - {pair}: {n} row(s)")

    outliers = report.get("outliers_flagged", {})
    if outliers:
        add("- Outliers flagged (kept, please review):")
        for col, n in outliers.items():
            add(f"  - {col}: {n} value(s)")

    business = report.get("business_key_duplicates", {})
    if business:
        add("- Same contact details shared across rows (not changed, please verify):")
        for col, findings in business.items():
            for f in findings:
                add(f"  - {col} = '{f['value']}' appears in {f['row_count']} rows")

    conflicts = report.get("cross_field_conflicts", {})
    if conflicts:
        add("- Logical conflicts between columns (not changed, please review):")
        for desc, n in conflicts.items():
            add(f"  - {desc}: {n} row(s)")
    add("")

    # 4. Missing values before and after
    before = report.get("missing_before", {})
    after = report.get("missing_after", {})
    if before:
        add("## 4. Missing values before and after cleaning")
        rows = [{"column": c, "missing % before": before[c], "missing % after": after.get(c, "removed")}
                for c in before]
        add(df_to_md(pd.DataFrame(rows), max_rows=200))
        add("")

    # 5. Profile after cleaning
    add("## 5. Profile after cleaning")
    add(df_to_md(column_overview(cleaned), max_rows=200))
    add("")

    # 6. Charts
    add("## 6. Charts")
    if not charts:
        add("No charts could be made for this file.")
    chart_notes = ai_result.get("charts", {}) if ai_ok else {}
    for i, (title, fig, reason) in enumerate(charts, 1):
        add(f"### 6.{i} {title}")
        if reason:
            add(f"*Purpose:* {reason}")
        axis = ai._axis_label(fig)
        if axis:
            add(f"*Measures:* {axis}")
        points = ai.chart_numbers(fig)
        if points:
            add("*Key figures:*")
            for p in points:
                add(f"- {p['label']}: {p['value']}")
        if chart_notes.get(title):
            add(f"*AI explanation:* {chart_notes[title]}")
        add("")

    # 7. Exploratory analysis
    add("## 7. Exploratory analysis")
    add("Association shows how columns move together. It does not show what causes what.")
    add("")
    add("**Strongest relationships between number columns**")
    add(df_to_md(eda_s["top_correlations"], max_rows=20))
    add("")
    add("**Spread of each number column**")
    add(df_to_md(eda_s["distribution_stats"], max_rows=50))
    add("")
    add("**How often each category appears (top values)**")
    cats = eda_s.get("category_breakdowns", {})
    if not cats:
        add("No text columns with a manageable number of values were found.")
    for col, table in cats.items():
        add(f"*{col}*")
        add(df_to_md(table, max_rows=10))
        add("")

    # 8. AI insights
    add("## 8. AI insights")
    if ai_ok:
        add("**Overall summary**")
        add(ai_result.get("overall", ""))
        add("")
        if ai_result.get("unchecked_numbers"):
            add("Figures marked [unchecked] in the AI text are not in the data. Please check them: "
                + ", ".join(ai_result["unchecked_numbers"]))
            add("")
    else:
        add("AI insights were not generated for this run. Open the AI insights page and click "
            "Generate AI insights, then download the report again.")
        add("")

    # 9. Open decisions
    add("## 9. Open decisions")
    decisions = ai.pending_decisions(report)
    if decisions:
        for d in decisions:
            add(f"- {d}")
    else:
        add("None. All decisions were answered.")
    add("")

    # 10. Questions and answers
    add("## 10. Questions and answers")
    if not chat_items:
        add("No questions were asked for this run.")
    for n, item in enumerate(chat_items, 1):
        add(f"### Question {n}: {item['question']}")
        if item["mode"] == "summary":
            add(item["answer"])
        else:
            if item.get("error"):
                add(f"Could not answer: {item['error']}")
            if item.get("sql"):
                add("```sql")
                add(item["sql"])
                add("```")
            if item.get("explanation"):
                add(f"*What the query does:* {item['explanation']}")
            table = item.get("table")
            if table is not None:
                add(df_to_md(table, max_rows=10))
        add("")

    # 11. Limits of this analysis
    add("## 11. Limits of this analysis")
    add("- Correlation shows association, not cause.")
    add("- Cleaning uses fixed rules (for example, most common value or median for blanks). "
        "Check the cleaning sections before relying on the results.")
    add("- Scores above 100 were handled by your answer, and that answer is recorded in section 2 and 3.")
    add("- Figures the AI wrote that are not in the data are marked [unchecked].")
    add("- SQL answers depend on the query written. The query is shown so it can be checked.")
    add("- Charts are chosen automatically from the structure of the data.")
    return "\n".join(L)


# ---------------------------------------------------------------
# Pages
# ---------------------------------------------------------------

def page_profile(raw):
    page_title(0)
    render_profile_before(raw)
    nav_bar(0)


def page_clean(file_bytes, file_name, file_key):
    page_title(1)
    cleaned_files = st.session_state["cleaned_files"]

    if file_key not in cleaned_files:
        st.write("Cleaning fixes spellings, blanks, duplicates and impossible values. "
                 "If a score column has values above 100, you will be asked about them on this page "
                 "before the results appear.")
        if st.button("🧹 Run cleaning", type="primary", key=f"run_clean_{file_key}"):
            cleaned_files.add(file_key)
            st.rerun()
        nav_bar(1, can_next=False)
        return

    _, check_cleaned, check_report, _ = run_pipeline(file_bytes, file_name, "flag")
    pending = pending_scores(check_report)
    stored = st.session_state.get(f"decision|{file_key}")

    if pending:
        decision, score_text = score_decision_card(pending, file_key, stored)
        answered = decision != "flag"
    else:
        answered = True
        decision = "flag"
        score_text = "No score above 100 needed a decision." if score_columns(check_cleaned) else None
        st.success("Cleaning is complete. No values needed your decision.")

    if answered:
        st.session_state[f"decision|{file_key}"] = decision
        st.session_state[f"score_text|{file_key}"] = score_text
        _, cleaned, report, _ = run_pipeline(file_bytes, file_name, decision)
        st.markdown("#### Cleaning summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Duplicate rows removed", report["duplicates_removed"])
        c2.metric("Rows removed (missing ID)", report["rows_removed_missing_id"])
        c3.metric("Columns dropped", report["columns_dropped"])
        c4.metric("Rows after cleaning", f"{len(cleaned):,}")

    nav_bar(1, can_next=answered, hint="Answer the question above to continue.")


def page_results(ctx, page, file_key, run_key):
    """Pages 2 to 9. ctx holds the cleaned data and report for this run."""
    raw, cleaned, report, charts = ctx["raw"], ctx["cleaned"], ctx["report"], ctx["charts"]
    score_text = ctx["score_text"]
    st.session_state.setdefault("ai_results", {})
    st.session_state.setdefault("chat_history", {})

    if page == 2:
        page_title(2)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows (raw)", f"{len(raw):,}")
        c2.metric("Rows (cleaned)", f"{len(cleaned):,}", f"{len(cleaned) - len(raw):,}", delta_color="off")
        c3.metric("Columns (raw)", len(raw.columns))
        c4.metric("Columns (cleaned)", len(cleaned.columns))
        st.subheader("Profile after cleaning")
        st.caption("Missing % should be 0 for the kept columns.")
        st.dataframe(column_overview(cleaned), use_container_width=True, hide_index=True)
        nav_bar(2)

    elif page == 3:
        page_title(3)
        st.write(f"- Duplicate rows removed: **{report['duplicates_removed']}**")
        st.write(f"- Rows removed for a missing ID: **{report['rows_removed_missing_id']}**")
        st.write(f"- Columns dropped (too empty): **{report['columns_dropped']}**")
        if report.get("zero_variance_columns_dropped"):
            st.write("- Columns dropped (same value in every row): "
                     + ", ".join(report["zero_variance_columns_dropped"]))
        if report.get("typo_merges"):
            st.write("**Similar spellings merged** (please check):")
            for col, merges in report["typo_merges"].items():
                for m in merges:
                    st.write(f"- {col}: kept '{m['kept']}', merged "
                             + ", ".join(f"'{x}'" for x in m["merged_from"]))
        scores = report.get("adaptive_score_ranges", {})
        if scores:
            st.subheader("Scores above 100")
            for col, r in scores.items():
                if r.get("negative_cleared"):
                    st.write(f"- {col}: {r['negative_cleared']} negative value(s) cleared")
                if r.get("action") == "kept_as_is":
                    st.write(f"- {col}: {r['pct_above_ceiling']}% of rows are above 100, "
                             "so this column uses a wider scale. Kept unchanged.")
                elif r.get("action") == "removed":
                    st.write(f"- {col}: {r['count_above']} value(s) above 100 removed (your answer: N)")
                elif r.get("action") == "kept_confirmed":
                    st.write(f"- {col}: {r['count_above']} value(s) above 100 kept (your answer: Y)")
        nav_bar(3)

    elif page == 4:
        page_title(4)
        if not charts:
            st.warning("No charts could be made from this file.")
        for title, fig, reason in charts:
            with st.container(border=True):
                st.subheader(title)
                st.plotly_chart(fig, use_container_width=True)
                if reason:
                    st.caption(reason)
        nav_bar(4)

    elif page == 5:
        page_title(5)
        st.caption(f"Based on the cleaned data. {score_text or ''}")
        st.info("These figures show association, not cause. Two columns moving together does not "
                "mean one causes the other. Check the cleaning notes before relying on them.")
        eda_summary = eda.generate_eda_summary(cleaned)

        st.markdown("**Strongest relationships between number columns**")
        top = eda_summary["top_correlations"]
        if top.empty:
            st.write("There are fewer than two number columns, so no relationships to show.")
        else:
            st.dataframe(top, use_container_width=True, hide_index=True)

        corr = eda_summary["correlation_matrix"]
        if not corr.empty:
            with st.expander("Full correlation grid"):
                fig_corr = px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu",
                                     text_auto=True, aspect="auto")
                fig_corr.update_layout(height=500, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("**Spread of each number column**")
        dist = eda_summary["distribution_stats"]
        if dist.empty:
            st.write("There are no number columns to describe.")
        else:
            st.dataframe(dist, use_container_width=True, hide_index=True)

        st.markdown("**How often each category appears**")
        cat_cols = eda_summary["categorical_columns"]
        if not cat_cols:
            st.write("No text columns with a manageable number of values were found.")
        for col in cat_cols:
            with st.expander(col):
                st.dataframe(eda_summary["category_breakdowns"][col], use_container_width=True, hide_index=True)
        nav_bar(5)

    elif page == 6:
        page_title(6)
        ai_result = st.session_state["ai_results"].get(run_key)
        if ai_result is None:
            st.write("Write a plain-English summary of these results. It is written again whenever "
                     "your score answer changes.")
            if st.button("✨ Generate AI insights", key=f"btn_ai_{run_key}", type="primary"):
                with st.spinner("Asking the AI..."):
                    ai_result = ai.generate_insights(cleaned, report, charts)
                st.session_state["ai_results"][run_key] = ai_result

        if ai_result is not None:
            if not ai_result.get("available"):
                st.error(ai_result.get("message", "The AI could not be used."))
            else:
                with st.container(border=True):
                    st.markdown("**Overall summary**")
                    st.write(ai_result.get("overall", ""))
                if ai_result.get("unchecked_numbers"):
                    st.warning("Some figures in the AI text are not in the data and are marked "
                               "[unchecked]. Please check them before relying on them.")
                st.markdown("**Chart explanations**")
                for title, _, _ in charts:
                    text = ai_result.get("charts", {}).get(title)
                    if text:
                        with st.container(border=True):
                            st.markdown(f"**{title}**")
                            st.write(text)
        nav_bar(6)

    elif page == 7:
        page_title(7)
        conn, kinds = build_database(cleaned)
        schema = schema_text(conn, kinds)
        mode = st.radio(
            "How should the answer be found?",
            ["From the summary (charts and totals)", "Query the data (SQL)"],
            horizontal=True,
            key=f"mode_{run_key}",
        )
        if mode.startswith("Query"):
            st.caption("The AI writes a read-only SQL query for your question, the app runs it on your "
                       "cleaned data, and you see the query and the result. The table comes from the "
                       "database, not from the AI.")
        with st.expander("Table structure (the names a query can use)"):
            st.code(schema, language="text")

        history = st.session_state["chat_history"].setdefault(run_key, [])
        question = st.text_input("Your question", key=f"question_{run_key}",
                                 placeholder="For example: Which group has the highest average value?")
        if st.button("Ask", key=f"ask_{run_key}") and question.strip():
            q = question.strip()
            if mode.startswith("Query"):
                with st.spinner("Writing and running the query..."):
                    res = answer_with_sql(q, conn, schema)
                explanation = None
                if res["error"] is None and res["sql"]:
                    explanation = explain_sql(res["sql"], res["table"])
                history.append({"mode": "sql", "question": q, "sql": res["sql"],
                                "table": res["table"], "error": res["error"], "explanation": explanation})
            else:
                with st.spinner("Answering from the summary..."):
                    summary = ai.build_summary(cleaned, report, charts)
                    answer = answer_from_summary(q, summary)
                history.append({"mode": "summary", "question": q, "answer": answer})

        for entry in reversed(history):
            with st.container(border=True):
                st.markdown(f"**You:** {entry['question']}")
                if entry["mode"] == "summary":
                    st.markdown(f"**Answer:** {entry['answer']}")
                else:
                    if entry.get("error"):
                        st.error(entry["error"])
                    if entry.get("sql"):
                        st.code(entry["sql"], language="sql")
                    if entry.get("explanation"):
                        st.markdown(f"**What the query does:** {entry['explanation']}")
                    table = entry.get("table")
                    if table is not None:
                        if table.empty:
                            st.info("The query returned no rows.")
                        else:
                            st.dataframe(table, use_container_width=True, hide_index=True)
        nav_bar(7)

    elif page == 8:
        page_title(8)
        ai_result = st.session_state["ai_results"].get(run_key)
        chat_items = st.session_state["chat_history"].get(run_key, [])
        report_text = build_report_text(ctx, ai_result, chat_items)
        st.caption("The report covers every step: profile, cleaning, score decision, charts, EDA, "
                   "AI insights, questions and limits. Download it below.")
        with st.container(border=True):
            st.markdown(report_text)
        st.download_button(
            "📥 Download detailed report (.md)",
            data=report_text.encode("utf-8"),
            file_name=f"{file_name_base(ctx['file_name'])}_REPORT.md",
            mime="text/markdown",
        )
        nav_bar(8)

    elif page == 9:
        page_title(9)
        st.dataframe(cleaned, use_container_width=True)
        st.download_button(
            "📥 Download cleaned CSV",
            data=cleaned.to_csv(index=False).encode("utf-8"),
            file_name=f"{file_name_base(ctx['file_name'])}_CLEANED.csv",
            mime="text/csv",
        )
        nav_bar(9)


def file_name_base(name):
    return name.rsplit(".", 1)[0]


# ---------------------------------------------------------------
# Main page: one step at a time
# ---------------------------------------------------------------

def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)
    render_header()
    st.session_state.setdefault("cleaned_files", set())
    st.session_state.setdefault("page", 0)

    allowed = [ext.lstrip(".") for ext in ALLOWED_EXTENSIONS]
    uploaded = st.file_uploader("📂 Upload a CSV or Excel file", type=allowed)

    if uploaded is None:
        render_sidebar(page=0)
        render_welcome()
        return

    ok, message = is_valid_file(uploaded.name, uploaded.size)
    if not ok:
        render_sidebar(page=0, uploaded=uploaded)
        st.error(message)
        return

    file_bytes = uploaded.getvalue()
    file_key = f"{uploaded.name}|{uploaded.size}"

    # A new file starts again at the first step
    if st.session_state.get("active_file") != file_key:
        st.session_state["active_file"] = file_key
        st.session_state["page"] = 0

    try:
        raw = load_raw(file_bytes, uploaded.name)
    except ValueError as e:
        render_sidebar(page=0, uploaded=uploaded)
        st.error(f"Could not load this file: {e}")
        return

    page = st.session_state["page"]
    render_sidebar(page=page, uploaded=uploaded, file_key=file_key)

    if page == 0:
        page_profile(raw)
        return

    if page == 1:
        page_clean(file_bytes, uploaded.name, file_key)
        return

    # Pages 2 to 9 need cleaning to have been run and answered
    decision = st.session_state.get(f"decision|{file_key}")
    if file_key not in st.session_state["cleaned_files"] or decision is None:
        st.session_state["page"] = 1
        st.rerun()

    score_text = st.session_state.get(f"score_text|{file_key}")
    run_key = f"{file_key}|{decision}"
    raw, cleaned, report, charts = run_pipeline(file_bytes, uploaded.name, decision)
    ctx = {
        "raw": raw, "cleaned": cleaned, "report": report, "charts": charts,
        "file_name": uploaded.name, "score_text": score_text,
    }
    page_results(ctx, page, file_key, run_key)


if __name__ == "__main__":
    main()