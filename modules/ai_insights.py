"""
modules/ai_insights.py
Turns the cleaning results and the chart numbers into plain-English
explanations, using the AI (Claude).

Rules this module follows:
- Every number the AI sees is taken from the code (the cleaned data,
  the cleaning report and the chart data). The AI explains them; it
  does not calculate new ones.
- Every number in the AI's reply is checked against the numbers in the
  summary; any unmatched number is marked as [unchecked].
- Only summaries are sent: counts, averages, category totals. No raw
  rows are sent, so no individual person's record leaves the machine.
- The AI is told not to claim causes from patterns in the data.
- If there is no API key, or the API cannot be reached, this module
  returns a clear message instead of crashing, and the rest of the app
  keeps working.
"""

import json
import math
import re

MAX_CHART_POINTS = 12   # max numbers per trace given to the AI
MAX_CHARTS = 8

SYSTEM_PROMPT = (
    "You explain data analysis results to a non-technical reader. "
    "Use only the numbers provided. Do not invent figures. "
    "Describe patterns and differences (for example, 'the rate is higher for X than for Y'). "
    "Never say that one factor causes another; say it is associated with, or related to. "
    "Keep the language simple and short. Reply with valid JSON only."
)

_INTERVAL_RE = re.compile(
    r"^[\(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\)\]]$"
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z_])(-?\d[\d,]*(?:\.\d+)?)(%?)(?![A-Za-z_])")


def _format_number(value):
    """Format numbers cleanly: integers without '.0', decimals rounded to <= 2 places."""
    if value is None:
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)

    if math.isnan(num) or math.isinf(num):
        return "N/A"

    rounded = round(num, 2)
    if rounded == int(rounded):
        return str(int(rounded))
    # Strip trailing zero so 56.10 -> "56.1" while 96.43 -> "96.43"
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def _snap_bound(val):
    """Snap pandas qcut slightly-shifted interval edges like 32.999 to clean 33."""
    if abs(val - round(val)) < 0.015:
        return _format_number(round(val))
    return _format_number(val)


def _clean_label(label):
    """Convert raw interval labels like '(32.999, 59.0]' to '33 to 59'."""
    text = str(label).strip()
    m = _INTERVAL_RE.match(text)
    if m:
        low = float(m.group(1))
        high = float(m.group(2))
        return f"{_snap_bound(low)} to {_snap_bound(high)}"
    return text


def _axis_label(fig):
    """Extract a readable measure/axis label from a Plotly figure layout."""
    if fig is None or not getattr(fig, "layout", None):
        return ""

    layout = fig.layout
    y_title = getattr(getattr(layout, "yaxis", None), "title", None)
    x_title = getattr(getattr(layout, "xaxis", None), "title", None)
    y_txt = (getattr(y_title, "text", None) or "").strip()
    x_txt = (getattr(x_title, "text", None) or "").strip()

    # Check if secondary y-axis exists (e.g. dual line chart)
    y2_title = getattr(getattr(layout, "yaxis2", None), "title", None)
    y2_txt = (getattr(y2_title, "text", None) or "").strip()

    first_trace = fig.data[0] if fig.data else None
    kind = getattr(first_trace, "type", "") if first_trace is not None else ""
    orient = getattr(first_trace, "orientation", None) if first_trace is not None else None

    if kind == "pie":
        return "Share / Count"
    if kind == "histogram":
        return "Frequency distribution"
    if orient == "h" and x_txt:
        return x_txt
    if y_txt and y2_txt:
        return f"{y_txt} & {y2_txt}"
    if y_txt:
        return y_txt
    return x_txt


def chart_numbers(fig, max_points=MAX_CHART_POINTS):
    """
    Pull the plotted numbers out of ALL traces of a Plotly figure as readable
    label/value pairs. Supports pie/donut, multi-series bar/scatter/line,
    histograms (summary stats), and funnels. Returns [] for unsupported tables.
    """
    if fig is None or not fig.data:
        return []

    pairs = []
    multi_trace = len(fig.data) > 1

    for idx, trace in enumerate(fig.data):
        kind = getattr(trace, "type", "")
        trace_name = str(getattr(trace, "name", "") or "").strip()

        if kind == "histogram":
            vals = []
            for raw in (trace.x if trace.x is not None else []):
                try:
                    f = float(raw)
                    if not math.isnan(f):
                        vals.append(f)
                except (TypeError, ValueError):
                    continue
            if vals:
                vals_sorted = sorted(vals)
                n = len(vals_sorted)
                mid = vals_sorted[n // 2] if n % 2 else (vals_sorted[n // 2 - 1] + vals_sorted[n // 2]) / 2
                mean_v = sum(vals_sorted) / n
                prefix = f"{trace_name} " if multi_trace and trace_name else ""
                for stat_lbl, stat_val in [
                    (f"{prefix}Count", n),
                    (f"{prefix}Min", vals_sorted[0]),
                    (f"{prefix}Median", mid),
                    (f"{prefix}Mean", mean_v),
                    (f"{prefix}Max", vals_sorted[-1]),
                ]:
                    pairs.append({"label": stat_lbl, "value": _format_number(stat_val)})
            continue

        if kind == "pie":
            labels = list(trace.labels) if trace.labels is not None else []
            values = list(trace.values) if trace.values is not None else []
            pie_nums = []
            for v in values:
                try:
                    fv = float(v)
                    if not math.isnan(fv):
                        pie_nums.append(fv)
                except (TypeError, ValueError):
                    pass
            pie_total = sum(pie_nums)
            # Subplots (e.g. target_age_gender_donut) have a trace name per group
            subplot_prefix = trace_name if multi_trace and trace_name else ""
            for label, value in list(zip(labels, values))[:max_points]:
                clean_lbl = _clean_label(label)
                full_lbl = f"{subplot_prefix} - {clean_lbl}" if subplot_prefix and clean_lbl != subplot_prefix else clean_lbl
                formatted = _format_number(value)
                if formatted != "N/A":
                    if pie_total > 0:
                        try:
                            pct_str = _format_number(float(value) / pie_total * 100)
                            formatted = f"{formatted} ({pct_str}%)"
                        except (TypeError, ValueError):
                            pass
                    pairs.append({"label": full_lbl, "value": formatted})
            continue

        if kind == "funnel" and trace.x is not None and trace.y is not None:
            labels, values = list(trace.y), list(trace.x)
        elif kind in ("bar", "scatter") and trace.x is not None and trace.y is not None:
            if getattr(trace, "orientation", None) == "h":
                labels, values = list(trace.y), list(trace.x)
            else:
                labels, values = list(trace.x), list(trace.y)
        else:
            continue

        texts = list(trace.text) if getattr(trace, "text", None) is not None and not isinstance(trace.text, str) else []
        for pt_i, (label, value) in enumerate(list(zip(labels, values))[:max_points]):
            clean_lbl = _clean_label(label)
            # Include trace name on multi-trace charts unless it duplicates the bar label (e.g. color=x)
            if multi_trace and trace_name and not re.fullmatch(r"trace \d+", trace_name):
                full_lbl = clean_lbl if clean_lbl == trace_name else f"{trace_name} - {clean_lbl}"
            else:
                full_lbl = clean_lbl
            formatted = _format_number(value)
            if formatted != "N/A":
                if pt_i < len(texts) and texts[pt_i] is not None:
                    pct_m = re.search(r"(-?\d+(?:\.\d+)?)\s*%", str(texts[pt_i]))
                    if pct_m:
                        try:
                            pct_num = float(pct_m.group(1))
                            if abs(pct_num - float(value)) > 0.2:
                                formatted = f"{formatted} ({_format_number(pct_num)}%)"
                        except (TypeError, ValueError):
                            pass
                pairs.append({"label": full_lbl, "value": formatted})

    return pairs[: max_points * max(len(fig.data), 1)]


def pending_decisions(report):
    """
    Open questions that a person must answer before the results are final.
    Built from the cleaning report by code, so it never depends on the AI
    remembering to mention them.
    """
    items = []
    for col, r in report.get("adaptive_score_ranges", {}).items():
        if r.get("action") == "needs_decision":
            values = ", ".join(
                f"row {idx} = {_format_number(val)}" for idx, val in r["flagged_values"]
            )
            items.append(
                f"{col}: {_format_number(r['count_above'])} score(s) above 100 ({values}). "
                "Not yet decided: keep or remove."
            )
    return items


def build_summary(cleaned_df, report, charts):
    """
    Build the plain-text summary the AI will read. Contains only counts,
    rates, open-decision numbers and chart numbers. No raw rows.
    charts: list of (title, figure, reason) as produced by the charts module.
    """
    lines = []
    lines.append(
        f"Dataset after cleaning: {len(cleaned_df)} rows, {len(cleaned_df.columns)} columns."
    )

    lines.append("Cleaning actions:")
    lines.append(f"- Duplicate rows removed: {_format_number(report.get('duplicates_removed', 0))}")
    lines.append(f"- Rows removed for missing ID: {_format_number(report.get('rows_removed_missing_id', 0))}")
    lines.append(f"- Columns dropped for too much missing data: {_format_number(report.get('columns_dropped', 0))}")
    if report.get("typo_merges"):
        n = sum(len(v) for v in report["typo_merges"].values())
        lines.append(f"- Similar spellings merged: {_format_number(n)} group(s)")

    missing = [(c, p) for c, p in report.get("missing_after", {}).items() if p and p > 0]
    if missing:
        lines.append(
            "Columns that still had missing values before filling: "
            + ", ".join(f"{c} ({_format_number(p)}%)" for c, p in missing[:10])
        )

    decisions = pending_decisions(report)
    if decisions:
        lines.append("OPEN DECISIONS (must be mentioned, not treated as final):")
        for item in decisions:
            lines.append(f"- {item}")

    lines.append("Charts shown to the user:")
    for i, (title, fig, reason) in enumerate(charts[:MAX_CHARTS], 1):
        axis_lbl = _axis_label(fig)
        header = f"Chart {i}: {title}"
        if axis_lbl:
            header += f" [Measures: {axis_lbl}]"
        lines.append(header)
        if reason:
            lines.append(f"  Purpose: {reason}")
        points = chart_numbers(fig)
        if points:
            lines.append(
                "  Numbers: " + "; ".join(f"{p['label']} = {p['value']}" for p in points)
            )
    return "\n".join(lines)


def _extract_known_numbers(summary_text):
    """Collect every numeric value present in summary_text (including open decisions)."""
    known = set()
    for match in _NUMBER_RE.finditer(summary_text):
        raw = match.group(1).replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            continue
        known.add(round(val, 2))
        known.add(val)
    return known


def _verify_numbers(text, known_numbers):
    """
    Check every number in an AI reply against the summary numbers.
    A whole number is accepted if it matches a summary figure once rounded
    (so 78 matches 78.2). A trailing % stays attached to its number.
    Returns (annotated_text, unchecked_list).
    """
    unchecked = []

    def _matches(val, token):
        if round(val, 2) in known_numbers or val in known_numbers:
            return True
        # Rounded match: the AI wrote a whole number, the summary has decimals
        if "." not in token:
            for k in known_numbers:
                if round(k) == val:
                    return True
        return False

    def _replace(match):
        token = match.group(1)
        pct = match.group(2)
        try:
            val = float(token.replace(",", ""))
        except ValueError:
            return token + pct

        # Skip chart references like "Chart 3"
        start = match.start(1)
        prefix = text[max(0, start - 6):start].lower()
        if prefix.endswith("chart "):
            return token + pct

        if _matches(val, token):
            return token + pct

        unchecked.append(token)
        return f"{token}{pct} [unchecked]"

    annotated = _NUMBER_RE.sub(_replace, text)
    return annotated, unchecked


def _parse_json(text):
    """Read JSON explicitly from first '{' to last '}' with clear error reporting."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("The AI reply did not contain valid JSON braces ('{' ... '}').")
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as e:
        raise ValueError(f"Could not parse the AI reply as JSON ({e.msg} at position {e.pos}).") from e


def explain(summary_text, chart_titles):
    """
    Ask the AI for an overall summary and one explanation per chart number.
    Verifies every number in the AI reply against numbers in summary_text.

    Returns a dict:
      {
        "available": True,
        "overall": "...",
        "charts": {"title": "explanation", ...},
        "unchecked_numbers": [...]
      }
    or, when the AI cannot be used:
      {"available": False, "message": "why it could not run"}
    """
    try:
        from utils.llm_client import ask_llm
    except Exception as e:  # pragma: no cover - import problem
        return {"available": False, "message": f"AI module not available: {e}"}

    numbered_titles = "\n".join(f"- Chart {i}: {t}" for i, t in enumerate(chart_titles, 1))
    prompt = (
        "Here are the results of an analysis.\n\n"
        f"{summary_text}\n\n"
        "Reply with JSON only, in this exact shape:\n"
        '{"overall": "3 to 5 plain sentences on the main findings", '
        '"charts": [{"chart": 1, "explanation": "1 to 3 plain sentences"}]}\n'
        "Include one entry for each chart number below, matching the integer chart number:\n"
        f"{numbered_titles}"
    )

    try:
        text = ask_llm(prompt, system=SYSTEM_PROMPT, max_tokens=1500)
        data = _parse_json(text)
    except RuntimeError as e:
        return {"available": False, "message": str(e)}
    except Exception as e:
        return {"available": False, "message": f"The AI could not be reached or replied badly: {e}"}

    known_numbers = _extract_known_numbers(summary_text)
    all_unchecked = []

    raw_overall = str(data.get("overall", "")).strip()
    checked_overall, overall_bad = _verify_numbers(raw_overall, known_numbers)
    all_unchecked.extend(overall_bad)

    title_lookup = {i: t for i, t in enumerate(chart_titles, 1)}
    chart_map = {}
    for item in data.get("charts", []):
        if not isinstance(item, dict):
            continue
        matched_title = None
        if "chart" in item:
            try:
                matched_title = title_lookup.get(int(item["chart"]))
            except (TypeError, ValueError):
                matched_title = None
        # Graceful fallback if model also returned a title string
        if matched_title is None and item.get("title") in chart_titles:
            matched_title = str(item["title"])

        if matched_title:
            raw_exp = str(item.get("explanation", "")).strip()
            checked_exp, exp_bad = _verify_numbers(raw_exp, known_numbers)
            all_unchecked.extend(exp_bad)
            chart_map[matched_title] = checked_exp

    return {
        "available": True,
        "overall": checked_overall,
        "charts": chart_map,
        "unchecked_numbers": all_unchecked,
    }


def generate_insights(cleaned_df, report, charts):
    """
    Main entry point used by the app.
    Open decisions are added by code, after the AI reply, so they always
    appear even if the AI leaves them out.
    """
    summary = build_summary(cleaned_df, report, charts)
    titles = [title for title, _, _ in charts[:MAX_CHARTS]]
    result = explain(summary, titles)

    decisions = pending_decisions(report)
    if decisions:
        note = "Open decision(s) - the results are not final until these are answered: " + " | ".join(decisions)
        result["open_decisions"] = decisions
        if result.get("available"):
            result["overall"] = (result.get("overall", "") + "\n\n" + note).strip()
        else:
            result["message"] = result.get("message", "") + "\n" + note
    else:
        result["open_decisions"] = []
    return result


if __name__ == "__main__":
    print("Run this module from the app, or call generate_insights(cleaned, report, charts).")