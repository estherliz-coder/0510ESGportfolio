"""Build the monthly stock-level machine learning panel.

This script constructs a stock-month panel for predicting next-month
stock-level excess returns. It uses only monthly stock data, monthly turnover,
monthly CSI300 index returns, daily risk-free rates aggregated to month-end,
and annual ESG data that are already lagged in the source file.

Outputs
-------
data/processed/model_panel_monthly_2015_2024.csv
results/data_quality_report_monthly_2015_2024.csv
results/data_quality_report_monthly_2015_2024.md
results/data_quality_report.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "月度数据"
OUTPUT_PANEL = ROOT / "data" / "processed" / "model_panel_monthly_2015_2024.csv"
OUTPUT_REPORT_CSV = ROOT / "results" / "data_quality_report_monthly_2015_2024.csv"
OUTPUT_REPORT_MD = ROOT / "results" / "data_quality_report_monthly_2015_2024.md"
OUTPUT_REPORT_MD_SIMPLE = ROOT / "results" / "data_quality_report.md"
OUTPUT_CLEAN_PANEL = ROOT / "data" / "processed" / "model_panel_monthly_clean.csv"
OUTPUT_CLEAN_REPORT = ROOT / "results" / "model_panel_monthly_clean_report.csv"

WARMUP_START_MONTH = "2013-01"
START_MONTH = "2015-01"
FEATURE_END_MONTH = "2024-11"
LABEL_END_MONTH = "2024-12"

FEATURE_COLS = [
    "MOM1",
    "MOM3",
    "MOM6",
    "MOM12",
    "MA3_ratio",
    "MA6_ratio",
    "MA12_ratio",
    "RSI6",
    "RSI12",
    "SIZE",
    "DOLVOL",
    "TURN",
    "ESG_lag",
    "DISAGREE_lag",
]

CORE_COLS = [
    *FEATURE_COLS,
    "y_next",
]

WINSOR_COLS_BEFORE_LABEL_SHIFT = [
    "Mretwd",
    "Rf",
    "Idxrtn",
    "ExRet",
    *FEATURE_COLS,
]


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read CSV files exported with possible UTF-8 BOM."""
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


def normalize_code(series: pd.Series) -> pd.Series:
    """Return a 6-character stock code string series."""
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)


def normalize_month(series: pd.Series) -> pd.Series:
    """Return YYYY-MM month strings."""
    return pd.PeriodIndex(series.astype(str).str.slice(0, 7), freq="M").astype(str)


def to_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def rolling_compound_return(s: pd.Series, window: int) -> pd.Series:
    """Compound monthly returns over a trailing window."""
    return (1.0 + s).rolling(window=window, min_periods=window).apply(np.prod, raw=True) - 1.0


def rsi_from_price(price: pd.Series, window: int) -> pd.Series:
    """Compute RSI from monthly closing prices within one stock."""
    delta = price.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return rsi


def winsorize_series(s: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """Winsorize a numeric series using full-sample quantiles."""
    if s.dropna().empty:
        return s
    lo, hi = s.quantile([lower, upper])
    return s.clip(lower=lo, upper=hi)


def standardize_by_month(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Cross-sectionally standardize features within each month."""
    for col in cols:
        mean = df.groupby("month")[col].transform("mean")
        std = df.groupby("month")[col].transform("std")
        z = (df[col] - mean) / std
        df[col] = z.mask(std == 0, 0.0)
    return df


def load_stock_pool() -> pd.DataFrame:
    pool = read_csv(ROOT / "股票池.csv", dtype={"code": str})
    pool["code"] = normalize_code(pool["code"])
    return pool[["code", "stock_name", "industry_code", "industry_name"]].drop_duplicates("code")


def load_monthly_returns(pool_codes: set[str]) -> pd.DataFrame:
    cols = ["Stkcd", "Trdmnt", "Mclsprc", "Mnvaltrd", "Msmvttl", "Mretwd"]
    df = read_csv(DATA_DIR / "TRD_Mnth.csv", dtype={"Stkcd": str}, usecols=cols)
    df = df.rename(columns={"Stkcd": "code", "Trdmnt": "month"})
    df["code"] = normalize_code(df["code"])
    df["month"] = normalize_month(df["month"])
    df = to_numeric(df, ["Mclsprc", "Mnvaltrd", "Msmvttl", "Mretwd"])
    df = df[df["code"].isin(pool_codes)].copy()
    return df


def load_turnover(pool_codes: set[str]) -> pd.DataFrame:
    df = read_csv(
        DATA_DIR / "LIQ_TOVER_M.csv",
        dtype={"Stkcd": str},
        usecols=["Stkcd", "Trdmnt", "ToverOsM"],
    )
    df = df.rename(columns={"Stkcd": "code", "Trdmnt": "month", "ToverOsM": "TURN"})
    df["code"] = normalize_code(df["code"])
    df["month"] = normalize_month(df["month"])
    df = to_numeric(df, ["TURN"])
    df = df[df["code"].isin(pool_codes)].copy()
    return df


def load_risk_free_rate() -> pd.DataFrame:
    rf = read_csv(DATA_DIR / "TRD_Nrrate.csv", dtype={"Nrr1": str})
    rf = rf[rf["Nrr1"].astype(str).str.strip() == "NRI01"].copy()
    rf["date"] = pd.to_datetime(rf["Clsdt"], errors="coerce")
    rf["month"] = rf["date"].dt.to_period("M").astype(str)
    rf["Rf"] = pd.to_numeric(rf["Nrrmtdt"], errors="coerce") / 100.0
    rf = (
        rf.sort_values("date")
        .groupby("month", as_index=False)
        .tail(1)[["month", "Rf"]]
        .sort_values("month")
        .reset_index(drop=True)
    )
    return rf


def load_csi300_returns() -> pd.DataFrame:
    idx = read_csv(DATA_DIR / "IDX_Idxtrdmth.csv", dtype={"Indexcd": str})
    idx["Indexcd"] = normalize_code(idx["Indexcd"])
    idx = idx[idx["Indexcd"] == "000300"].copy()
    idx = idx.rename(columns={"Month": "month"})
    idx["month"] = normalize_month(idx["month"])
    idx = to_numeric(idx, ["Idxrtn"])
    return idx[["month", "Idxrtn"]]


def load_esg(pool_codes: set[str]) -> pd.DataFrame:
    esg = read_csv(ROOT / "ESG评分及分歧数据.csv", dtype={"code": str})
    esg["code"] = normalize_code(esg["code"])
    esg["year"] = pd.to_numeric(esg["年份"], errors="coerce").astype("Int64")
    esg = esg.rename(
        columns={
            "ESG_rank": "ESG_lag",
            "ESG_uncertainty": "DISAGREE_lag",
        }
    )
    esg = to_numeric(esg, ["ESG_lag", "DISAGREE_lag"])
    esg = esg[esg["code"].isin(pool_codes)].copy()
    return esg[["code", "year", "ESG_lag", "DISAGREE_lag"]].drop_duplicates(["code", "year"])


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["code", "month_period"]).copy()
    grouped = panel.groupby("code", group_keys=False)

    panel["MOM1"] = panel["Mretwd"]
    for window in (3, 6, 12):
        panel[f"MOM{window}"] = grouped["Mretwd"].transform(
            lambda s, w=window: rolling_compound_return(s, w)
        )
        panel[f"MA{window}_ratio"] = grouped["Mclsprc"].transform(
            lambda s, w=window: s / s.rolling(window=w, min_periods=w).mean() - 1.0
        )

    panel["RSI6"] = grouped["Mclsprc"].transform(lambda s: rsi_from_price(s, 6))
    panel["RSI12"] = grouped["Mclsprc"].transform(lambda s: rsi_from_price(s, 12))

    panel["SIZE"] = np.log(panel["Msmvttl"].where(panel["Msmvttl"] > 0))
    panel["DOLVOL"] = np.log(panel["Mnvaltrd"].where(panel["Mnvaltrd"] > 0))
    return panel


def comparison_metrics(panel: pd.DataFrame) -> dict[str, object]:
    """Compute the old no-warmup diagnostics for before/after reporting."""
    old = panel[(panel["month"] >= START_MONTH) & (panel["month"] <= LABEL_END_MONTH)].copy()
    old = add_features(old)
    old["ExRet"] = old["Mretwd"] - old["Rf"]
    old = old.sort_values(["code", "month_period"]).copy()
    old["y_next"] = old.groupby("code")["ExRet"].shift(-1)
    old = old[old["y_next"].notna()].copy()

    tracked_cols = ["MOM12", "MA12_ratio", "RSI12"]
    early_months = ["2015-01", "2015-02", "2015-03"]
    metrics: dict[str, object] = {
        "before_total_observations": int(len(old)),
    }
    for col in tracked_cols:
        metrics[f"before_missing_rate::{col}"] = float(old[col].isna().mean())

    for month in early_months:
        month_df = old[old["month"] == month]
        for col in tracked_cols:
            metrics[f"before_missing_rate::{month}::{col}"] = float(month_df[col].isna().mean())
    return metrics


def build_panel() -> tuple[pd.DataFrame, dict[str, object]]:
    pool = load_stock_pool()
    pool_codes = set(pool["code"])

    monthly = load_monthly_returns(pool_codes)
    turnover = load_turnover(pool_codes)
    rf = load_risk_free_rate()
    idx = load_csi300_returns()
    esg = load_esg(pool_codes)

    stats: dict[str, object] = {
        "stock_pool_count": len(pool_codes),
        "monthly_rows_raw_after_pool_filter": len(monthly),
        "turnover_rows_raw_after_pool_filter": len(turnover),
        "rf_months": rf["month"].nunique(),
        "index_months": idx["month"].nunique(),
        "esg_stock_year_rows": len(esg),
    }

    panel = monthly.merge(turnover, on=["code", "month"], how="left", validate="one_to_one")
    stats["rows_after_turnover_merge"] = len(panel)
    panel = panel.merge(rf, on="month", how="left", validate="many_to_one")
    stats["rows_after_rf_merge"] = len(panel)
    panel = panel.merge(idx, on="month", how="left", validate="many_to_one")
    stats["rows_after_index_merge"] = len(panel)

    panel["year"] = pd.PeriodIndex(panel["month"], freq="M").year
    panel = panel.merge(esg, on=["code", "year"], how="left", validate="many_to_one")
    stats["rows_after_esg_merge"] = len(panel)
    stats["rf_match_rate_before_filter"] = float(panel["Rf"].notna().mean())
    stats["esg_match_rate_before_filter"] = float(panel["ESG_lag"].notna().mean())

    panel["month_period"] = pd.PeriodIndex(panel["month"], freq="M")
    panel = panel[
        (panel["month"] >= WARMUP_START_MONTH) & (panel["month"] <= LABEL_END_MONTH)
    ].copy()
    stats["rows_after_warmup_period_filter"] = len(panel)
    stats.update(comparison_metrics(panel))

    panel = add_features(panel)
    panel["ExRet"] = panel["Mretwd"] - panel["Rf"]
    for col in WINSOR_COLS_BEFORE_LABEL_SHIFT:
        if col in panel.columns:
            panel[col] = winsorize_series(panel[col])

    # Build the final label after winsorizing ExRet so the saved y_next is
    # exactly the same-stock next-month value of the saved ExRet column.
    panel = panel.sort_values(["code", "month_period"]).copy()
    panel["y_next"] = panel.groupby("code")["ExRet"].shift(-1)
    panel = panel[
        (panel["month"] >= START_MONTH) & (panel["month"] <= FEATURE_END_MONTH)
    ].copy()
    stats["rows_after_model_period_filter"] = len(panel)
    stats["rows_before_drop_missing_y_next"] = len(panel)
    panel = panel[panel["y_next"].notna()].copy()
    stats["rows_after_drop_missing_y_next"] = len(panel)

    panel = standardize_by_month(panel, FEATURE_COLS)

    keep_cols = [
        "code",
        "month",
        "year",
        "Mretwd",
        "Rf",
        "Idxrtn",
        "ExRet",
        "y_next",
        *FEATURE_COLS,
    ]
    panel = panel[keep_cols].sort_values(["code", "month"]).reset_index(drop=True)
    return panel, stats


def assert_panel_integrity(panel: pd.DataFrame) -> None:
    """Run lightweight integrity checks for the generated panel."""
    if not panel["code"].str.fullmatch(r"\d{6}").all():
        raise ValueError("Not all stock codes are 6-digit strings.")
    if not panel["month"].str.fullmatch(r"\d{4}-\d{2}").all():
        raise ValueError("Not all month values are in YYYY-MM format.")
    if panel.duplicated(["code", "month"]).any():
        dupes = panel.loc[panel.duplicated(["code", "month"], keep=False), ["code", "month"]]
        raise ValueError(f"Duplicate code-month keys detected:\n{dupes.head()}")
    if panel["y_next"].isna().any():
        raise ValueError("Final panel still contains missing y_next values.")

    check = panel.sort_values(["code", "month"]).copy()
    expected = check.groupby("code")["ExRet"].shift(-1)
    comparable = expected.notna()
    max_diff = (check.loc[comparable, "y_next"] - expected.loc[comparable]).abs().max()
    if pd.notna(max_diff) and max_diff > 1e-10:
        raise ValueError(f"y_next integrity check failed. Max diff={max_diff}")


def make_quality_report(panel: pd.DataFrame, stats: dict[str, object]) -> tuple[pd.DataFrame, str]:
    if panel.empty:
        raise ValueError("Final panel is empty; cannot create a quality report.")

    summary_rows = [
        ("sample_start_month", panel["month"].min()),
        ("sample_end_month", panel["month"].max()),
        ("final_retained_month", panel["month"].max()),
        ("stock_count", int(panel["code"].nunique())),
        ("total_observations", int(len(panel))),
        ("monthly_avg_stock_count", float(panel.groupby("month")["code"].nunique().mean())),
    ]
    summary_rows.extend((k, v) for k, v in stats.items())

    missing_rows = [
        (f"missing_rate::{col}", float(panel[col].isna().mean())) for col in panel.columns
    ]
    comparison_cols = ["MOM12", "MA12_ratio", "RSI12"]
    early_months = ["2015-01", "2015-02", "2015-03"]
    comparison_rows = []
    for col in comparison_cols:
        before = stats.get(f"before_missing_rate::{col}")
        after = float(panel[col].isna().mean())
        comparison_rows.append((f"comparison_missing_rate::{col}::before", before))
        comparison_rows.append((f"comparison_missing_rate::{col}::after", after))
        if before is not None:
            comparison_rows.append((f"comparison_missing_rate::{col}::improvement", before - after))
    for month in early_months:
        month_df = panel[panel["month"] == month]
        for col in comparison_cols:
            before = stats.get(f"before_missing_rate::{month}::{col}")
            after = float(month_df[col].isna().mean())
            comparison_rows.append((f"comparison_missing_rate::{month}::{col}::before", before))
            comparison_rows.append((f"comparison_missing_rate::{month}::{col}::after", after))
            if before is not None:
                comparison_rows.append(
                    (f"comparison_missing_rate::{month}::{col}::improvement", before - after)
                )
    comparison_rows.append(("comparison_total_observations::before", stats.get("before_total_observations")))
    comparison_rows.append(("comparison_total_observations::after", int(len(panel))))

    yearly_rows = [
        (f"yearly_observations::{year}", int(count))
        for year, count in panel.groupby("year").size().items()
    ]

    report = pd.DataFrame(
        summary_rows + missing_rows + comparison_rows + yearly_rows,
        columns=["metric", "value"],
    )

    variable_missing = panel.isna().mean().rename("missing_rate").reset_index()
    variable_missing = variable_missing.rename(columns={"index": "variable"})
    yearly_counts = panel.groupby("year").size().rename("observations").reset_index()
    monthly_counts = panel.groupby("month")["code"].nunique().rename("stock_count").reset_index()
    comparison_table = []
    for col in comparison_cols:
        before = stats.get(f"before_missing_rate::{col}")
        after = float(panel[col].isna().mean())
        comparison_table.append(
            {
                "item": col,
                "before_missing_rate": before,
                "after_missing_rate": after,
                "improvement": None if before is None else before - after,
            }
        )
    comparison_table.append(
        {
            "item": "total_observations",
            "before_missing_rate": stats.get("before_total_observations"),
            "after_missing_rate": len(panel),
            "improvement": len(panel) - stats.get("before_total_observations", len(panel)),
        }
    )
    comparison_table = pd.DataFrame(comparison_table)

    early_comparison_rows = []
    for month in early_months:
        month_df = panel[panel["month"] == month]
        for col in comparison_cols:
            before = stats.get(f"before_missing_rate::{month}::{col}")
            after = float(month_df[col].isna().mean())
            early_comparison_rows.append(
                {
                    "month": month,
                    "variable": col,
                    "before_missing_rate": before,
                    "after_missing_rate": after,
                    "improvement": None if before is None else before - after,
                }
            )
    early_comparison = pd.DataFrame(early_comparison_rows)

    md_lines = [
        "# Data Quality Report",
        "",
        "## Summary",
        "",
        f"- Feature warmup history used: {WARMUP_START_MONTH} to {LABEL_END_MONTH}",
        f"- Modeling feature months: {panel['month'].min()} to {panel['month'].max()}",
        f"- Final retained month: {panel['month'].max()}",
        f"- Stock count: {panel['code'].nunique()}",
        f"- Total observations: {len(panel)}",
        f"- Monthly average stock count: {panel.groupby('month')['code'].nunique().mean():.2f}",
        f"- ESG match rate before sample filters: {stats.get('esg_match_rate_before_filter'):.4f}",
        f"- Risk-free rate match rate before sample filters: {stats.get('rf_match_rate_before_filter'):.4f}",
        "",
        "## Before/After Rolling Feature Comparison",
        "",
        "Before means the old logic that computed rolling features only after filtering to 2015 onward.",
        "",
        comparison_table.to_markdown(index=False),
        "",
        "## Early-Month Rolling-12 Missing Rate Comparison",
        "",
        early_comparison.to_markdown(index=False),
        "",
        "## Missing Rates",
        "",
        variable_missing.to_markdown(index=False),
        "",
        "## Yearly Observations",
        "",
        yearly_counts.to_markdown(index=False),
        "",
        "## Monthly Stock Counts",
        "",
        monthly_counts.to_markdown(index=False),
        "",
    ]
    return report, "\n".join(md_lines)


def make_clean_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop observations with missing core features or label."""
    before_n = len(panel)
    clean = panel.dropna(subset=CORE_COLS).copy()
    after_n = len(clean)

    missing_rates = clean[CORE_COLS].isna().mean()
    lowest_months = clean.groupby("month").size().rename("n_obs").sort_values().head(10)

    summary_rows = [
        ("deleted_observations", before_n - after_n),
        ("clean_total_observations", after_n),
        ("clean_stock_count", clean["code"].nunique()),
        ("clean_sample_start_month", clean["month"].min()),
        ("clean_sample_end_month", clean["month"].max()),
        ("all_core_missing_rates_zero", bool((missing_rates == 0).all())),
    ]
    missing_rows = [
        (f"missing_rate::{col}", float(rate)) for col, rate in missing_rates.items()
    ]
    low_month_rows = [
        (f"lowest_monthly_count::{month}", int(count))
        for month, count in lowest_months.items()
    ]
    report = pd.DataFrame(summary_rows + missing_rows + low_month_rows, columns=["metric", "value"])
    return clean, report


def main() -> None:
    OUTPUT_PANEL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)

    panel, stats = build_panel()
    assert_panel_integrity(panel)
    report, report_md = make_quality_report(panel, stats)
    clean_panel, clean_report = make_clean_panel(panel)

    panel.to_csv(OUTPUT_PANEL, index=False, encoding="utf-8-sig")
    clean_panel.to_csv(OUTPUT_CLEAN_PANEL, index=False, encoding="utf-8-sig")
    report.to_csv(OUTPUT_REPORT_CSV, index=False, encoding="utf-8-sig")
    clean_report.to_csv(OUTPUT_CLEAN_REPORT, index=False, encoding="utf-8-sig")
    OUTPUT_REPORT_MD.write_text(report_md, encoding="utf-8")
    OUTPUT_REPORT_MD_SIMPLE.write_text(report_md, encoding="utf-8")

    print(f"Saved panel: {OUTPUT_PANEL}")
    print(f"Saved clean panel: {OUTPUT_CLEAN_PANEL}")
    print(f"Saved quality report CSV: {OUTPUT_REPORT_CSV}")
    print(f"Saved clean report CSV: {OUTPUT_CLEAN_REPORT}")
    print(f"Saved quality report MD: {OUTPUT_REPORT_MD}")
    print(f"Saved quality report MD: {OUTPUT_REPORT_MD_SIMPLE}")
    print(
        "Final panel:",
        f"{panel['month'].min()} to {panel['month'].max()},",
        f"{panel['code'].nunique()} stocks,",
        f"{len(panel)} observations",
    )
    print(
        "Clean panel:",
        f"{clean_panel['month'].min()} to {clean_panel['month'].max()},",
        f"{clean_panel['code'].nunique()} stocks,",
        f"{len(clean_panel)} observations,",
        f"deleted {len(panel) - len(clean_panel)} observations",
    )


if __name__ == "__main__":
    main()
