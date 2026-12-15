"""
Unit 5 - Data Analytics with Python and Data Storage Reflection
Launch into Computing (LIC25_PCOM7E), University of Essex Online

Dataset : UCI Bank Marketing, "bank-additional-full.csv"
          41,188 telemarketing calls made by a Portuguese retail bank,
          May 2008 - November 2010 (Moro, Cortez and Rita, 2014).
          https://doi.org/10.24432/C5K306  (licence: CC BY 4.0)

Usage   : python bank_marketing_analysis.py bank-additional-full.csv
Output  : cleaned CSV, a text summary and four PNG charts in ./output
Requires: pandas, matplotlib
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY,
    "xtick.color": GREY, "ytick.color": GREY,
    "grid.color": "#e7e7e7", "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


# --------------------------------------------------------------------------
# 1. Load
# --------------------------------------------------------------------------
def load(path: str) -> pd.DataFrame:
    """The raw file is semicolon-separated with quoted text fields."""
    return pd.read_csv(path, sep=";")


# --------------------------------------------------------------------------
# 2. Clean
# --------------------------------------------------------------------------
def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    log = {"rows_raw": len(df)}

    # 2.1 Column names: dots -> underscores, so they are valid identifiers
    df.columns = [c.replace(".", "_") for c in df.columns]

    # 2.2 Rebuild the calendar year. The file has no year column, but the
    #     rows are in date order (May 2008 -> Nov 2010), so the year rolls
    #     over every time the month number goes backwards.
    #     This must happen BEFORE any row is removed or re-ordered.
    month_no = df["month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    df["year"] = 2008 + (month_no.diff() < 0).cumsum()
    df["period"] = pd.PeriodIndex.from_fields(year=df["year"], month=month_no, freq="M")

    # 2.3 Remove exact duplicate records
    dup = df.duplicated(subset=list(raw.columns.str.replace(".", "_")))
    log["duplicates_removed"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)

    # 2.4 The text label "unknown" is the dataset's missing-value marker
    cat_cols = df.select_dtypes(include=["object", "string"]).columns
    df[cat_cols] = df[cat_cols].replace("unknown", pd.NA)
    log["missing_by_column"] = df[cat_cols].isna().sum().loc[lambda s: s > 0].to_dict()

    # 2.5 pdays = 999 is a sentinel meaning "never contacted before".
    #     Keep that fact as a flag and blank the fake number.
    df["previously_contacted"] = df["pdays"] != 999
    df["pdays"] = df["pdays"].where(df["previously_contacted"])

    # 2.6 Target: "yes"/"no" -> 1/0 so that the mean is the subscription rate
    df["subscribed"] = (df["y"] == "yes").astype(int)
    df = df.drop(columns="y")

    # 2.7 Sanity checks on ranges
    assert df["age"].between(17, 100).all()
    assert (df["duration"] >= 0).all() and (df["campaign"] >= 1).all()

    log["rows_clean"] = len(df)
    return df, log


# --------------------------------------------------------------------------
# 3. Analyse
# --------------------------------------------------------------------------
def analyse(df: pd.DataFrame) -> dict:
    out = {}
    num = ["age", "duration", "campaign", "previous", "euribor3m"]
    out["descriptive"] = df[num].agg(["mean", "median", "std", "min", "max"]).T.round(2)
    out["overall_rate"] = df["subscribed"].mean()

    def rate_by(col):
        g = df.groupby(col, observed=True)["subscribed"].agg(calls="size", rate="mean")
        return g.sort_values("rate", ascending=False)

    out["by_job"] = rate_by("job")
    out["by_contact"] = rate_by("contact")
    out["by_poutcome"] = rate_by("poutcome")
    out["by_education"] = rate_by("education")

    out["monthly"] = df.groupby("period").agg(
        calls=("subscribed", "size"),
        rate=("subscribed", "mean"),
        euribor3m=("euribor3m", "mean"),
    )

    corr_cols = ["subscribed", "age", "duration", "campaign", "previous",
                 "emp_var_rate", "cons_price_idx", "cons_conf_idx",
                 "euribor3m", "nr_employed"]
    out["corr"] = df[corr_cols].corr(method="pearson").round(2)
    return out


# --------------------------------------------------------------------------
# 4. Visualise
# --------------------------------------------------------------------------
def chart_job(res, outdir):
    d = res["by_job"].sort_values("rate")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.barh(d.index, d["rate"] * 100, color=BLUE, height=0.62)
    ax.axvline(res["overall_rate"] * 100, color=GREY, lw=1, ls="--")
    ax.text(res["overall_rate"] * 100 + 0.4, -0.75,
            f"all clients {res['overall_rate']:.1%}", color=GREY, fontsize=9, va="center")
    for b, n in zip(bars, d["calls"]):
        ax.text(b.get_width() + 0.4, b.get_y() + b.get_height() / 2,
                f"{b.get_width():.1f}%  (n={n:,})", va="center", fontsize=9, color="#191919",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(0, 40)
    ax.set_ylim(-1.2, len(d) - 0.4)
    ax.set_xlabel("Clients who subscribed to a term deposit (%)")
    ax.set_title("Students and retirees subscribe at more than twice the overall rate")
    ax.grid(axis="x")
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(outdir / "fig1_subscription_by_job.png", dpi=200)
    plt.close(fig)


def chart_trend(res, outdir):
    m = res["monthly"]
    # Re-index to every calendar month so that months without calls show as
    # gaps instead of being bridged by a straight line.
    m = m.reindex(pd.period_range(m.index.min(), m.index.max(), freq="M"))
    x = m.index.to_timestamp()
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.8), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1, 1]})
    series = [
        (m["rate"] * 100, "Subscription rate (%)", BLUE),
        (m["euribor3m"], "Euribor 3-month rate (%)", ORANGE),
        (m["calls"] / 1000, "Calls made (thousands)", GREY),
    ]
    for ax, (y, label, colour) in zip(axes, series):
        ax.plot(x, y, color=colour, lw=2, marker="o", ms=4)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
        ax.tick_params(length=0)
    axes[0].set_title("Subscription rate rose as interest rates collapsed and call volume fell")
    axes[2].set_xlabel("Month of call (gaps are months with no calls; Oct and Dec 2008 have fewer than 70 calls)")
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(outdir / "fig2_monthly_trend.png", dpi=200)
    plt.close(fig)


def chart_corr(res, outdir):
    c = res["corr"]
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", ["#c8501a", "#efefef", "#1757ac"])           # two hues, grey midpoint
    im = ax.imshow(c, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(c)), c.index)
    for i in range(len(c)):
        for j in range(len(c)):
            v = c.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else "#191919")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Pearson correlation between numeric variables")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlation coefficient (r)")
    fig.tight_layout()
    fig.savefig(outdir / "fig3_correlation_heatmap.png", dpi=200)
    plt.close(fig)


def chart_poutcome(df, res, outdir):
    """Two categorical views side by side: contact channel and previous outcome."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, key, title in [(axes[0], "by_contact", "By contact channel"),
                           (axes[1], "by_poutcome", "By outcome of previous campaign")]:
        d = res[key].sort_values("rate")
        bars = ax.bar(d.index, d["rate"] * 100, color=BLUE, width=0.55)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                    f"{b.get_height():.1f}%", ha="center", fontsize=9, color="#191919")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y")
        ax.tick_params(length=0)
    axes[0].set_ylabel("Subscription rate (%)")
    axes[0].set_ylim(0, 75)
    fig.suptitle("Past success is the strongest categorical signal",
                 x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "fig4_contact_and_previous_outcome.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# 5. Run
# --------------------------------------------------------------------------
def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "bank-additional-full.csv"
    outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("output")
    outdir.mkdir(parents=True, exist_ok=True)

    raw = load(src)
    df, log = clean(raw)
    res = analyse(df)

    df.to_csv(outdir / "bank_marketing_clean.csv", index=False)
    chart_job(res, outdir)
    chart_trend(res, outdir)
    chart_corr(res, outdir)
    chart_poutcome(df, res, outdir)

    pd.set_option("display.width", 160)
    lines = [
        "UNIT 5 - BANK MARKETING ANALYSIS SUMMARY", "=" * 44,
        f"Rows loaded            : {log['rows_raw']:,}",
        f"Duplicates removed     : {log['duplicates_removed']}",
        f"Rows after cleaning    : {log['rows_clean']:,}",
        f"'unknown' -> missing   : {log['missing_by_column']}",
        f"Never contacted before : {(~df['previously_contacted']).mean():.1%} (pdays = 999)",
        f"Period covered         : {df['period'].min()} to {df['period'].max()}",
        f"Overall subscription   : {res['overall_rate']:.2%}",
        "", "Descriptive statistics", str(res["descriptive"]),
        "", "Subscription rate by job", str(res["by_job"].round(3)),
        "", "Subscription rate by contact channel", str(res["by_contact"].round(3)),
        "", "Subscription rate by previous outcome", str(res["by_poutcome"].round(3)),
        "", "Subscription rate by education", str(res["by_education"].round(3)),
        "", "Monthly trend", str(res["monthly"].round(3)),
        "", "Correlation with 'subscribed'",
        str(res["corr"]["subscribed"].drop("subscribed").sort_values()),
    ]
    text = "\n".join(lines)
    (outdir / "analysis_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
