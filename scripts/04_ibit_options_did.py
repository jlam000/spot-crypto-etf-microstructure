"""
Paper #13 Deepening Module:
The Listed ETF Options Shock (November 19, 2024 IBIT Options Launch vs. April 9, 2025 ETHA Options Approval).
Tests whether U.S. OCC-listed Spot ETF options causally compressed implied volatility (DVOL),
realized volatility (RV30), variance risk premia (VRP = DVOL - RV30), and pulled incremental
24/7 volume/variance into U.S. Wall Street cash hours under BTC-vs-ETH staggered Diff-in-Diff.

Generates:
  - data/tables/table7_ibit_options_staggered_did.csv
  - paper/figures/fig6_ibit_options_launch_did.png
  - paper/arxiv/figures/fig6_ibit_options_launch_did.png
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "data" / "tables"
FIG = ROOT / "paper" / "figures"
ARX = ROOT / "paper" / "arxiv" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ARX.mkdir(parents=True, exist_ok=True)

ANN = 365.0
ETH_ETF_START = "2024-07-23"      # Both BTC & ETH have Spot ETFs, neither has listed US ETF options
IBIT_OPT_LAUNCH = "2024-11-19"    # Nasdaq IBIT options launch (BTC treated, ETH control!)
ETHA_OPT_APPROVAL = "2025-04-09"  # SEC approves ETHA options (control becomes treated)


def hac_diff_reg(diff_y: pd.Series, treat: pd.Series, maxlags: int = 10):
    d = pd.DataFrame({"y": diff_y, "tr": treat}).dropna()
    m = sm.OLS(d["y"], sm.add_constant(d["tr"])).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return m, len(d)


def main() -> None:
    dvol = pd.read_csv(RAW / "deribit_dvol_daily.csv")
    dv_w = dvol.pivot(index="date", columns="asset", values="dvol_close").sort_index()
    dv_w.columns = ["dvol_btc", "dvol_eth"]

    b_btc = pd.read_csv(RAW / "binance_1d_btc.csv")
    b_eth = pd.read_csv(RAW / "binance_1d_eth.csv")
    # Inspect date column name flexibly
    dcol_b = "date" if "date" in b_btc.columns else b_btc.columns[0]
    ccol_b = "close" if "close" in b_btc.columns else "Close"
    s_btc = b_btc.set_index(dcol_b)[ccol_b].astype(float).sort_index()
    s_eth = b_eth.set_index(dcol_b)[ccol_b].astype(float).sort_index()
    # Normalize index to YYYY-MM-DD
    s_btc.index = pd.to_datetime(s_btc.index).strftime("%Y-%m-%d")
    s_eth.index = pd.to_datetime(s_eth.index).strftime("%Y-%m-%d")

    rv_btc = s_btc.pct_change().rolling(30).std() * math.sqrt(ANN) * 100.0
    rv_eth = s_eth.pct_change().rolling(30).std() * math.sqrt(ANN) * 100.0

    sd = pd.read_csv(PROC / "staggered_did_daily_panel.csv").rename(columns={"ny_date": "date"}).set_index("date")

    df = dv_w.join(rv_btc.rename("rv30_btc"), how="inner").join(rv_eth.rename("rv30_eth"), how="inner").join(sd[["btc_cash_vol_sh", "eth_cash_vol_sh", "btc_cash_var_sh", "eth_cash_var_sh"]], how="left")
    df["vrp_btc"] = df["dvol_btc"] - df["rv30_btc"]
    df["vrp_eth"] = df["dvol_eth"] - df["rv30_eth"]

    # BTC minus ETH differences (exact two-way Asset + Date FE reduction!)
    df["diff_dvol"] = df["dvol_btc"] - df["dvol_eth"]
    df["diff_rv30"] = df["rv30_btc"] - df["rv30_eth"]
    df["diff_vrp"] = df["vrp_btc"] - df["vrp_eth"]
    df["diff_cash_vol"] = df["btc_cash_vol_sh"] - df["eth_cash_vol_sh"]
    df["diff_cash_var"] = df["btc_cash_var_sh"] - df["eth_cash_var_sh"]

    df = df.reset_index().sort_values("date").reset_index(drop=True)

    # Treatment indicators
    df["tr_ibit_opt"] = (df["date"] >= IBIT_OPT_LAUNCH).astype(float)
    df["tr_etha_opt"] = (df["date"] >= ETHA_OPT_APPROVAL).astype(float)
    df["did_opt_staggered"] = df["tr_ibit_opt"] - df["tr_etha_opt"]  # +1 strictly during 2024-11-19..2025-04-08

    # Window 1: Clean Pre-vs-Staggered Options Window (2024-07-23 .. 2025-04-08, N=260 days; both have Spot ETFs, only BTC gets options on Nov 19!)
    w_clean = df[(df["date"] >= ETH_ETF_START) & (df["date"] < ETHA_OPT_APPROVAL)].copy()
    # Window 2: Full Post-Both-Spot-ETFs Staggered DiD (2024-07-23 .. 2026-12-22, testing whether gap closes again after ETHA options launch!)
    w_full = df[df["date"] >= ETH_ETF_START].copy()
    # Window 3: Placebo check inside Pre-Options era (2024-07-23 .. 2024-11-18, placebo cut at 2024-09-20)
    w_plac = df[(df["date"] >= ETH_ETF_START) & (df["date"] < IBIT_OPT_LAUNCH)].copy()
    w_plac["placebo_tr"] = (w_plac["date"] >= "2024-09-20").astype(float)

    rows = []
    outcomes = [
        ("Implied Volatility (DVOL, pts)", "diff_dvol", "dvol_btc", "dvol_eth"),
        ("30d Realized Volatility (RV30, %)", "diff_rv30", "rv30_btc", "rv30_eth"),
        ("Variance Risk Premium (DVOL-RV30, pts)", "diff_vrp", "vrp_btc", "vrp_eth"),
        ("U.S. Cash-Hour Volume Share (%)", "diff_cash_vol", "btc_cash_vol_sh", "eth_cash_vol_sh"),
        ("U.S. Cash-Hour Variance Share (%)", "diff_cash_var", "btc_cash_var_sh", "eth_cash_var_sh"),
    ]
    for lbl, dcol, bcol, ecol in outcomes:
        # 1. Clean Window (2024-07-23 .. 2025-04-08)
        m1, n1 = hac_diff_reg(w_clean[dcol], w_clean["tr_ibit_opt"], maxlags=10)
        pre_b = float(w_clean[w_clean["tr_ibit_opt"] == 0][bcol].mean())
        post_b = float(w_clean[w_clean["tr_ibit_opt"] == 1][bcol].mean())
        pre_e = float(w_clean[w_clean["tr_ibit_opt"] == 0][ecol].mean())
        post_e = float(w_clean[w_clean["tr_ibit_opt"] == 1][ecol].mean())
        rows.append(
            {
                "window": "Clean_BTC_Only_Opt (2024-07..2025-04)",
                "outcome": lbl,
                "n_days": n1,
                "btc_pre": round(pre_b, 2),
                "btc_post": round(post_b, 2),
                "eth_pre": round(pre_e, 2),
                "eth_post": round(post_e, 2),
                "did_coef": round(float(m1.params["tr"]), 3),
                "se_hac10": round(float(m1.bse["tr"]), 3),
                "t_hac10": round(float(m1.tvalues["tr"]), 2),
                "p_val": round(float(m1.pvalues["tr"]), 5),
            }
        )
        # 2. Post-Both-Options vs Pre-Options Event Study (2025-04-09..2026-12-22 vs 2024-07-23..2024-11-18)
        w_both = df[(df["date"] >= ETH_ETF_START) & ((df["date"] < IBIT_OPT_LAUNCH) | (df["date"] >= ETHA_OPT_APPROVAL))].copy()
        w_both["is_both"] = (w_both["date"] >= ETHA_OPT_APPROVAL).astype(float)
        m2, n2 = hac_diff_reg(w_both[dcol], w_both["is_both"], maxlags=10)
        rows.append(
            {
                "window": "Both_Opt_vs_Pre (2025-04..2026-12)",
                "outcome": lbl,
                "n_days": n2,
                "btc_pre": round(pre_b, 2),
                "btc_post": round(float(w_both[w_both["is_both"] == 1][bcol].mean()), 2),
                "eth_pre": round(pre_e, 2),
                "eth_post": round(float(w_both[w_both["is_both"] == 1][ecol].mean()), 2),
                "did_coef": round(float(m2.params["tr"]), 3),
                "se_hac10": round(float(m2.bse["tr"]), 3),
                "t_hac10": round(float(m2.tvalues["tr"]), 2),
                "p_val": round(float(m2.pvalues["tr"]), 5),
            }
        )
        # 3. Pre-Options Placebo (2024-09-20 cut inside 2024-07-23..2024-11-18)
        mp, np_n = hac_diff_reg(w_plac[dcol], w_plac["placebo_tr"], maxlags=7)
        rows.append(
            {
                "window": "Placebo_PreOpt (2024-09-20 cut)",
                "outcome": lbl,
                "n_days": np_n,
                "btc_pre": np.nan,
                "btc_post": np.nan,
                "eth_pre": np.nan,
                "eth_post": np.nan,
                "did_coef": round(float(mp.params["tr"]), 3),
                "se_hac10": round(float(mp.bse["tr"]), 3),
                "t_hac10": round(float(mp.tvalues["tr"]), 2),
                "p_val": round(float(mp.pvalues["tr"]), 5),
            }
        )

    t7 = pd.DataFrame(rows)
    t7.to_csv(TAB / "table7_ibit_options_staggered_did.csv", index=False)

    # Generate Figure 6 (300 DPI)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))
    sub_plot = df[df["date"] >= "2024-06-01"].copy()
    dts = pd.to_datetime(sub_plot["date"])

    # Panel A: BTC minus ETH DVOL Gap across the 3 institutional regimes
    ax1.plot(dts, sub_plot["diff_dvol"].rolling(7).mean(), color="#1B365D", lw=2.1, label="7d Avg (BTC DVOL - ETH DVOL, pts)")
    ax1.axhline(0, color="black", lw=0.7, ls=":")
    ax1.axvspan(pd.Timestamp(IBIT_OPT_LAUNCH), pd.Timestamp(ETHA_OPT_APPROVAL), color="#DC2626", alpha=0.12,
                label="Staggered Window: IBIT Options Live, ETHA Unapproved")
    ax1.axvline(pd.Timestamp(ETH_ETF_START), color="#008080", ls="--", lw=1.3, label="Jul 23, 2024: ETHA Spot ETF Live")
    ax1.axvline(pd.Timestamp(IBIT_OPT_LAUNCH), color="#DC2626", ls="--", lw=1.4, label="Nov 19, 2024: IBIT Options Launch")
    ax1.axvline(pd.Timestamp(ETHA_OPT_APPROVAL), color="#6D28D9", ls="--", lw=1.4, label="Apr 9, 2025: ETHA Options Approved")
    ax1.set_ylabel("BTC minus ETH Implied Volatility (DVOL pts)")
    ax1.set_title("A. BTC - ETH DVOL Gap Around IBIT & ETHA Options Launches")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.tick_params(axis="x", rotation=25)
    ax1.legend(loc="lower left", fontsize=7.3)

    # Panel B: Clean Staggered DiD Estimates (2024-07-23..2025-04-08) with 95% HAC-10 CI
    cl = t7[t7["window"].str.startswith("Clean_BTC_Only")].copy()
    short = ["DVOL\n(pts)", "RV30\n(%)", "VRP\n(pts)", "US Cash\nVol (%)", "US Cash\nVar (%)"]
    coefs = cl["did_coef"].to_numpy()
    ses = cl["se_hac10"].to_numpy()
    tvals = cl["t_hac10"].to_numpy()
    cols = ["#DC2626" if c < 0 else "#008080" for c in coefs]
    x = np.arange(len(short))
    bars = ax2.bar(x, coefs, yerr=1.96 * ses, capsize=4, color=cols, alpha=0.85, width=0.55)
    ax2.axhline(0, color="black", lw=0.8)
    for xi, c, se, tv in zip(x, coefs, ses, tvals):
        y_txt = c + 1.96 * se + 0.6 if c >= 0 else c - 1.96 * se - 1.6
        ax2.text(xi, y_txt, f"{c:+.2f}\n(t={tv:+.1f})", ha="center", va="bottom" if c >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=8.5)
    ax2.set_ylabel("Staggered DiD Treatment Effect (BTC - ETH)")
    ax2.set_ylim(min(coefs - 1.96 * ses) - 4.5, max(coefs + 1.96 * ses) + 4.0)
    ax2.set_title("B. IBIT Options Staggered DiD Estimates (95% HAC-10 CI)")

    fig.tight_layout()
    for d in (FIG, ARX):
        fig.savefig(d / "fig6_ibit_options_launch_did.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("=== TABLE 7: IBIT OPTIONS LAUNCH STAGGERED DIFF-IN-DIFF ===")
    print(t7.to_string(index=False))
    print("PAPER13_OPTIONS_DID_COMPLETE")


if __name__ == "__main__":
    main()
