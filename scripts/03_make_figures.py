"""
Step 3 (Paper #13): Generate 5 publication-grade 300-DPI figures for
Spot Crypto ETFs & 24/7 Microstructure (including Staggered BTC-vs-ETH DiD & OOS AP Payoffs).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "data" / "tables"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})


def make_fig1() -> None:
    y15 = pd.read_csv(RAW_DIR / "yahoo_etf_15m.csv")
    y15["dt_ny"] = pd.to_datetime(y15["ts_ms"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    y15["ny_hhmm"] = y15["dt_ny"].dt.strftime("%H:%M")
    y15["dvol_M"] = (y15["close"] * y15["volume"]) / 1e6

    b15 = pd.read_csv(RAW_DIR / "binance_15m_btc.csv")
    b15["dt_ny"] = pd.to_datetime(b15["ts_ms"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    b15["ny_hhmm"] = b15["dt_ny"].dt.strftime("%H:%M")
    b15 = b15[b15["dt_ny"].dt.day_of_week < 5]

    t1a = pd.read_csv(TAB_DIR / "table1a_pre_post_etf_diurnal.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), dpi=300)

    # Panel A: Normalized Intraday Volume Profile (% of Cash Session Vol per 15m slot)
    series_cfg = [
        ("IBIT", "IBIT Spot BTC (2.29x Close)", "#0f4c81", "-", 2.1),
        ("ETHA", "ETHA Spot ETH (2.24x Close)", "#059669", "-", 1.9),
        ("BITO", "BITO Futures Placebo (0.66x)", "#d97706", "--", 1.8),
    ]
    slots = sorted(y15[y15["ny_hhmm"].between("09:30", "15:45")]["ny_hhmm"].unique())
    x = np.arange(len(slots))
    for sym, lbl, c, ls, lw in series_cfg:
        s = y15[(y15["symbol"] == sym) & (y15["ny_hhmm"].isin(slots))].groupby("ny_hhmm")["dvol_M"].mean().reindex(slots)
        pct = s / s.sum() * 100.0
        ax1.plot(x, pct.values, label=lbl, color=c, linestyle=ls, linewidth=lw, marker="o", ms=2.8)

    b_slot = (b15[b15["ny_hhmm"].isin(slots)].groupby("ny_hhmm")["quote_vol"].mean() / 1e6).reindex(slots)
    b_pct = b_slot / b_slot.sum() * 100.0
    ax1.plot(x, b_pct.values, label="Binance BTC Spot (0.96x)", color="#475569", linestyle=":", linewidth=1.8)

    tick_idx = [i for i, s in enumerate(slots) if s in {"09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:45"}]
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels([slots[i] for i in tick_idx], fontsize=8.5)
    ax1.set_ylabel("Share of Cash-Session Volume (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. 15-Min Bell: Physical Spot ETFs vs. Futures & 24/7 Placebos", fontsize=10.2, fontweight="bold", pad=10)
    ax1.set_ylim(0, 21.5)
    ax1.grid(True, alpha=0.6)
    ax1.annotate("AP Close Auction\nIBIT 2.29x / ETHA 2.24x\n(vs. BITO 0.66x)", xy=(len(slots)-1, 5.15),
                 xytext=(len(slots)-13.2, 10.5),
                 arrowprops=dict(arrowstyle="->", color="#0f4c81", lw=1.1), fontsize=8.3, fontweight="bold", color="#0f4c81")
    ax1.legend(loc="upper center", frameon=True, fontsize=8.0, framealpha=0.92)

    # Panel B: Pre vs Post ETF U.S. Cash Hours Share (BTC & ETH)
    cats = ["BTC Volume\nShare (%)", "BTC Variance\nShare (%)", "ETH Volume\nShare (%)", "ETH Variance\nShare (%)"]
    pre_vals = [
        t1a[(t1a["asset"] == "BTC") & (t1a["era"] == "Pre-ETF") & (t1a["session"].str.contains("Cash"))]["vol_share_pct"].iloc[0],
        t1a[(t1a["asset"] == "BTC") & (t1a["era"] == "Pre-ETF") & (t1a["session"].str.contains("Cash"))]["var_share_pct"].iloc[0],
        t1a[(t1a["asset"] == "ETH") & (t1a["era"] == "Pre-ETF") & (t1a["session"].str.contains("Cash"))]["vol_share_pct"].iloc[0],
        t1a[(t1a["asset"] == "ETH") & (t1a["era"] == "Pre-ETF") & (t1a["session"].str.contains("Cash"))]["var_share_pct"].iloc[0],
    ]
    post_vals = [
        t1a[(t1a["asset"] == "BTC") & (t1a["era"] == "Post-ETF") & (t1a["session"].str.contains("Cash"))]["vol_share_pct"].iloc[0],
        t1a[(t1a["asset"] == "BTC") & (t1a["era"] == "Post-ETF") & (t1a["session"].str.contains("Cash"))]["var_share_pct"].iloc[0],
        t1a[(t1a["asset"] == "ETH") & (t1a["era"] == "Post-ETF") & (t1a["session"].str.contains("Cash"))]["vol_share_pct"].iloc[0],
        t1a[(t1a["asset"] == "ETH") & (t1a["era"] == "Post-ETF") & (t1a["session"].str.contains("Cash"))]["var_share_pct"].iloc[0],
    ]
    y = np.arange(len(cats))
    h = 0.34
    ax2.barh(y + h/2, pre_vals, height=h, color="#94a3b8", label="Pre-ETF Baseline (2021-2024)")
    ax2.barh(y - h/2, post_vals, height=h, color="#0f4c81", label="Post-ETF Era (through Dec 2026)")
    for i in range(len(cats)):
        diff = post_vals[i] - pre_vals[i]
        ax2.text(post_vals[i] + 0.7, y[i] - h/2, f"{post_vals[i]:.1f}% (+{diff:.1f} pp)", va="center", fontsize=8.0, fontweight="bold", color="#0f4c81")
        ax2.text(pre_vals[i] + 0.7, y[i] + h/2, f"{pre_vals[i]:.1f}%", va="center", fontsize=8.0, color="#475569")
    ax2.axvline(20.83, color="#dc2626", ls="--", lw=1.2, label="Uniform Clock Benchmark (35/168h = 20.8%)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.8)
    ax2.set_ylim(4.55, -0.55)
    ax2.set_xlabel("Share of 24/7 Weekly Asset Total (%)", fontsize=9.5)
    ax2.set_xlim(0, 54)
    ax2.set_title("B. Wall Street Cash-Window Shift Across BTC & ETH (50,397h Each)", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.legend(loc="lower right", frameon=True, fontsize=7.8, framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig1_diurnal_bell_and_close_auction.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    p = pd.read_csv(PROC_DIR / "etf_daily_panel.csv", index_col=0, parse_dates=True)
    p_btc = p.dropna(subset=["IBIT_adj", "FBTC_adj", "GBTC_adj", "BITO_adj", "spot_btc_c"]).copy()
    p_eth = p.loc[p.index >= "2024-07-23"].dropna(subset=["ETHA_dvol_M", "ETHE_dvol_M"]).copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), dpi=300)

    # Panel A: Low-fee Consolidation in Both Markets (IBIT vs GBTC/BITO & ETHA vs ETHE)
    ibit_sh = (p_btc["IBIT_dvol_M"] / p_btc["etf_total_dvol_M"] * 100).rolling(20).mean()
    bito_sh = (p_btc["BITO_dvol_M"] / p_btc["etf_total_dvol_M"] * 100).rolling(20).mean()
    gbtc_sh = (p_btc["GBTC_dvol_M"] / p_btc["etf_total_dvol_M"] * 100).rolling(20).mean()
    etha_sh = (p_eth["ETHA_dvol_M"] / p_eth["eth_etf_total_dvol_M"] * 100).rolling(20).mean()

    ax1.plot(etha_sh.index, etha_sh, label="ETHA Share of ETH ETFs (25 bps -> 90.9%)", color="#059669", lw=2.0, ls="--")
    ax1.plot(ibit_sh.index, ibit_sh, label="IBIT Share of BTC ETFs (25 bps -> 58.0%)", color="#0f4c81", lw=2.0)
    ax1.plot(bito_sh.index, bito_sh, label="BITO Futures Share (95 bps, Jul-26 spike)", color="#d97706", lw=1.6)
    ax1.plot(gbtc_sh.index, gbtc_sh, label="GBTC Trust Share (150 bps -> 4.0%)", color="#dc2626", lw=1.6)
    ax1.set_title("A. Winner-Take-Most Low-Fee Consolidation (BTC & ETH ETFs)", fontsize=10.2, fontweight="bold", pad=10)
    ax1.set_ylabel("20-Day MA Dollar-Volume Share (%)", fontsize=9.5)
    ax1.set_ylim(0, 102)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="center left", frameon=True, fontsize=7.9, framealpha=0.92)

    # Panel B: Cumulative Total Return Index (Adj. Close)
    idx_cols = [
        ("spot_btc_c", "Binance BTC Spot (-0.95% CAGR)", "#1e293b", "-", 2.0),
        ("IBIT_adj", "IBIT Spot ETF (-1.77% CAGR)", "#0f4c81", "-", 1.8),
        ("FBTC_adj", "FBTC Spot ETF (-1.74% CAGR)", "#059669", "--", 1.5),
        ("GBTC_adj", "GBTC Trust ETF (-2.23% CAGR)", "#dc2626", "-.", 1.5),
        ("BITO_adj", "BITO Futures Total Ret (-6.42% CAGR)", "#d97706", "-", 2.1),
    ]
    for col, lbl, c, ls, lw in idx_cols:
        norm = 100.0 * p_btc[col] / p_btc[col].iloc[0]
        ax2.plot(p_btc.index, norm, label=lbl, color=c, linestyle=ls, linewidth=lw)
    ax2.axhline(100.0, color="#94a3b8", lw=0.8, ls=":")
    ax2.set_title("B. Cumulative Total Return Index (Launch = 100, Adj. Close)", fontsize=10.2, fontweight="bold", pad=10)
    ax2.set_ylabel("Indexed Total Value (2024-01-11 = 100)", fontsize=9.5)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.9, framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig2_etf_share_migration_and_drag.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    p = pd.read_csv(PROC_DIR / "etf_daily_panel.csv", index_col=0, parse_dates=True)
    g = p.dropna(subset=["ibit_gap_ret", "btc_dark_ret", "ibit_cash_ret", "btc_cash_ret"]).copy()
    g["ibit_gap_pct"] = g["ibit_gap_ret"] * 100.0
    g["btc_dark_pct"] = g["btc_dark_ret"] * 100.0
    g["ibit_prem_lag"] = (g["ibit_cash_ret"] - g["btc_cash_ret"]).shift(1) * 100.0
    g["gap_resid"] = g["ibit_gap_pct"] - g["btc_dark_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300)

    wknd = g[g["is_monday"] == 1]
    wkdy = g[g["is_monday"] == 0]
    ax1.scatter(wkdy["btc_dark_pct"], wkdy["ibit_gap_pct"], s=14, alpha=0.45, color="#0f4c81", label=f"Tue-Fri Overnight (n={len(wkdy)})")
    ax1.scatter(wknd["btc_dark_pct"], wknd["ibit_gap_pct"], s=24, alpha=0.80, color="#d97706", marker="^", label=f"Monday Weekend Gap (n={len(wknd)})")
    x_grid = np.linspace(g["btc_dark_pct"].quantile(0.01), g["btc_dark_pct"].quantile(0.99), 100)
    ax1.plot(x_grid, x_grid, color="#64748b", ls="--", lw=1.1, label="45° Identity (Beta = 1.00)")
    b1, a1 = np.polyfit(g["btc_dark_pct"], g["ibit_gap_pct"], 1)
    ax1.plot(x_grid, a1 + b1 * x_grid, color="#dc2626", lw=1.8, label=f"OLS Fit: Beta = {b1:.3f} (R2 = 0.820)")
    ax1.set_title("A. Overnight & Weekend Price Discovery Pass-Through", fontsize=10.3, fontweight="bold", pad=10)
    ax1.set_xlabel("Binance BTC Dark-Window Return (16:00-09:00 ET, %)", fontsize=9.2)
    ax1.set_ylabel("IBIT Open Gap Return (Prev Close to 09:30 Open, %)", fontsize=9.2)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0, framealpha=0.92)

    rev = g.dropna(subset=["ibit_prem_lag", "gap_resid"]).copy()
    rev_trim = rev[(rev["ibit_prem_lag"].abs() < 2.5) & (rev["gap_resid"].abs() < 4.5)].copy()
    ax2.scatter(rev_trim["ibit_prem_lag"], rev_trim["gap_resid"], s=11, alpha=0.28, color="#64748b", label=f"Daily Observations (n={len(rev)})")
    rev["bin"] = pd.qcut(rev["ibit_prem_lag"], 12, duplicates="drop")
    binned = rev.groupby("bin", observed=True)[["ibit_prem_lag", "gap_resid"]].mean()
    ax2.plot(binned["ibit_prem_lag"], binned["gap_resid"], "o-", color="#0f4c81", ms=6, lw=1.6, label="12-Quantile Portfolio Means")
    b2, a2 = np.polyfit(rev["ibit_prem_lag"], rev["gap_resid"], 1)
    xg2 = np.linspace(-1.5, 1.5, 80)
    ax2.plot(xg2, a2 + b2 * xg2, color="#dc2626", lw=2.0, label=f"Reversion Slope = {b2:.3f} (t = -2.36)")
    ax2.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax2.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax2.set_xlim(-1.6, 1.6)
    ax2.set_ylim(-2.5, 2.5)
    ax2.set_title("B. AP Arbitrage Mean-Reversion at Next Open Bell", fontsize=10.3, fontweight="bold", pad=10)
    ax2.set_xlabel("Lagged Intraday Residual: IBIT Cash - BTC Cash (%)", fontsize=9.2)
    ax2.set_ylabel("Next-Day Open Gap Residual: IBIT Gap - BTC Dark (%)", fontsize=9.2)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0, framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig3_weekend_gap_passthrough.png", dpi=300)
    plt.close(fig)


def make_fig4() -> None:
    yf = pd.read_csv(RAW_DIR / "yahoo_etf_daily.csv")
    b_btc = pd.read_csv(RAW_DIR / "binance_1d_btc.csv").set_index("date")
    b_eth = pd.read_csv(RAW_DIR / "binance_1d_eth.csv").set_index("date")
    dvol = pd.read_csv(RAW_DIR / "deribit_dvol_daily.csv").pivot(index="date", columns="asset", values="dvol_close")

    mac = yf.pivot(index="date", columns="symbol", values="close")[["^GSPC"]].dropna().sort_index()
    mac["gspc_pct"] = np.log(mac["^GSPC"] / mac["^GSPC"].shift(1)) * 100.0
    eq_b = b_btc[["close"]].join(mac[["gspc_pct"]], how="inner").sort_index()
    eq_b["ret"] = np.log(eq_b["close"] / eq_b["close"].shift(1)) * 100.0
    eq_e = b_eth[["close"]].join(mac[["gspc_pct"]], how="inner").sort_index()
    eq_e["ret"] = np.log(eq_e["close"] / eq_e["close"].shift(1)) * 100.0
    rc_b = eq_b.dropna()["ret"].rolling(90).corr(eq_b.dropna()["gspc_pct"])
    rc_e = eq_e.dropna()["ret"].rolling(90).corr(eq_e.dropna()["gspc_pct"])

    full_btc = b_btc.join(dvol.rename(columns={"BTC": "dvol_btc"})).loc[: "2026-12-22"].copy()
    full_btc["d_dvol"] = full_btc["dvol_btc"].diff()
    full_btc["dow"] = pd.to_datetime(full_btc.index).day_of_week
    full_btc["post_etf"] = full_btc.index >= "2024-01-11"
    dow_pre = full_btc[~full_btc["post_etf"]].groupby("dow")["d_dvol"].mean()
    dow_post = full_btc[full_btc["post_etf"]].groupby("dow")["d_dvol"].mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300)

    ax1.plot(pd.to_datetime(rc_b.index), rc_b.values, color="#0f4c81", lw=1.7, label="BTC vs. S&P 500 (Post-ETF Corr = 0.404)")
    ax1.plot(pd.to_datetime(rc_e.index), rc_e.values, color="#059669", lw=1.4, alpha=0.85, label="ETH vs. S&P 500 (Post-ETF Corr = 0.484)")
    ax1.axvline(pd.Timestamp("2024-01-11"), color="#dc2626", ls="--", lw=1.3, label="BTC ETF Launch (2024-01-11)")
    ax1.axvline(pd.Timestamp("2024-07-23"), color="#d97706", ls=":", lw=1.4, label="ETH ETF Launch (2024-07-23)")
    ax1.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax1.set_title("A. Rolling 90-Day Macro-Equity Correlation (BTC & ETH)", fontsize=10.2, fontweight="bold", pad=10)
    ax1.set_ylabel("90-Trading-Day Return Correlation", fontsize=9.5)
    ax1.set_ylim(-0.35, 0.85)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower right", frameon=True, fontsize=7.6, framealpha=0.92)

    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    x = np.arange(7)
    w = 0.36
    ax2.bar(x - w/2, [dow_pre[i] for i in range(7)], width=w, color="#94a3b8", label="Pre-ETF (2021-2024, Mean DVOL 69.9)")
    ax2.bar(x + w/2, [dow_post[i] for i in range(7)], width=w, color="#d97706", alpha=0.9, label="Post-ETF (2024-2026, Mean DVOL 49.3)")
    ax2.axhline(0.0, color="#334155", lw=0.9)
    ax2.axvspan(4.5, 6.5, color="#fef3c7", alpha=0.55, zorder=0, label="Weekend Dark Window (Sat-Sun)")
    for i in [0, 5, 6]:
        ax2.text(i + w/2, dow_post[i] + (0.05 if dow_post[i] >= 0 else -0.11), f"{dow_post[i]:+.2f}",
                 ha="center", fontsize=7.8, fontweight="bold", color="#b45309")
    ax2.set_xticks(x)
    ax2.set_xticklabels(days, fontsize=9)
    ax2.set_ylabel("Mean Daily Change in BTC DVOL (pts)", fontsize=9.5)
    ax2.set_title("B. Day-of-Week Implied Volatility Dynamics (Deribit DVOL)", fontsize=10.2, fontweight="bold", pad=10)
    ax2.set_ylim(-1.45, 1.85)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8, framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig4_macro_beta_and_weekend_dvol.png", dpi=300)
    plt.close(fig)


def make_fig5() -> None:
    did = pd.read_csv(PROC_DIR / "staggered_did_daily_panel.csv", index_col=0, parse_dates=True)
    t6 = pd.read_csv(TAB_DIR / "table6_ap_arb_and_robustness.csv")
    arb = t6[t6["test_type"].str.startswith("OOS AP Arb")].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300)

    # Panel A: BTC - ETH US Cash Volume Share Spread (30-Day MA) highlighting Staggered ETF Window
    sp_ma = did["diff_vol_sh"].rolling(30).mean().dropna()
    ax1.plot(sp_ma.index, sp_ma.values, color="#0f4c81", lw=1.7, label="30-Day MA: BTC minus ETH Cash Vol Share (pp)")
    t_btc = pd.Timestamp("2024-01-11")
    t_eth = pd.Timestamp("2024-07-23")
    ax1.axvspan(t_btc, t_eth, color="#fef3c7", alpha=0.85, label="Staggered Window: BTC Treated, ETH Control")
    ax1.axvline(t_btc, color="#dc2626", ls="--", lw=1.3)
    ax1.axvline(t_eth, color="#059669", ls="--", lw=1.3)
    ax1.axhline(0.0, color="#64748b", ls=":", lw=0.9)
    ax1.annotate("DiD = +2.75 pp\n(t = 5.94, p < 0.0001)", xy=(pd.Timestamp("2024-04-15"), 4.2),
                 xytext=(pd.Timestamp("2024-09-15"), 6.2),
                 arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.1),
                 fontsize=8.3, fontweight="bold", color="#b45309")
    ax1.set_title("A. Staggered Diff-in-Diff: BTC vs. ETH Cash-Hour Share", fontsize=10.2, fontweight="bold", pad=10)
    ax1.set_ylabel("BTC minus ETH U.S. Cash Volume Share (pp)", fontsize=9.3)
    ax1.set_ylim(-6.5, 9.0)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower left", frameon=True, fontsize=7.9, framealpha=0.92)

    # Panel B: OOS AP Overnight Mean-Reversion Strategy Payoff (Gross vs Net of 8 bps RT Cost)
    labels = ["All Days\n(>=0 bps, n=737)", ">=25 bps\n(n=334)", ">=50 bps\n(n=116)", ">=75 bps\n(n=43)"]
    xg = np.arange(len(arb))
    w = 0.35
    b1 = ax2.bar(xg - w/2, arb["gross_mean_bps"], width=w, color="#0f4c81", label="Gross Mean Payoff (bps/trade)")
    b2 = ax2.bar(xg + w/2, arb["net_mean_bps_8bp_cost"], width=w, color="#d97706", label="Net Payoff after 8 bps RT Cost")
    ax2.axhline(0.0, color="#334155", lw=1.0)
    for idx, (gv, nv) in enumerate(zip(arb["gross_mean_bps"], arb["net_mean_bps_8bp_cost"])):
        ax2.text(idx - w/2, gv + 0.5, f"{gv:+.1f}", ha="center", fontsize=8.0, fontweight="bold", color="#0f4c81")
        ax2.text(idx + w/2, nv + (0.5 if nv >= 0 else -1.5), f"{nv:+.1f}", ha="center", fontsize=8.0, fontweight="bold", color="#b45309")
    ax2.set_xticks(xg)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Mean Overnight Reversion Return (bps)", fontsize=9.3)
    ax2.set_ylim(-6.0, 26.5)
    ax2.set_title("B. Causal OOS AP Basis Arbitrage by Dislocation Hurdle", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0, framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig5_staggered_did_and_ap_arb.png", dpi=300)
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("[OK] Saved all 5 Paper #13 figures to paper/figures/")


if __name__ == "__main__":
    main()
