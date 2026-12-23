"""
Step 3 (Paper #13): Generate 4 publication-grade 300-DPI charts for
Spot Crypto ETFs & 24/7 Microstructure.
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
    prof = pd.read_csv(PROC_DIR / "intraday_15m_profile.csv").sort_values("ny_hhmm")
    t1a = pd.read_csv(TAB_DIR / "table1a_pre_post_etf_diurnal.csv")
    slots = prof["ny_hhmm"].tolist()
    ib_vals = prof["ibit_mean_dvol_M"].tolist()
    b_vals = prof["btc_mean_vol_M"].tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel A: 15-min intraday bell & close auction
    x = np.arange(len(slots))
    ax1_r = ax1.twinx()
    l1 = ax1.bar(x - 0.18, ib_vals, width=0.36, color="#0f4c81", alpha=0.88, label="IBIT Volume ($M/15m, Left)")
    l2 = ax1_r.plot(x + 0.18, b_vals, color="#d97706", marker="o", ms=3.5, lw=1.8, label="Binance BTC Spot ($M/15m, Right)")
    tick_idx = [i for i, s in enumerate(slots) if s in {"09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:45"}]
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels([slots[i] for i in tick_idx], fontsize=8.5)
    ax1.set_ylabel("IBIT Mean 15-Min Volume ($M)", color="#0f4c81", fontsize=9.5, fontweight="bold")
    ax1_r.set_ylabel("Binance BTC 15-Min Volume ($M)", color="#d97706", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. U.S. Cash-Session Microstructure Bell (09:30-15:45 ET)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.annotate(f"Open Bell\n${ib_vals[0]:.0f}M", xy=(0, ib_vals[0]), xytext=(2.8, ib_vals[0] * 0.85),
                 arrowprops=dict(arrowstyle="->", color="#0f4c81", lw=1.0), fontsize=8.5, fontweight="bold", color="#0f4c81")
    ax1.annotate(f"AP Close Auction\n${ib_vals[-1]:.0f}M (2.3x Midday)", xy=(len(slots)-1, ib_vals[-1]),
                 xytext=(len(slots)-11.5, ib_vals[-1] * 1.48),
                 arrowprops=dict(arrowstyle="->", color="#0f4c81", lw=1.0), fontsize=8.5, fontweight="bold", color="#0f4c81")
    ax1.set_ylim(0, max(ib_vals) * 1.12)
    ax1_r.set_ylim(0, max(b_vals) * 1.25)
    lines = [l1] + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper center", frameon=True, fontsize=8, framealpha=0.92)

    # Panel B: Pre-ETF vs Post-ETF 24/7 session shares
    sess_order = [
        ("U.S. Equity Cash Hours (09:00-15:59 ET, Mon-Fri)", "U.S. Cash Hours\n(35 hrs/wk)"),
        ("Weekday Overnight/Pre/Post (16:00-08:59 ET)", "Weekday Overnight\n(85 hrs/wk)"),
        ("Weekend Dark Market (Sat-Sun)", "Weekend Dark\n(48 hrs/wk)"),
    ]
    pre_v = [t1a[(t1a["era"].str.startswith("Pre")) & (t1a["session"] == k)]["vol_share_pct"].iloc[0] for k, _ in sess_order]
    post_v = [t1a[(t1a["era"].str.startswith("Post")) & (t1a["session"] == k)]["vol_share_pct"].iloc[0] for k, _ in sess_order]
    pre_var = [t1a[(t1a["era"].str.startswith("Pre")) & (t1a["session"] == k)]["var_share_pct"].iloc[0] for k, _ in sess_order]
    post_var = [t1a[(t1a["era"].str.startswith("Post")) & (t1a["session"] == k)]["var_share_pct"].iloc[0] for k, _ in sess_order]

    y = np.arange(len(sess_order))
    h = 0.20
    ax2.barh(y + 1.5*h, pre_v, height=h, color="#94a3b8", label="Pre-ETF Volume Share (%)")
    ax2.barh(y + 0.5*h, post_v, height=h, color="#0f4c81", label="Post-ETF Volume Share (%)")
    ax2.barh(y - 0.5*h, pre_var, height=h, color="#cbd5e1", hatch="//", edgecolor="#64748b", label="Pre-ETF Variance Share (%)")
    ax2.barh(y - 1.5*h, post_var, height=h, color="#d97706", alpha=0.85, label="Post-ETF Variance Share (%)")
    for idx in range(len(sess_order)):
        ax2.text(post_v[idx] + 0.8, y[idx] + 0.5*h, f"{post_v[idx]:.1f}%", va="center", fontsize=8, color="#0f4c81", fontweight="bold")
        ax2.text(post_var[idx] + 0.8, y[idx] - 1.5*h, f"{post_var[idx]:.1f}%", va="center", fontsize=8, color="#b45309", fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in sess_order], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Share of 24/7 Weekly BTC Spot Total (%)", fontsize=9.5)
    ax2.set_xlim(0, 58)
    ax2.set_title("B. Pre- vs. Post-ETF 24/7 BTC Session Concentration", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(True, axis="x", alpha=0.6)
    ax2.legend(loc="lower right", frameon=True, fontsize=7.8, framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig1_diurnal_bell_and_close_auction.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    p = pd.read_csv(PROC_DIR / "etf_daily_panel.csv", index_col=0, parse_dates=True)
    p = p.dropna(subset=["IBIT_adj", "FBTC_adj", "GBTC_adj", "BITO_adj", "spot_btc_c"]).copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel A: 20-day MA Dollar Volume Share
    sh = pd.DataFrame({
        "IBIT (25 bps)": (p["IBIT_dvol_M"] / p["etf_total_dvol_M"] * 100).rolling(20).mean(),
        "BITO (Futures, 95 bps)": (p["BITO_dvol_M"] / p["etf_total_dvol_M"] * 100).rolling(20).mean(),
        "FBTC (25 bps)": (p["FBTC_dvol_M"] / p["etf_total_dvol_M"] * 100).rolling(20).mean(),
        "GBTC (150 bps)": (p["GBTC_dvol_M"] / p["etf_total_dvol_M"] * 100).rolling(20).mean(),
    }).dropna()

    colors_a = ["#0f4c81", "#d97706", "#059669", "#dc2626"]
    for col, c in zip(sh.columns, colors_a):
        ax1.plot(sh.index, sh[col], label=col, color=c, lw=1.8)
    ax1.set_title("A. U.S. Bitcoin ETF Dollar-Volume Share (20-Day MA)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Share of 4-ETF Composite Volume (%)", fontsize=9.5)
    ax1.set_ylim(0, 88)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.2, framealpha=0.92)

    # Panel B: Cumulative Total Return Index (2024-01-11 = 100)
    idx_cols = [
        ("spot_btc_c", "Binance BTC Spot (-0.95% CAGR)", "#1e293b", "-", 2.0),
        ("IBIT_adj", "IBIT Spot ETF (-1.77% CAGR)", "#0f4c81", "-", 1.8),
        ("FBTC_adj", "FBTC Spot ETF (-1.74% CAGR)", "#059669", "--", 1.5),
        ("GBTC_adj", "GBTC Trust ETF (-2.23% CAGR)", "#dc2626", "-.", 1.5),
        ("BITO_adj", "BITO Futures ETF Total Ret (-6.42% CAGR)", "#d97706", "-", 2.1),
    ]
    for col, lbl, c, ls, lw in idx_cols:
        norm = 100.0 * p[col] / p[col].iloc[0]
        ax2.plot(p.index, norm, label=lbl, color=c, linestyle=ls, linewidth=lw)
    ax2.axhline(100.0, color="#94a3b8", lw=0.8, ls=":")
    ax2.set_title("B. Cumulative Total Return Index (Launch = 100, Adj. Close)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_ylabel("Indexed Total Value (2024-01-11 = 100)", fontsize=9.5)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0, framealpha=0.92)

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel A: Open Gap vs BTC Dark Return (Weeknight vs Monday/Weekend)
    wknd = g[g["is_monday"] == 1]
    wkdy = g[g["is_monday"] == 0]
    ax1.scatter(wkdy["btc_dark_pct"], wkdy["ibit_gap_pct"], s=14, alpha=0.45, color="#0f4c81", label=f"Tue-Fri Overnight (n={len(wkdy)})")
    ax1.scatter(wknd["btc_dark_pct"], wknd["ibit_gap_pct"], s=24, alpha=0.80, color="#d97706", marker="^", label=f"Monday Weekend Gap (n={len(wknd)})")
    x_grid = np.linspace(g["btc_dark_pct"].quantile(0.01), g["btc_dark_pct"].quantile(0.99), 100)
    ax1.plot(x_grid, x_grid, color="#64748b", ls="--", lw=1.1, label="45° Identity (Beta = 1.00)")
    b1, a1 = np.polyfit(g["btc_dark_pct"], g["ibit_gap_pct"], 1)
    ax1.plot(x_grid, a1 + b1 * x_grid, color="#dc2626", lw=1.8, label=f"OLS Fit: Beta = {b1:.3f} (R2 = 0.820)")
    ax1.set_title("A. Overnight & Weekend Price Discovery Pass-Through", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Binance BTC Dark-Window Return (16:00-09:00 ET, %)", fontsize=9.2)
    ax1.set_ylabel("IBIT Open Gap Return (Prev Close to 09:30 Open, %)", fontsize=9.2)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0, framealpha=0.92)

    # Panel B: AP Arbitrage Overnight Reversion (Binned Quantiles + Scatter)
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
    ax2.set_title("B. AP Arbitrage Mean-Reversion at Next Open Bell", fontsize=10.5, fontweight="bold", pad=10)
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
    dvol = pd.read_csv(RAW_DIR / "deribit_dvol_daily.csv").pivot(index="date", columns="asset", values="dvol_close")

    mac = yf.pivot(index="date", columns="symbol", values="close")[["^GSPC"]].dropna().sort_index()
    mac["gspc_pct"] = np.log(mac["^GSPC"] / mac["^GSPC"].shift(1)) * 100.0
    eq = b_btc[["close"]].join(mac[["gspc_pct"]], how="inner").sort_index()
    eq["btc_pct"] = np.log(eq["close"] / eq["close"].shift(1)) * 100.0
    eq = eq.dropna().copy()
    eq["roll_corr"] = eq["btc_pct"].rolling(90).corr(eq["gspc_pct"])
    eq_dt = pd.to_datetime(eq.index)

    full_btc = b_btc.join(dvol.rename(columns={"BTC": "dvol_btc"})).copy()
    full_btc = full_btc.loc[full_btc.index <= "2026-12-22"].copy()
    full_btc["d_dvol"] = full_btc["dvol_btc"].diff()
    full_btc["dow"] = pd.to_datetime(full_btc.index).day_of_week
    full_btc["post_etf"] = full_btc.index >= "2024-01-11"
    dow_pre = full_btc[~full_btc["post_etf"]].groupby("dow")["d_dvol"].mean()
    dow_post = full_btc[full_btc["post_etf"]].groupby("dow")["d_dvol"].mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel A: Rolling 90-day BTC-S&P 500 correlation
    ax1.plot(eq_dt, eq["roll_corr"], color="#0f4c81", lw=1.6, label="90-Day Rolling Corr(BTC, S&P 500)")
    launch_dt = pd.Timestamp("2024-01-11")
    ax1.axvline(launch_dt, color="#dc2626", ls="--", lw=1.4, label="Spot BTC ETF Launch (2024-01-11)")
    ax1.axvspan(launch_dt, eq_dt.max(), color="#0f4c81", alpha=0.06, label="Post-ETF Era (Full Corr = 0.401)")
    ax1.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax1.set_title("A. Rolling 90-Day BTC-S&P 500 Return Correlation", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_ylabel("90-Trading-Day Return Correlation", fontsize=9.5)
    ax1.set_ylim(-0.35, 0.85)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0, framealpha=0.92)

    # Panel B: Day-of-Week DVOL Change (Pre vs Post ETF)
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    x = np.arange(7)
    w = 0.36
    ax2.bar(x - w/2, [dow_pre[i] for i in range(7)], width=w, color="#94a3b8", label="Pre-ETF (2021-2024, Mean DVOL 69.9)")
    ax2.bar(x + w/2, [dow_post[i] for i in range(7)], width=w, color="#d97706", alpha=0.9, label="Post-ETF (2024-2026, Mean DVOL 49.3)")
    ax2.axhline(0.0, color="#334155", lw=0.9)
    ax2.axvspan(4.5, 6.5, color="#fef3c7", alpha=0.55, zorder=0, label="Weekend Dark Window (Sat-Sun)")
    for i in [0, 5, 6]:
        ax2.text(i + w/2, dow_post[i] + (0.04 if dow_post[i] >= 0 else -0.09), f"{dow_post[i]:+.2f}",
                 ha="center", fontsize=7.8, fontweight="bold", color="#b45309")
    ax2.set_xticks(x)
    ax2.set_xticklabels(days, fontsize=9)
    ax2.set_ylabel("Mean Daily Change in Deribit DVOL (pts)", fontsize=9.5)
    ax2.set_title("B. Day-of-Week Implied Volatility Dynamics (DVOL)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_ylim(-1.45, 1.85)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8, framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig4_macro_beta_and_weekend_dvol.png", dpi=300)
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("[OK] Saved all 4 Paper #13 figures to paper/figures/")


if __name__ == "__main__":
    main()
