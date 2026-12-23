"""
Step 2 (Paper #13): Econometric analysis of Spot Crypto ETFs (IBIT, FBTC, GBTC, BITO, ETHA, ETHE)
vs. 24/7 Spot (Binance), CME Futures (BTC=F, ETH=F), Deribit DVOL, and U.S. Equities (^GSPC, ^VIX).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
TAB_DIR = ROOT / "data" / "tables"
PROC_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

ETF_LAUNCH = "2024-01-11"


def analyze_diurnal_and_auction_bell() -> None:
    """H1: Pre-ETF vs Post-ETF 1h US Session Share & 15-min ETF Bell/Close Clustering."""
    b1h = pd.read_csv(RAW_DIR / "binance_1h_btc.csv")
    b1h["dt_utc"] = pd.to_datetime(b1h["ts_ms"], unit="ms", utc=True)
    b1h["dt_ny"] = b1h["dt_utc"].dt.tz_convert("America/New_York")
    b1h["ny_hour"] = b1h["dt_ny"].dt.hour
    b1h["ny_dow"] = b1h["dt_ny"].dt.day_of_week  # 0=Mon..4=Fri, 5=Sat, 6=Sun
    b1h["ret_sq"] = (np.log(b1h["close"]).diff() * 100.0) ** 2
    b1h["era"] = np.where(b1h["dt_ny"].dt.strftime("%Y-%m-%d") >= ETF_LAUNCH, "Post-ETF (2024-2026)", "Pre-ETF (2022-2024)")
    b1h["is_weekend"] = b1h["ny_dow"] >= 5
    b1h["is_us_cash"] = (~b1h["is_weekend"]) & (b1h["ny_hour"].between(9, 15))

    # Compare US Cash Window (09:00-15:59 ET) share of total 24/7 volume & variance Pre vs Post ETF
    rows_h1 = []
    for era, g in b1h.groupby("era"):
        tot_v = g["quote_vol"].sum()
        tot_var = g["ret_sq"].sum()
        for lbl, msk in [
            ("U.S. Equity Cash Hours (09:00-15:59 ET, Mon-Fri)", g["is_us_cash"]),
            ("Weekday Overnight/Pre/Post (16:00-08:59 ET)", (~g["is_weekend"]) & (~g["is_us_cash"])),
            ("Weekend Dark Market (Sat-Sun)", g["is_weekend"]),
        ]:
            sub = g[msk]
            rows_h1.append({
                "era": era,
                "session": lbl,
                "n_hours": len(sub),
                "vol_share_pct": round(float(sub["quote_vol"].sum() / tot_v * 100.0), 2),
                "var_share_pct": round(float(sub["ret_sq"].sum() / tot_var * 100.0), 2),
                "mean_hourly_vol_M": round(float(sub["quote_vol"].mean() / 1e6), 1),
                "mean_abs_ret_bps": round(float(np.sqrt(sub["ret_sq"]).mean() * 100.0), 2),
            })
    t1_era = pd.DataFrame(rows_h1)
    t1_era.to_csv(TAB_DIR / "table1a_pre_post_etf_diurnal.csv", index=False)

    # 15-minute synchronized ETF + BTC clock profile (60d recent)
    y15 = pd.read_csv(RAW_DIR / "yahoo_etf_15m.csv")
    b15 = pd.read_csv(RAW_DIR / "binance_15m_btc.csv")
    ibit15 = y15[y15["symbol"] == "IBIT"].copy()
    ibit15["dt_ny"] = pd.to_datetime(ibit15["ts_ms"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    ibit15["ny_hhmm"] = ibit15["dt_ny"].dt.strftime("%H:%M")
    ibit15["ibit_dvol_M"] = ibit15["close"] * ibit15["volume"] / 1e6
    ibit15["ibit_abs_ret_bps"] = (np.log(ibit15["close"]).diff().abs() * 10000.0)

    b15["dt_ny"] = pd.to_datetime(b15["ts_ms"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    b15["ny_hhmm"] = b15["dt_ny"].dt.strftime("%H:%M")
    b15["btc_ret"] = np.log(b15["close"]).diff()
    b15["btc_abs_ret_bps"] = b15["btc_ret"].abs() * 10000.0
    b15["btc_vol_M"] = b15["quote_vol"] / 1e6

    # Match exact 15m slots for weekday cash hours (09:30 .. 15:45 ET)
    m15 = pd.merge(
        ibit15[["ts_ms", "dt_ny", "ny_hhmm", "ibit_dvol_M", "ibit_abs_ret_bps", "close"]].rename(columns={"close": "ibit_c"}),
        b15[["ts_ms", "btc_vol_M", "btc_abs_ret_bps", "btc_ret", "close"]].rename(columns={"close": "btc_c"}),
        on="ts_ms",
        how="inner",
    )
    # 15m intraday slot summary (Open 09:30, Midday 12:00-14:00, AP MOC Close 15:30-15:45)
    slot_prof = m15.groupby("ny_hhmm", as_index=False).agg(
        n_days=("ts_ms", "count"),
        ibit_mean_dvol_M=("ibit_dvol_M", "mean"),
        btc_mean_vol_M=("btc_vol_M", "mean"),
        btc_abs_ret_bps=("btc_abs_ret_bps", "mean"),
        ibit_abs_ret_bps=("ibit_abs_ret_bps", "mean"),
    ).sort_values("ny_hhmm")
    slot_prof = slot_prof[slot_prof["n_days"] >= 20].copy()
    for c in ["ibit_mean_dvol_M", "btc_mean_vol_M", "btc_abs_ret_bps", "ibit_abs_ret_bps"]:
        slot_prof[c] = slot_prof[c].round(2)
    slot_prof.to_csv(PROC_DIR / "intraday_15m_profile.csv", index=False)

    # Also full 24/7 hourly volatility/volume profile (Pre vs Post ETF) for Fig 1
    hr_prof = b1h.loc[~b1h["is_weekend"]].groupby(["era", "ny_hour"], as_index=False).agg(
        mean_vol_M=("quote_vol", lambda s: round(float(s.mean() / 1e6), 2)),
        mean_abs_bps=("ret_sq", lambda s: round(float(np.sqrt(s).mean() * 100.0), 2)),
    )
    hr_prof.to_csv(PROC_DIR / "diurnal_1h_btc_profile.csv", index=False)

    print("=== TABLE 1A: PRE-ETF VS POST-ETF 24/7 BTC SESSION CONCENTRATION ===")
    print(t1_era.to_string(index=False))
    print("\n=== TABLE 1B: TOP 15-MIN INTRADAY ETF/BTC BELL & CLOSE SLOTS ===")
    print(slot_prof[slot_prof["ny_hhmm"].isin(["09:30", "09:45", "10:00", "12:00", "15:00", "15:30", "15:45"])].to_string(index=False))


def analyze_daily_etf_flows_gaps_and_drag() -> None:
    """H2 & H4: Gap Price Discovery, ETF Volume Share Migration, Tracking Drag & Macro Beta."""
    yf = pd.read_csv(RAW_DIR / "yahoo_etf_daily.csv")
    b_btc = pd.read_csv(RAW_DIR / "binance_1d_btc.csv").set_index("date")
    b_eth = pd.read_csv(RAW_DIR / "binance_1d_eth.csv").set_index("date")
    dvol = pd.read_csv(RAW_DIR / "deribit_dvol_daily.csv").pivot(index="date", columns="asset", values="dvol_close")
    b1h = pd.read_csv(RAW_DIR / "binance_1h_btc.csv")

    # Reconstruct exact NY 09:30 open & 16:00 close from Binance 1h UTC candles!
    # 09:30 ET ~ 09:00..10:00 ET bar (open/close); clean 1h boundary: 09:00 ET close (14:00 UTC winter / 13:00 UTC summer)
    b1h["dt_ny"] = pd.to_datetime(b1h["ts_ms"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    b1h["ny_date"] = b1h["dt_ny"].dt.strftime("%Y-%m-%d")
    b1h["ny_hour"] = b1h["dt_ny"].dt.hour

    # US Open ~ hour==9 open, US Close ~ hour==15 close! (exact 09:00..16:00 ET window)
    ny_open_map = b1h[b1h["ny_hour"] == 9].groupby("ny_date")["open"].first()
    ny_close_map = b1h[b1h["ny_hour"] == 15].groupby("ny_date")["close"].last()
    us_clock = pd.DataFrame({"btc_ny_open": ny_open_map, "btc_ny_close": ny_close_map}).dropna()
    us_clock["btc_dark_ret"] = np.log(us_clock["btc_ny_open"] / us_clock["btc_ny_close"].shift(1))
    us_clock["btc_cash_ret"] = np.log(us_clock["btc_ny_close"] / us_clock["btc_ny_open"])

    px_c = yf.pivot(index="date", columns="symbol", values="close")
    px_adj = yf.pivot(index="date", columns="symbol", values="adj_close")
    px_o = yf.pivot(index="date", columns="symbol", values="open")
    vol_p = yf.pivot(index="date", columns="symbol", values="volume")

    # Post-IBIT ETF daily panel (2024-01-11 .. 2026-12-22)
    etf_idx = px_c.dropna(subset=["IBIT", "FBTC", "GBTC", "BITO"]).index
    p = pd.DataFrame(index=etf_idx)
    for sym in ["IBIT", "FBTC", "GBTC", "BITO", "BTC=F", "^GSPC", "^VIX", "ETHA", "ETHE", "ETH=F"]:
        if sym in px_c.columns:
            p[f"{sym}_c"] = px_c[sym]
            p[f"{sym}_adj"] = px_adj[sym]
            p[f"{sym}_o"] = px_o[sym]
            p[f"{sym}_dvol_M"] = (px_c[sym] * vol_p[sym]) / 1e6

    p = p.join(us_clock).join(b_btc[["close", "quote_vol"]].rename(columns={"close": "spot_btc_c", "quote_vol": "spot_btc_dvol"})).join(dvol.rename(columns={"BTC": "dvol_btc", "ETH": "dvol_eth"}))
    p = p.loc[p.index >= ETF_LAUNCH].copy()

    # Exact Gap & Intraday decomposition for IBIT
    p["ibit_gap_ret"] = np.log(p["IBIT_o"] / p["IBIT_c"].shift(1))
    p["ibit_cash_ret"] = np.log(p["IBIT_c"] / p["IBIT_o"])
    p["ibit_cc_ret"] = np.log(p["IBIT_c"] / p["IBIT_c"].shift(1))
    p["btc_cc_ret"] = np.log(p["spot_btc_c"] / p["spot_btc_c"].shift(1))
    p["gspc_ret"] = np.log(p["^GSPC_c"] / p["^GSPC_c"].shift(1))
    p["d_vix"] = p["^VIX_c"].diff()
    p["cme_basis_pct"] = (p["BTC=F_c"] / p["spot_btc_c"] - 1.0) * 100.0
    p["etf_total_dvol_M"] = p["IBIT_dvol_M"] + p["FBTC_dvol_M"] + p["GBTC_dvol_M"] + p["BITO_dvol_M"]
    p["ibit_vol_share_pct"] = (p["IBIT_dvol_M"] / p["etf_total_dvol_M"]) * 100.0
    p["gbtc_vol_share_pct"] = (p["GBTC_dvol_M"] / p["etf_total_dvol_M"]) * 100.0
    p["bito_vol_share_pct"] = (p["BITO_dvol_M"] / p["etf_total_dvol_M"]) * 100.0
    p["dow"] = pd.to_datetime(p.index).day_of_week
    p["is_monday"] = (p["dow"] == 0).astype(float)
    p["ibit_dvol_z"] = (np.log(p["IBIT_dvol_M"]) - np.log(p["IBIT_dvol_M"]).rolling(20).mean()) / np.log(p["IBIT_dvol_M"]).rolling(20).std()

    p.to_csv(PROC_DIR / "etf_daily_panel.csv")

    # ------------------------------------------------------------------
    # TABLE 2: ETF Market Share Migration & Tracking Efficiency (H2 / H4)
    # ------------------------------------------------------------------
    sub_common = p.dropna(subset=["IBIT_c", "FBTC_c", "GBTC_c", "BITO_c", "spot_btc_c"]).copy()
    spot_tot_ret = (sub_common["spot_btc_c"].iloc[-1] / sub_common["spot_btc_c"].iloc[0] - 1.0) * 100.0
    n_yrs = (pd.to_datetime(sub_common.index[-1]) - pd.to_datetime(sub_common.index[0])).days / 365.25

    t2_rows = []
    for sym, label, fee_bps in [
        ("IBIT", "BlackRock iShares (IBIT)", 25),
        ("FBTC", "Fidelity Wise Origin (FBTC)", 25),
        ("GBTC", "Grayscale Bitcoin Trust (GBTC)", 150),
        ("BITO", "ProShares Futures ETF (BITO)", 95),
    ]:
        r_etf = np.log(sub_common[f"{sym}_c"] / sub_common[f"{sym}_c"].shift(1)).dropna()
        r_btc = sub_common["btc_cc_ret"].reindex(r_etf.index)
        tot_r = (sub_common[f"{sym}_adj"].iloc[-1] / sub_common[f"{sym}_adj"].iloc[0] - 1.0) * 100.0
        cagr_etf = ((sub_common[f"{sym}_adj"].iloc[-1] / sub_common[f"{sym}_adj"].iloc[0]) ** (1.0 / n_yrs) - 1.0) * 100.0
        cagr_btc = ((sub_common["spot_btc_c"].iloc[-1] / sub_common["spot_btc_c"].iloc[0]) ** (1.0 / n_yrs) - 1.0) * 100.0
        mean_dvol = sub_common[f"{sym}_dvol_M"].mean()
        sh_24 = (sub_common.loc[sub_common.index < "2025-01-01", f"{sym}_dvol_M"] / sub_common.loc[sub_common.index < "2025-01-01", "etf_total_dvol_M"]).mean() * 100.0
        sh_26 = (sub_common.loc[sub_common.index >= "2026-01-01", f"{sym}_dvol_M"] / sub_common.loc[sub_common.index >= "2026-01-01", "etf_total_dvol_M"]).mean() * 100.0
        # Daily tracking error std (bps) vs UTC close-matched BTC spot note: US 16:00 close vs 23:59 UTC causes ~1-2% daily std,
        # while multi-year CAGR tracking diff cleanly cancels UTC clock mismatch!
        t2_rows.append({
            "etf": label,
            "expense_bps": fee_bps,
            "mean_daily_vol_M": round(float(mean_dvol), 1),
            "vol_share_2024_pct": round(float(sh_24), 1),
            "vol_share_2026_pct": round(float(sh_26), 1),
            "cum_return_pct": round(float(tot_r), 2),
            "cagr_pct": round(float(cagr_etf), 2),
            "cagr_vs_btc_spot_pp": round(float(cagr_etf - cagr_btc), 2),
        })
    t2 = pd.DataFrame(t2_rows)
    t2.to_csv(TAB_DIR / "table2_etf_migration_tracking.csv", index=False)

    # ------------------------------------------------------------------
    # TABLE 3: Weekend/Overnight Price Discovery & Predictability Regressions (H2)
    # ------------------------------------------------------------------
    g_reg = p.dropna(subset=["ibit_gap_ret", "btc_dark_ret", "ibit_cash_ret", "btc_cash_ret"]).copy()
    g_reg["ibit_gap_pct"] = g_reg["ibit_gap_ret"] * 100.0
    g_reg["btc_dark_pct"] = g_reg["btc_dark_ret"] * 100.0
    g_reg["ibit_cash_pct"] = g_reg["ibit_cash_ret"] * 100.0
    g_reg["btc_cash_pct"] = g_reg["btc_cash_ret"] * 100.0
    g_reg["ibit_prem_lag"] = (g_reg["ibit_cash_pct"] - g_reg["btc_cash_pct"]).shift(1)
    g_reg["gap_lag"] = g_reg["ibit_gap_pct"].shift(1)
    g_reg["ibit_dvol_z"] = (np.log(g_reg["IBIT_dvol_M"]) - np.log(g_reg["IBIT_dvol_M"]).rolling(20).mean()) / np.log(g_reg["IBIT_dvol_M"]).rolling(20).std()

    cash_df = g_reg.dropna(subset=["ibit_cash_pct", "btc_cash_pct", "ibit_prem_lag"]).copy()
    m_gap = sm.OLS(g_reg["ibit_gap_pct"], sm.add_constant(g_reg[["btc_dark_pct", "is_monday"]])).fit(cov_type="HC3")
    m_cash = sm.OLS(cash_df["ibit_cash_pct"], sm.add_constant(cash_df[["btc_cash_pct", "ibit_prem_lag"]])).fit(cov_type="HC3")
    # Realign cleanly for m_rev: does yesterday's intraday IBIT-vs-BTC residual revert in next open gap?
    rev_df = g_reg.dropna(subset=["ibit_prem_lag", "ibit_gap_pct", "btc_dark_pct"]).copy()
    m_rev = sm.OLS(rev_df["ibit_gap_pct"] - rev_df["btc_dark_pct"], sm.add_constant(rev_df[["ibit_prem_lag"]])).fit(cov_type="HC3")
    # ETHA gap pass-through
    eth_clock = pd.read_csv(RAW_DIR / "binance_1d_eth.csv")  # use ETH=F / ETHA open gap vs ETH_dark if needed; test IBIT & ETHA daily co-move
    # Test Weekend DVOL Effect (Pre-ETF vs Post-ETF)
    full_btc = pd.read_csv(RAW_DIR / "binance_1d_btc.csv").set_index("date").join(dvol.rename(columns={"BTC": "dvol_btc"}))
    full_btc = full_btc.loc[full_btc.index <= "2026-12-22"].copy()
    full_btc["d_dvol"] = full_btc["dvol_btc"].diff()
    full_btc["r_btc_pct"] = np.log(full_btc["close"] / full_btc["close"].shift(1)) * 100.0
    full_btc["dow"] = pd.to_datetime(full_btc.index).day_of_week
    full_btc["is_wknd_day"] = full_btc["dow"].isin([5, 6]).astype(float)
    full_btc["is_mon"] = (full_btc["dow"] == 0).astype(float)
    full_btc["post_etf"] = (full_btc.index >= ETF_LAUNCH).astype(float)

    t3_rows = []
    for name, mod in [
        ("H2a: IBIT Open Gap (%) ~ BTC Dark Return + Monday", m_gap),
        ("H2b: IBIT Gap Residual (%) ~ Lagged Cash Premium", m_rev),
        ("H2c: IBIT Cash Return (%) ~ BTC Cash Return + Lagged Cash Premium", m_cash),
    ]:
        for var in mod.params.index:
            t3_rows.append({
                "model": name, "variable": var,
                "coef": round(float(mod.params[var]), 4), "se_hc3": round(float(mod.bse[var]), 4),
                "t_hc3": round(float(mod.tvalues[var]), 2), "p_hc3": round(float(mod.pvalues[var]), 4),
                "n": int(mod.nobs), "r2": round(float(mod.rsquared), 4),
            })

    # H3: Pre-ETF vs Post-ETF Macro Beta (^GSPC / ^VIX) & Weekend DVOL Collapse!
    mac = pd.read_csv(RAW_DIR / "yahoo_etf_daily.csv").pivot(index="date", columns="symbol", values="close")[["^GSPC", "^VIX"]].dropna().sort_index()
    mac["gspc_pct"] = np.log(mac["^GSPC"] / mac["^GSPC"].shift(1)) * 100.0
    mac["d_vix"] = mac["^VIX"].diff()
    fb_eq = full_btc[["close", "post_etf"]].join(mac[["gspc_pct", "d_vix"]], how="inner").sort_index()
    fb_eq["r_btc_eqday_pct"] = np.log(fb_eq["close"] / fb_eq["close"].shift(1)) * 100.0
    fb_eq = fb_eq.dropna(subset=["r_btc_eqday_pct", "gspc_pct", "d_vix"]).copy()
    fb_eq["gspc_x_post"] = fb_eq["gspc_pct"] * fb_eq["post_etf"]
    m_macro = sm.OLS(fb_eq["r_btc_eqday_pct"], sm.add_constant(fb_eq[["gspc_pct", "post_etf", "gspc_x_post", "d_vix"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    fb_dv = full_btc.dropna(subset=["d_dvol", "r_btc_pct"]).copy()
    fb_dv["wknd_x_post"] = fb_dv["is_wknd_day"] * fb_dv["post_etf"]
    m_dvol = sm.OLS(fb_dv["d_dvol"], sm.add_constant(fb_dv[["is_wknd_day", "is_mon", "post_etf", "wknd_x_post", "r_btc_pct"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    # H3c: CME Basis (BTC=F / Spot - 1 %) ~ IBIT Vol_z + BTC 7d Momentum
    cme_df = p.dropna(subset=["cme_basis_pct", "ibit_dvol_z", "btc_cc_ret"]).copy()
    cme_df["btc_mom5"] = cme_df["btc_cc_ret"].rolling(5).sum() * 100.0
    cme_df = cme_df.dropna(subset=["btc_mom5"])
    m_cme = sm.OLS(cme_df["cme_basis_pct"], sm.add_constant(cme_df[["ibit_dvol_z", "btc_mom5", "^VIX_c"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    for name, mod in [
        ("H3a: Daily BTC Return (%) ~ S&P500 * Post-ETF + VIX", m_macro),
        ("H3b: Daily DVOL Change ~ Weekend * Post-ETF + Spot Ret", m_dvol),
        ("H3c: CME BTC=F Basis (%) ~ IBIT Vol Z + Momentum + VIX", m_cme),
    ]:
        for var in mod.params.index:
            t3_rows.append({
                "model": name, "variable": var,
                "coef": round(float(mod.params[var]), 4), "se_hc3": round(float(mod.bse[var]), 4),
                "t_hc3": round(float(mod.tvalues[var]), 2), "p_hc3": round(float(mod.pvalues[var]), 4),
                "n": int(mod.nobs), "r2": round(float(mod.rsquared), 4),
            })

    t3 = pd.DataFrame(t3_rows)
    t3.to_csv(TAB_DIR / "table3_etf_gap_and_macro_regs.csv", index=False)

    # Also Table 4: Pre vs Post ETF Macro Correlation & Weekend vs Weekday Summary
    t4_rows = []
    for era_lbl, msk in [("Pre-ETF (2021-03..2024-01)", fb_eq["post_etf"] == 0), ("Post-ETF (2024-01..2026-12)", fb_eq["post_etf"] == 1)]:
        s = fb_eq[msk]
        s_dv = fb_dv[fb_dv["post_etf"] == (1.0 if "Post" in era_lbl else 0.0)]
        t4_rows.append({
            "era": era_lbl,
            "equity_days": len(s),
            "corr_btc_sp500": round(float(s["r_btc_eqday_pct"].corr(s["gspc_pct"])), 4),
            "corr_btc_dvix": round(float(s["r_btc_eqday_pct"].corr(s["d_vix"])), 4),
            "mean_dvol": round(float(s_dv["dvol_btc"].mean()), 2),
            "wknd_mean_ddvol": round(float(s_dv[s_dv["is_wknd_day"] == 1]["d_dvol"].mean()), 3),
            "mon_mean_ddvol": round(float(s_dv[s_dv["is_mon"] == 1]["d_dvol"].mean()), 3),
        })
    t4 = pd.DataFrame(t4_rows)
    t4.to_csv(TAB_DIR / "table4_macro_and_weekend_dvol.csv", index=False)

    print("\n=== TABLE 2: ETF VOLUME SHARE MIGRATION & TRACKING VS BTC SPOT ===")
    print(t2.to_string(index=False))
    print("\n=== TABLE 3: GAP PASS-THROUGH, MACRO CO-MOVEMENT & CME BASIS REGRESSIONS ===")
    print(t3.to_string(index=False))
    print("\n=== TABLE 4: PRE-ETF VS POST-ETF MACRO CORRELATIONS & WEEKEND DVOL ===")
    print(t4.to_string(index=False))


def main() -> None:
    analyze_diurnal_and_auction_bell()
    analyze_daily_etf_flows_gaps_and_drag()


if __name__ == "__main__":
    main()
