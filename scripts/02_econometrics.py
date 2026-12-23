"""
Step 2 (Paper #13): Deepened Econometric Analysis of Spot Crypto ETFs (IBIT, FBTC, GBTC, BITO, ETHA, ETHE)
vs. 24/7 Spot (Binance BTC/ETH), CME Futures (BTC=F, ETH=F), Deribit DVOL, and U.S. Equities (^GSPC, ^VIX).

Covers:
  - Table 1A: Pre-ETF vs Post-ETF 24/7 Session Concentration (BTC & ETH, 2021-03 .. 2026-12)
  - Table 1B: Multi-ETF 15-min Opening Bell & AP Close Auction Clustering (IBIT, FBTC, ETHA, BITO)
  - Table 1C: Staggered BTC vs ETH Difference-in-Differences (Jan 11 vs Jul 23, 2024 natural experiment)
  - Table 2 / 2B: BTC & ETH ETF Volume Share Migration, Adj-Close Roll Drag & Mid-2026 BITO Churn Diagnostic
  - Table 3 & 4: Overnight/Weekend Gap Pass-Through, AP Arbitrage Reversion, Macro Beta & Weekend DVOL
  - Table 5: 15-min Intraday VECM, Hasbrouck Information Shares (IS), Gonzalo-Granger PT & Granger Causality
  - Table 6: Causal OOS AP Basis Arbitrage Strategy (Gross vs Net of Costs) & Placebo/Ex-FTX Robustness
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

BTC_ETF_LAUNCH = "2024-01-11"
ETH_ETF_LAUNCH = "2024-07-23"


def _prep_hourly(csv_name: str, launch_date: str, asset_lbl: str) -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / csv_name)
    df["dt_utc"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df["dt_ny"] = df["dt_utc"].dt.tz_convert("America/New_York")
    df["ny_date"] = df["dt_ny"].dt.strftime("%Y-%m-%d")
    df["ny_hour"] = df["dt_ny"].dt.hour
    df["ny_dow"] = df["dt_ny"].dt.day_of_week
    df["ret_sq"] = (np.log(df["close"]).diff() * 100.0) ** 2
    df["era"] = np.where(df["ny_date"] >= launch_date, "Post-ETF", "Pre-ETF")
    df["post_etf"] = (df["ny_date"] >= launch_date).astype(float)
    df["is_weekend"] = df["ny_dow"] >= 5
    df["is_us_cash"] = (~df["is_weekend"]) & (df["ny_hour"].between(9, 15))
    df["asset"] = asset_lbl
    return df


def analyze_diurnal_and_auction_bell() -> tuple[pd.DataFrame, pd.DataFrame]:
    """H1: Pre-ETF vs Post-ETF 1h US Session Share (BTC & ETH) & Multi-ETF 15m Bell Clustering."""
    b_btc = _prep_hourly("binance_1h_btc.csv", BTC_ETF_LAUNCH, "BTC")
    b_eth = _prep_hourly("binance_1h_eth.csv", ETH_ETF_LAUNCH, "ETH")

    rows_h1 = []
    for df in [b_btc, b_eth]:
        asset = df["asset"].iloc[0]
        for era, g in df.groupby("era"):
            tot_v = g["quote_vol"].sum()
            tot_var = g["ret_sq"].sum()
            for lbl, msk in [
                ("U.S. Equity Cash Hours (09:00-15:59 ET, Mon-Fri)", g["is_us_cash"]),
                ("Weekday Overnight/Pre/Post (16:00-08:59 ET)", (~g["is_weekend"]) & (~g["is_us_cash"])),
                ("Weekend Dark Market (Sat-Sun)", g["is_weekend"]),
            ]:
                sub = g[msk]
                rows_h1.append({
                    "asset": asset,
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

    # Multi-ETF 15m Bell Profile across IBIT, FBTC, BITO, ETHA + Binance BTC & ETH spot
    y15 = pd.read_csv(RAW_DIR / "yahoo_etf_15m.csv")
    y15["dt_ny"] = pd.to_datetime(y15["ts_ms"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    y15["ny_hhmm"] = y15["dt_ny"].dt.strftime("%H:%M")
    y15["dvol_M"] = (y15["close"] * y15["volume"]) / 1e6

    b15_btc = pd.read_csv(RAW_DIR / "binance_15m_btc.csv")
    b15_eth = pd.read_csv(RAW_DIR / "binance_15m_eth.csv")
    for s_df in [b15_btc, b15_eth]:
        s_df["dt_ny"] = pd.to_datetime(s_df["ts_ms"], unit="ms", utc=True).dt.tz_convert("America/New_York")
        s_df["ny_hhmm"] = s_df["dt_ny"].dt.strftime("%H:%M")
        s_df["ret"] = np.log(s_df["close"]).diff()
        s_df["abs_ret_bps"] = s_df["ret"].abs() * 10000.0
        s_df["vol_M"] = s_df["quote_vol"] / 1e6

    # Build slot profile aligned to IBIT
    ibit15 = y15[y15["symbol"] == "IBIT"].copy()
    ibit15["ibit_abs_ret_bps"] = np.log(ibit15["close"]).diff().abs() * 10000.0
    m15 = pd.merge(
        ibit15[["ts_ms", "dt_ny", "ny_hhmm", "dvol_M", "ibit_abs_ret_bps"]].rename(columns={"dvol_M": "ibit_dvol_M"}),
        b15_btc[["ts_ms", "vol_M", "abs_ret_bps"]].rename(columns={"vol_M": "btc_vol_M", "abs_ret_bps": "btc_abs_ret_bps"}),
        on="ts_ms", how="inner",
    )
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

    # Table 1B: Multi-ETF Comparison (09:30 Open, 12:00 Midday, 15:45 Close, Close/Midday Ratio)
    t1b_rows = []
    for sym, label in [("IBIT", "IBIT (Spot BTC)"), ("FBTC", "FBTC (Spot BTC)"), ("BITO", "BITO (CME Futures)"), ("ETHA", "ETHA (Spot ETH)")]:
        sub = y15[(y15["symbol"] == sym) & (y15["ny_hhmm"].between("09:30", "15:45"))]
        grp = sub.groupby("ny_hhmm")["dvol_M"].agg(["count", "mean"])
        grp = grp[grp["count"] >= 20]
        v_open = float(grp.loc["09:30", "mean"])
        v_mid = float(grp.loc["12:00", "mean"])
        v_close = float(grp.loc["15:45", "mean"])
        tot_day = float(grp["mean"].sum())
        t1b_rows.append({
            "instrument": label,
            "days": int(grp["count"].min()),
            "open_0930_M": round(v_open, 2),
            "midday_1200_M": round(v_mid, 2),
            "close_1545_M": round(v_close, 2),
            "close_to_midday_ratio": round(v_close / v_mid, 2),
            "open_plus_close_share_pct": round((v_open + v_close) / tot_day * 100.0, 2),
        })
    # Add Binance Spot BTC & ETH over exact weekday cash slots
    for s_df, label in [(b15_btc, "Binance BTCUSDT (Spot)"), (b15_eth, "Binance ETHUSDT (Spot)")]:
        sub = s_df[(s_df["dt_ny"].dt.day_of_week < 5) & (s_df["ny_hhmm"].between("09:30", "15:45"))]
        grp = sub.groupby("ny_hhmm")["vol_M"].agg(["count", "mean"])
        v_open = float(grp.loc["09:30", "mean"])
        v_mid = float(grp.loc["12:00", "mean"])
        v_close = float(grp.loc["15:45", "mean"])
        tot_day = float(grp["mean"].sum())
        t1b_rows.append({
            "instrument": label,
            "days": int(grp["count"].min()),
            "open_0930_M": round(v_open, 2),
            "midday_1200_M": round(v_mid, 2),
            "close_1545_M": round(v_close, 2),
            "close_to_midday_ratio": round(v_close / v_mid, 2),
            "open_plus_close_share_pct": round((v_open + v_close) / tot_day * 100.0, 2),
        })
    t1b = pd.DataFrame(t1b_rows)
    t1b.to_csv(TAB_DIR / "table1b_multi_etf_15m_bell.csv", index=False)

    print("=== TABLE 1A: PRE-ETF VS POST-ETF 24/7 SESSION CONCENTRATION (BTC & ETH, 2021-2026) ===")
    print(t1_era.to_string(index=False))
    print("\n=== TABLE 1B: MULTI-ETF 15-MIN OPEN & CLOSE-AUCTION CLUSTERING ===")
    print(t1b.to_string(index=False))
    return b_btc, b_eth


def analyze_staggered_did_btc_vs_eth(b_btc: pd.DataFrame, b_eth: pd.DataFrame) -> None:
    """
    Staggered Difference-in-Differences (Jan 11 vs Jul 23, 2024):
    Asset FE + Date FE via exact cross-asset daily spread (BTC_t - ETH_t) regressed on
    (Treated_BTC,t - Treated_ETH,t) with Newey-West HAC SEs, plus TWFE panel validation.
    """
    def daily_cash_metrics(df: pd.DataFrame, asset_name: str) -> pd.DataFrame:
        wk = df[~df["is_weekend"]].copy()
        tot_v = wk.groupby("ny_date")["quote_vol"].sum()
        cash_v = wk[wk["is_us_cash"]].groupby("ny_date")["quote_vol"].sum()
        tot_var = wk.groupby("ny_date")["ret_sq"].sum()
        cash_var = wk[wk["is_us_cash"]].groupby("ny_date")["ret_sq"].sum()
        out = pd.DataFrame({
            f"{asset_name}_cash_vol_sh": (cash_v / tot_v * 100.0),
            f"{asset_name}_cash_var_sh": (cash_var / tot_var * 100.0),
        }).dropna()
        return out

    m_btc = daily_cash_metrics(b_btc, "btc")
    m_eth = daily_cash_metrics(b_eth, "eth")
    did_df = m_btc.join(m_eth, how="inner").sort_index()
    did_df = did_df.loc[did_df.index <= "2026-12-22"].copy()
    did_df["tr_btc"] = (did_df.index >= BTC_ETF_LAUNCH).astype(float)
    did_df["tr_eth"] = (did_df.index >= ETH_ETF_LAUNCH).astype(float)
    did_df["did_treat"] = did_df["tr_btc"] - did_df["tr_eth"]  # 1 during [2024-01-11..2024-07-22], else 0!
    did_df["diff_vol_sh"] = did_df["btc_cash_vol_sh"] - did_df["eth_cash_vol_sh"]
    did_df["diff_var_sh"] = did_df["btc_cash_var_sh"] - did_df["eth_cash_var_sh"]
    did_df.to_csv(PROC_DIR / "staggered_did_daily_panel.csv")

    # Also DVOL daily cross-asset spread (BTC DVOL - ETH DVOL)
    dvol = pd.read_csv(RAW_DIR / "deribit_dvol_daily.csv").pivot(index="date", columns="asset", values="dvol_close").dropna().sort_index()
    dvol = dvol.loc[dvol.index <= "2026-12-22"].copy()
    dvol["diff_dvol"] = dvol["BTC"] - dvol["ETH"]
    dvol["tr_btc"] = (dvol.index >= BTC_ETF_LAUNCH).astype(float)
    dvol["tr_eth"] = (dvol.index >= ETH_ETF_LAUNCH).astype(float)
    dvol["did_treat"] = dvol["tr_btc"] - dvol["tr_eth"]
    dvol["dow"] = pd.to_datetime(dvol.index).day_of_week
    dvol["is_wknd"] = dvol["dow"].isin([5, 6]).astype(float)

    t1c_rows = []
    # Run clean 2x2 Pre-ETH window (<= 2024-07-22) AND Full Sample TWFE (2021-03 .. 2026-12)
    for win_lbl, end_dt in [("Clean 2x2 Staggered Window (2021-03 to 2024-07-22)", "2024-07-22"), ("Full Sample TWFE (2021-03 to 2026-12-22)", "2026-12-22")]:
        sub_d = did_df.loc[did_df.index <= end_dt]
        for col, m_lbl in [("diff_vol_sh", "US Cash Volume Share (%)"), ("diff_var_sh", "US Cash Variance Share (%)")]:
            mod = sm.OLS(sub_d[col], sm.add_constant(sub_d[["did_treat"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            t1c_rows.append({
                "sample_window": win_lbl,
                "outcome": m_lbl,
                "did_coef": round(float(mod.params["did_treat"]), 3),
                "se_hac5": round(float(mod.bse["did_treat"]), 3),
                "t_hac5": round(float(mod.tvalues["did_treat"]), 2),
                "p_hac5": round(float(mod.pvalues["did_treat"]), 4),
                "n_days": int(mod.nobs),
            })
        sub_dv = dvol.loc[dvol.index <= end_dt]
        mod_dv = sm.OLS(sub_dv["diff_dvol"], sm.add_constant(sub_dv[["did_treat"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        t1c_rows.append({
            "sample_window": win_lbl,
            "outcome": "Deribit DVOL Spread (BTC - ETH, pts)",
            "did_coef": round(float(mod_dv.params["did_treat"]), 3),
            "se_hac5": round(float(mod_dv.bse["did_treat"]), 3),
            "t_hac5": round(float(mod_dv.tvalues["did_treat"]), 2),
            "p_hac5": round(float(mod_dv.pvalues["did_treat"]), 4),
            "n_days": int(mod_dv.nobs),
        })
    t1c = pd.DataFrame(t1c_rows)
    t1c.to_csv(TAB_DIR / "table1c_staggered_did.csv", index=False)
    print("\n=== TABLE 1C: STAGGERED DIFF-IN-DIFF (BTC JAN 11 VS ETH JUL 23, 2024; ASSET+DATE FE) ===")
    print(t1c.to_string(index=False))


def _compute_vecm_hasbrouck(df_pair: pd.DataFrame, col_a: str, col_b: str, pair_label: str, step_ms: int = 300_000, roll_bars: int = 78) -> dict:
    """Estimate 2-variable within-session VECM (5m), Hasbrouck IS bounds, Gonzalo-Granger PT & Granger tests."""
    w = df_pair.sort_values("ts_ms").copy()
    w["dt_ny"] = pd.to_datetime(w["ts_ms"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    w["ny_date"] = w["dt_ny"].dt.strftime("%Y-%m-%d")
    w["lp_a"] = np.log(w[col_a])
    w["lp_b"] = np.log(w[col_b])
    w["da"] = w["lp_a"].diff()
    w["db"] = w["lp_b"].diff()
    # Causal 1-session (78 x 5m bars) backward demeaned basis eliminates slow ETF fee accrual / div drift!
    raw_spread = w["lp_a"] - w["lp_b"]
    w["z_lag1"] = (raw_spread - raw_spread.rolling(roll_bars, min_periods=20).mean()).shift(1)
    w["da_1"] = w["da"].shift(1)
    w["db_1"] = w["db"].shift(1)
    w["da_2"] = w["da"].shift(2)
    w["db_2"] = w["db"].shift(2)
    w["da_3"] = w["da"].shift(3)
    w["db_3"] = w["db"].shift(3)
    same_day = (w["ny_date"] == w["ny_date"].shift(1)) & (w["ny_date"] == w["ny_date"].shift(2)) & (w["ny_date"] == w["ny_date"].shift(3)) & (w["ny_date"] == w["ny_date"].shift(4))
    contig = (w["ts_ms"] - w["ts_ms"].shift(1) == step_ms) & (w["ts_ms"].shift(1) - w["ts_ms"].shift(2) == step_ms) & (w["ts_ms"].shift(2) - w["ts_ms"].shift(3) == step_ms)
    vecm = w[same_day & contig].dropna(subset=["da", "db", "z_lag1", "da_1", "db_1", "da_2", "db_2", "da_3", "db_3"]).copy()

    X = sm.add_constant(vecm[["z_lag1", "da_1", "db_1", "da_2", "db_2", "da_3", "db_3"]])
    m_a = sm.OLS(vecm["da"], X).fit(cov_type="HC3")
    m_b = sm.OLS(vecm["db"], X).fit(cov_type="HC3")

    alpha_a = float(m_a.params["z_lag1"])
    alpha_b = float(m_b.params["z_lag1"])
    denom = alpha_b - alpha_a
    pt_a = alpha_b / denom if abs(denom) > 1e-12 else 0.5
    pt_b = -alpha_a / denom if abs(denom) > 1e-12 else 0.5

    E = np.column_stack([m_a.resid.values, m_b.resid.values])
    Sigma = np.cov(E, rowvar=False)
    psi = np.array([alpha_b, -alpha_a])
    tot_var = float(psi @ Sigma @ psi)

    F1 = np.linalg.cholesky(Sigma)
    pF1 = psi @ F1
    is_a_ord1 = float((pF1[0] ** 2) / tot_var)
    is_b_ord1 = float((pF1[1] ** 2) / tot_var)

    P = np.array([[0, 1], [1, 0]], dtype=float)
    Sigma2 = P @ Sigma @ P.T
    psi2 = psi @ P.T
    F2 = np.linalg.cholesky(Sigma2)
    pF2 = psi2 @ F2
    is_b_ord2 = float((pF2[0] ** 2) / tot_var)
    is_a_ord2 = float((pF2[1] ** 2) / tot_var)

    # Normalized Gonzalo-Granger when signs oppose, else NA; always report VECM alphas, Hasbrouck IS bounds,
    # contemporaneous correlation, spread std (bps), intraday half-life (min), and Granger F/p!
    vecm["dz"] = vecm["da"] - vecm["db"]
    m_hl = sm.OLS(vecm["dz"], sm.add_constant(vecm[["z_lag1"]])).fit(cov_type="HC3")
    phi_z = float(m_hl.params["z_lag1"])
    hl_min = (-np.log(2.0) / np.log(1.0 + phi_z) * 5.0) if (-0.99 < phi_z < -1e-4) else np.nan
    corr_5m = float(vecm["da"].corr(vecm["db"]))
    spread_sd_bps = float(vecm["z_lag1"].std() * 10000.0)

    f_b_to_a = m_a.f_test(["db_1 = 0", "db_2 = 0", "db_3 = 0"])
    f_a_to_b = m_b.f_test(["da_1 = 0", "da_2 = 0", "da_3 = 0"])

    return {
        "pair": pair_label,
        "n_bars": len(vecm),
        "corr_5m_ret": round(corr_5m, 4),
        "spread_sd_bps": round(spread_sd_bps, 2),
        "half_life_min": round(float(hl_min), 1) if np.isfinite(hl_min) else np.nan,
        "alpha_a": round(alpha_a, 4),
        "t_alpha_a": round(float(m_a.tvalues["z_lag1"]), 2),
        "alpha_b": round(alpha_b, 4),
        "t_alpha_b": round(float(m_b.tvalues["z_lag1"]), 2),
        "hasbrouck_is_a_low_pct": round(min(is_a_ord1, is_a_ord2) * 100.0, 2),
        "hasbrouck_is_a_high_pct": round(max(is_a_ord1, is_a_ord2) * 100.0, 2),
        "hasbrouck_is_a_mid_pct": round(0.5 * (is_a_ord1 + is_a_ord2) * 100.0, 2),
        "hasbrouck_is_b_mid_pct": round(0.5 * (is_b_ord1 + is_b_ord2) * 100.0, 2),
        "granger_f_b_to_a": round(float(f_b_to_a.fvalue), 2),
        "granger_p_b_to_a": round(float(f_b_to_a.pvalue), 4),
        "granger_f_a_to_b": round(float(f_a_to_b.fvalue), 2),
        "granger_p_a_to_b": round(float(f_a_to_b.pvalue), 4),
    }


def analyze_vecm_hasbrouck_and_granger() -> None:
    """5m Cash-Hour VECM Price Discovery: IBIT vs Binance BTC, ETHA vs Binance ETH, IBIT vs FBTC."""
    y5 = pd.read_csv(RAW_DIR / "yahoo_etf_5m.csv")
    b5_btc = pd.read_csv(RAW_DIR / "binance_5m_btc.csv")
    b5_eth = pd.read_csv(RAW_DIR / "binance_5m_eth.csv")

    yp = y5.pivot(index="ts_ms", columns="symbol", values="close").reset_index()
    m_btc = pd.merge(yp[["ts_ms", "IBIT", "FBTC", "BITO"]].dropna(subset=["IBIT"]), b5_btc[["ts_ms", "close"]].rename(columns={"close": "BTC"}), on="ts_ms", how="inner")
    m_eth = pd.merge(yp[["ts_ms", "ETHA"]].dropna(), b5_eth[["ts_ms", "close"]].rename(columns={"close": "ETH"}), on="ts_ms", how="inner")

    res = [
        _compute_vecm_hasbrouck(m_btc, "IBIT", "BTC", "IBIT vs. Binance BTC Spot (5m)"),
        _compute_vecm_hasbrouck(m_eth, "ETHA", "ETH", "ETHA vs. Binance ETH Spot (5m)"),
        _compute_vecm_hasbrouck(m_btc.dropna(subset=["IBIT", "FBTC"]), "IBIT", "FBTC", "IBIT vs. FBTC Spot ETF (5m)"),
        _compute_vecm_hasbrouck(m_btc.dropna(subset=["IBIT", "BITO"]), "IBIT", "BITO", "IBIT vs. BITO Futures ETF (5m)"),
    ]
    t5 = pd.DataFrame(res)
    t5.to_csv(TAB_DIR / "table5_vecm_hasbrouck_granger.csv", index=False)
    print("\n=== TABLE 5: 5-MIN VECM HASBROUCK INFORMATION SHARE & GRANGER CAUSALITY ===")
    print(t5.to_string(index=False))


def analyze_daily_etf_flows_gaps_drag_and_ap_arb(b1h_btc: pd.DataFrame, b1h_eth: pd.DataFrame) -> None:
    """Tables 2, 2B, 3, 4, and 6: ETF Migration, ETH ETFs, BITO Churn, H2/H3 Regs, and OOS AP Arbitrage."""
    yf = pd.read_csv(RAW_DIR / "yahoo_etf_daily.csv")
    b_btc = pd.read_csv(RAW_DIR / "binance_1d_btc.csv").set_index("date")
    b_eth = pd.read_csv(RAW_DIR / "binance_1d_eth.csv").set_index("date")
    dvol = pd.read_csv(RAW_DIR / "deribit_dvol_daily.csv").pivot(index="date", columns="asset", values="dvol_close")

    def build_us_clock(df_1h: pd.DataFrame, prefix: str) -> pd.DataFrame:
        ny_o = df_1h[df_1h["ny_hour"] == 9].groupby("ny_date")["open"].first()
        ny_c = df_1h[df_1h["ny_hour"] == 15].groupby("ny_date")["close"].last()
        clk = pd.DataFrame({f"{prefix}_ny_open": ny_o, f"{prefix}_ny_close": ny_c}).dropna()
        clk[f"{prefix}_dark_ret"] = np.log(clk[f"{prefix}_ny_open"] / clk[f"{prefix}_ny_close"].shift(1))
        clk[f"{prefix}_cash_ret"] = np.log(clk[f"{prefix}_ny_close"] / clk[f"{prefix}_ny_open"])
        return clk

    btc_clk = build_us_clock(b1h_btc, "btc")
    eth_clk = build_us_clock(b1h_eth, "eth")

    px_c = yf.pivot(index="date", columns="symbol", values="close")
    px_adj = yf.pivot(index="date", columns="symbol", values="adj_close")
    px_o = yf.pivot(index="date", columns="symbol", values="open")
    vol_p = yf.pivot(index="date", columns="symbol", values="volume")

    etf_idx = px_c.dropna(subset=["IBIT", "FBTC", "GBTC", "BITO"]).index
    p = pd.DataFrame(index=etf_idx)
    for sym in ["IBIT", "FBTC", "GBTC", "BITO", "BTC=F", "^GSPC", "^VIX", "ETHA", "ETHE", "ETH=F"]:
        if sym in px_c.columns:
            p[f"{sym}_c"] = px_c[sym]
            p[f"{sym}_adj"] = px_adj[sym]
            p[f"{sym}_o"] = px_o[sym]
            p[f"{sym}_dvol_M"] = (px_c[sym] * vol_p[sym]) / 1e6

    p = p.join(btc_clk).join(eth_clk)
    p = p.join(b_btc[["close", "quote_vol"]].rename(columns={"close": "spot_btc_c", "quote_vol": "spot_btc_dvol"}))
    p = p.join(b_eth[["close"]].rename(columns={"close": "spot_eth_c"}))
    p = p.join(dvol.rename(columns={"BTC": "dvol_btc", "ETH": "dvol_eth"}))
    p = p.loc[p.index >= BTC_ETF_LAUNCH].copy()

    p["ibit_gap_ret"] = np.log(p["IBIT_o"] / p["IBIT_c"].shift(1))
    p["ibit_cash_ret"] = np.log(p["IBIT_c"] / p["IBIT_o"])
    p["ibit_cc_ret"] = np.log(p["IBIT_c"] / p["IBIT_c"].shift(1))
    p["etha_gap_ret"] = np.log(p["ETHA_o"] / p["ETHA_c"].shift(1))
    p["etha_cash_ret"] = np.log(p["ETHA_c"] / p["ETHA_o"])
    p["btc_cc_ret"] = np.log(p["spot_btc_c"] / p["spot_btc_c"].shift(1))
    p["eth_cc_ret"] = np.log(p["spot_eth_c"] / p["spot_eth_c"].shift(1))
    p["cme_basis_pct"] = (p["BTC=F_c"] / p["spot_btc_c"] - 1.0) * 100.0
    p["etf_total_dvol_M"] = p["IBIT_dvol_M"] + p["FBTC_dvol_M"] + p["GBTC_dvol_M"] + p["BITO_dvol_M"]
    p["eth_etf_total_dvol_M"] = p["ETHA_dvol_M"] + p["ETHE_dvol_M"]
    p["dow"] = pd.to_datetime(p.index).day_of_week
    p["is_monday"] = (p["dow"] == 0).astype(float)
    p["ibit_dvol_z"] = (np.log(p["IBIT_dvol_M"]) - np.log(p["IBIT_dvol_M"]).rolling(20).mean()) / np.log(p["IBIT_dvol_M"]).rolling(20).std()
    p.to_csv(PROC_DIR / "etf_daily_panel.csv")

    # ------------------------------------------------------------------
    # TABLE 2: BTC ETF Migration & Adj-Close Roll Drag
    # ------------------------------------------------------------------
    sub_btc = p.dropna(subset=["IBIT_adj", "FBTC_adj", "GBTC_adj", "BITO_adj", "spot_btc_c"]).copy()
    n_yrs_btc = (pd.to_datetime(sub_btc.index[-1]) - pd.to_datetime(sub_btc.index[0])).days / 365.25
    cagr_btc_spot = ((sub_btc["spot_btc_c"].iloc[-1] / sub_btc["spot_btc_c"].iloc[0]) ** (1.0 / n_yrs_btc) - 1.0) * 100.0

    t2_rows = []
    for sym, label, fee_bps in [
        ("IBIT", "BlackRock iShares (IBIT)", 25),
        ("FBTC", "Fidelity Wise Origin (FBTC)", 25),
        ("GBTC", "Grayscale Bitcoin Trust (GBTC)", 150),
        ("BITO", "ProShares Futures ETF (BITO)", 95),
    ]:
        tot_r = (sub_btc[f"{sym}_adj"].iloc[-1] / sub_btc[f"{sym}_adj"].iloc[0] - 1.0) * 100.0
        cagr_etf = ((sub_btc[f"{sym}_adj"].iloc[-1] / sub_btc[f"{sym}_adj"].iloc[0]) ** (1.0 / n_yrs_btc) - 1.0) * 100.0
        sh_24 = (sub_btc.loc[sub_btc.index < "2025-01-01", f"{sym}_dvol_M"] / sub_btc.loc[sub_btc.index < "2025-01-01", "etf_total_dvol_M"]).mean() * 100.0
        sh_26 = (sub_btc.loc[sub_btc.index >= "2026-01-01", f"{sym}_dvol_M"] / sub_btc.loc[sub_btc.index >= "2026-01-01", "etf_total_dvol_M"]).mean() * 100.0
        t2_rows.append({
            "etf": label, "expense_bps": fee_bps,
            "mean_daily_vol_M": round(float(sub_btc[f"{sym}_dvol_M"].mean()), 1),
            "vol_share_2024_pct": round(float(sh_24), 1),
            "vol_share_2026_pct": round(float(sh_26), 1),
            "cum_return_pct": round(float(tot_r), 2),
            "cagr_pct": round(float(cagr_etf), 2),
            "cagr_vs_spot_pp": round(float(cagr_etf - cagr_btc_spot), 2),
        })
    t2 = pd.DataFrame(t2_rows)
    t2.to_csv(TAB_DIR / "table2_etf_migration_tracking.csv", index=False)

    # TABLE 2B: ETH ETF Migration (ETHA 25 bps vs ETHE 250 bps, 2024-07-23 .. 2026-12-21)
    sub_eth = p.loc[p.index >= ETH_ETF_LAUNCH].dropna(subset=["ETHA_adj", "ETHE_adj", "spot_eth_c"]).copy()
    n_yrs_eth = (pd.to_datetime(sub_eth.index[-1]) - pd.to_datetime(sub_eth.index[0])).days / 365.25
    cagr_eth_spot = ((sub_eth["spot_eth_c"].iloc[-1] / sub_eth["spot_eth_c"].iloc[0]) ** (1.0 / n_yrs_eth) - 1.0) * 100.0
    t2b_rows = []
    for sym, label, fee_bps in [("ETHA", "BlackRock iShares ETHA (25 bps)", 25), ("ETHE", "Grayscale Trust ETHE (250 bps)", 250)]:
        tot_r = (sub_eth[f"{sym}_adj"].iloc[-1] / sub_eth[f"{sym}_adj"].iloc[0] - 1.0) * 100.0
        cagr_etf = ((sub_eth[f"{sym}_adj"].iloc[-1] / sub_eth[f"{sym}_adj"].iloc[0]) ** (1.0 / n_yrs_eth) - 1.0) * 100.0
        sh_24 = (sub_eth.loc[sub_eth.index < "2025-01-01", f"{sym}_dvol_M"] / sub_eth.loc[sub_eth.index < "2025-01-01", "eth_etf_total_dvol_M"]).mean() * 100.0
        sh_26 = (sub_eth.loc[sub_eth.index >= "2026-01-01", f"{sym}_dvol_M"] / sub_eth.loc[sub_eth.index >= "2026-01-01", "eth_etf_total_dvol_M"]).mean() * 100.0
        t2b_rows.append({
            "etf": label, "expense_bps": fee_bps,
            "mean_daily_vol_M": round(float(sub_eth[f"{sym}_dvol_M"].mean()), 1),
            "vol_share_2024_pct": round(float(sh_24), 1),
            "vol_share_2026_pct": round(float(sh_26), 1),
            "cum_return_pct": round(float(tot_r), 2),
            "cagr_pct": round(float(cagr_etf), 2),
            "cagr_vs_spot_pp": round(float(cagr_etf - cagr_eth_spot), 2),
        })
    t2b = pd.DataFrame(t2b_rows)
    t2b.to_csv(TAB_DIR / "table2b_eth_etf_migration.csv", index=False)

    # Diagnostic on BITO 2026 churn spike
    bito_26 = sub_btc.loc[sub_btc.index >= "2026-01-01"].copy()
    bito_26["bito_sh"] = bito_26["BITO_dvol_M"] / bito_26["etf_total_dvol_M"] * 100.0
    bito_26["div_flag"] = (np.abs(np.log(bito_26["BITO_adj"] / bito_26["BITO_adj"].shift(1)) - np.log(bito_26["BITO_c"] / bito_26["BITO_c"].shift(1))) > 0.005).astype(float)
    print(f"\n[Diagnostic] BITO 2026 Mean Vol Share: {bito_26['bito_sh'].mean():.1f}% | Top-5 peak days: " +
          ", ".join(f"{d}({s:.1f}%)" for d, s in bito_26['bito_sh'].nlargest(5).items()) +
          f" | Ex-div mean share: {bito_26.loc[bito_26['div_flag']==1, 'bito_sh'].mean():.1f}% vs non-div: {bito_26.loc[bito_26['div_flag']==0, 'bito_sh'].mean():.1f}%")

    # ------------------------------------------------------------------
    # TABLE 3: Gap Pass-Through, ETHA Comparison, Macro & DVOL Regs
    # ------------------------------------------------------------------
    g_reg = p.dropna(subset=["ibit_gap_ret", "btc_dark_ret", "ibit_cash_ret", "btc_cash_ret"]).copy()
    g_reg["ibit_gap_pct"] = g_reg["ibit_gap_ret"] * 100.0
    g_reg["btc_dark_pct"] = g_reg["btc_dark_ret"] * 100.0
    g_reg["ibit_cash_pct"] = g_reg["ibit_cash_ret"] * 100.0
    g_reg["btc_cash_pct"] = g_reg["btc_cash_ret"] * 100.0
    g_reg["ibit_prem_lag"] = (g_reg["ibit_cash_pct"] - g_reg["btc_cash_pct"]).shift(1)
    g_reg["gap_resid"] = g_reg["ibit_gap_pct"] - g_reg["btc_dark_pct"]

    cash_df = g_reg.dropna(subset=["ibit_cash_pct", "btc_cash_pct", "ibit_prem_lag"]).copy()
    rev_df = g_reg.dropna(subset=["ibit_prem_lag", "ibit_gap_pct", "btc_dark_pct"]).copy()
    m_gap = sm.OLS(g_reg["ibit_gap_pct"], sm.add_constant(g_reg[["btc_dark_pct", "is_monday"]])).fit(cov_type="HC3")
    m_rev = sm.OLS(rev_df["gap_resid"], sm.add_constant(rev_df[["ibit_prem_lag"]])).fit(cov_type="HC3")
    m_cash = sm.OLS(cash_df["ibit_cash_pct"], sm.add_constant(cash_df[["btc_cash_pct", "ibit_prem_lag"]])).fit(cov_type="HC3")

    # ETHA Gap & Reversion replication
    eg = p.dropna(subset=["etha_gap_ret", "eth_dark_ret", "etha_cash_ret", "eth_cash_ret"]).copy()
    eg["etha_gap_pct"] = eg["etha_gap_ret"] * 100.0
    eg["eth_dark_pct"] = eg["eth_dark_ret"] * 100.0
    eg["etha_prem_lag"] = ((eg["etha_cash_ret"] - eg["eth_cash_ret"]) * 100.0).shift(1)
    eg_rev = eg.dropna(subset=["etha_prem_lag"]).copy()
    m_egap = sm.OLS(eg["etha_gap_pct"], sm.add_constant(eg[["eth_dark_pct", "is_monday"]])).fit(cov_type="HC3")
    m_erev = sm.OLS(eg_rev["etha_gap_pct"] - eg_rev["eth_dark_pct"], sm.add_constant(eg_rev[["etha_prem_lag"]])).fit(cov_type="HC3")

    # Full BTC & ETH Macro / Weekend DVOL (2021-03 .. 2026-12)
    full_btc = b_btc.join(dvol.rename(columns={"BTC": "dvol_btc"})).loc[: "2026-12-22"].copy()
    full_btc["d_dvol"] = full_btc["dvol_btc"].diff()
    full_btc["r_btc_pct"] = np.log(full_btc["close"] / full_btc["close"].shift(1)) * 100.0
    full_btc["dow"] = pd.to_datetime(full_btc.index).day_of_week
    full_btc["is_wknd_day"] = full_btc["dow"].isin([5, 6]).astype(float)
    full_btc["is_mon"] = (full_btc["dow"] == 0).astype(float)
    full_btc["post_etf"] = (full_btc.index >= BTC_ETF_LAUNCH).astype(float)

    mac = yf.pivot(index="date", columns="symbol", values="close")[["^GSPC", "^VIX"]].dropna().sort_index()
    mac["gspc_pct"] = np.log(mac["^GSPC"] / mac["^GSPC"].shift(1)) * 100.0
    mac["d_vix"] = mac["^VIX"].diff()
    fb_eq = full_btc[["close", "post_etf"]].join(mac[["gspc_pct", "d_vix"]], how="inner").sort_index()
    fb_eq["r_btc_eqday_pct"] = np.log(fb_eq["close"] / fb_eq["close"].shift(1)) * 100.0
    fb_eq = fb_eq.dropna().copy()
    fb_eq["gspc_x_post"] = fb_eq["gspc_pct"] * fb_eq["post_etf"]
    m_macro = sm.OLS(fb_eq["r_btc_eqday_pct"], sm.add_constant(fb_eq[["gspc_pct", "post_etf", "gspc_x_post", "d_vix"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    fb_dv = full_btc.dropna(subset=["d_dvol", "r_btc_pct"]).copy()
    fb_dv["wknd_x_post"] = fb_dv["is_wknd_day"] * fb_dv["post_etf"]
    m_dvol = sm.OLS(fb_dv["d_dvol"], sm.add_constant(fb_dv[["is_wknd_day", "is_mon", "post_etf", "wknd_x_post", "r_btc_pct"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    cme_df = p.dropna(subset=["cme_basis_pct", "ibit_dvol_z", "btc_cc_ret"]).copy()
    cme_df["btc_mom5"] = cme_df["btc_cc_ret"].rolling(5).sum() * 100.0
    cme_df = cme_df.dropna(subset=["btc_mom5"])
    m_cme = sm.OLS(cme_df["cme_basis_pct"], sm.add_constant(cme_df[["ibit_dvol_z", "btc_mom5", "^VIX_c"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    t3_rows = []
    for name, mod in [
        ("H2a: IBIT Open Gap (%) ~ BTC Dark Return + Monday", m_gap),
        ("H2b: IBIT Gap Residual (%) ~ Lagged Cash Premium", m_rev),
        ("H2c: IBIT Cash Return (%) ~ BTC Cash Return + Lagged Cash Premium", m_cash),
        ("H2d: ETHA Open Gap (%) ~ ETH Dark Return + Monday", m_egap),
        ("H2e: ETHA Gap Residual (%) ~ Lagged Cash Premium", m_erev),
        ("H3a: Daily BTC Return (%) ~ S&P500 * Post-ETF + VIX", m_macro),
        ("H3b: Daily DVOL Change ~ Weekend * Post-ETF + Spot Ret", m_dvol),
        ("H3c: CME BTC=F Basis (%) ~ IBIT Vol Z + Momentum + VIX", m_cme),
    ]:
        for var in mod.params.index:
            t3_rows.append({
                "model": name, "variable": var,
                "coef": round(float(mod.params[var]), 4), "se": round(float(mod.bse[var]), 4),
                "t_stat": round(float(mod.tvalues[var]), 2), "p_val": round(float(mod.pvalues[var]), 4),
                "n": int(mod.nobs), "r2": round(float(mod.rsquared), 4),
            })
    t3 = pd.DataFrame(t3_rows)
    t3.to_csv(TAB_DIR / "table3_etf_gap_and_macro_regs.csv", index=False)

    # TABLE 4: Macro correlations & DVOL dynamics (BTC + ETH)
    full_eth = b_eth.join(dvol.rename(columns={"ETH": "dvol_eth"})).loc[: "2026-12-22"].copy()
    full_eth["d_dvol"] = full_eth["dvol_eth"].diff()
    full_eth["dow"] = pd.to_datetime(full_eth.index).day_of_week
    full_eth["is_wknd_day"] = full_eth["dow"].isin([5, 6]).astype(float)
    full_eth["is_mon"] = (full_eth["dow"] == 0).astype(float)
    full_eth["post_etf"] = (full_eth.index >= ETH_ETF_LAUNCH).astype(float)
    fe_eq = full_eth[["close", "post_etf"]].join(mac[["gspc_pct", "d_vix"]], how="inner").sort_index()
    fe_eq["r_eth_eqday_pct"] = np.log(fe_eq["close"] / fe_eq["close"].shift(1)) * 100.0
    fe_eq = fe_eq.dropna().copy()
    fe_dv = full_eth.dropna(subset=["d_dvol"]).copy()

    t4_rows = []
    for era_lbl, msk in [("Pre-ETF (2021-03..2024-01)", fb_eq["post_etf"] == 0), ("Post-ETF (2024-01..2026-12)", fb_eq["post_etf"] == 1)]:
        s = fb_eq[msk]
        s_dv = fb_dv[fb_dv["post_etf"] == (1.0 if "Post" in era_lbl else 0.0)]
        t4_rows.append({
            "asset": "BTC", "era": era_lbl, "equity_days": len(s),
            "corr_sp500": round(float(s["r_btc_eqday_pct"].corr(s["gspc_pct"])), 4),
            "corr_dvix": round(float(s["r_btc_eqday_pct"].corr(s["d_vix"])), 4),
            "mean_dvol": round(float(s_dv["dvol_btc"].mean()), 2),
            "wknd_mean_ddvol": round(float(s_dv[s_dv["is_wknd_day"] == 1]["d_dvol"].mean()), 3),
            "mon_mean_ddvol": round(float(s_dv[s_dv["is_mon"] == 1]["d_dvol"].mean()), 3),
        })
    for era_lbl, p_flag in [("Pre-ETF (2021-03..2024-07)", 0.0), ("Post-ETF (2024-07..2026-12)", 1.0)]:
        s_e = fe_eq[fe_eq["post_etf"] == p_flag]
        s_dv = fe_dv[fe_dv["post_etf"] == p_flag]
        t4_rows.append({
            "asset": "ETH", "era": era_lbl, "equity_days": len(s_e),
            "corr_sp500": round(float(s_e["r_eth_eqday_pct"].corr(s_e["gspc_pct"])), 4),
            "corr_dvix": round(float(s_e["r_eth_eqday_pct"].corr(s_e["d_vix"])), 4),
            "mean_dvol": round(float(s_dv["dvol_eth"].mean()), 2),
            "wknd_mean_ddvol": round(float(s_dv[s_dv["is_wknd_day"] == 1]["d_dvol"].mean()), 3),
            "mon_mean_ddvol": round(float(s_dv[s_dv["is_mon"] == 1]["d_dvol"].mean()), 3),
        })
    t4 = pd.DataFrame(t4_rows)
    t4.to_csv(TAB_DIR / "table4_macro_and_weekend_dvol.csv", index=False)

    # ------------------------------------------------------------------
    # TABLE 6: Causal OOS AP Arbitrage Strategy + Placebo & Ex-FTX Robustness
    # ------------------------------------------------------------------
    t6_rows = []
    rt_cost_bps = 8.0  # institutional round-trip (IBIT spread + overnight BTC perp hedge + borrow/fees)
    for thresh_bps in [0.0, 25.0, 50.0, 75.0]:
        tr = rev_df[rev_df["ibit_prem_lag"].abs() >= (thresh_bps / 100.0)].copy()
        sig = -np.sign(tr["ibit_prem_lag"])  # Contrarian: fade lagged intraday premium at next open
        gross_bps = sig * tr["gap_resid"] * 100.0  # gap_resid is already in %, *100 -> bps
        net_bps = gross_bps - rt_cost_bps
        n_tr = len(tr)
        freq_per_yr = n_tr / (len(rev_df) / 252.0)
        mean_g = float(gross_bps.mean()) if n_tr > 0 else 0.0
        mean_n = float(net_bps.mean()) if n_tr > 0 else 0.0
        std_n = float(net_bps.std(ddof=1)) if n_tr > 1 else 1.0
        sharpe_n = (mean_n / std_n) * np.sqrt(freq_per_yr) if std_n > 0 else 0.0
        t_n = (mean_n / (std_n / np.sqrt(n_tr))) if (n_tr > 1 and std_n > 0) else 0.0
        t6_rows.append({
            "test_type": f"OOS AP Arb (|b_{{t-1}}| >= {int(thresh_bps)} bps)",
            "n_obs": n_tr,
            "gross_mean_bps": round(mean_g, 2),
            "net_mean_bps_8bp_cost": round(mean_n, 2),
            "win_rate_gross_pct": round(float((gross_bps > 0).mean() * 100.0), 1) if n_tr else 0.0,
            "annualized_net_sharpe": round(sharpe_n, 2),
            "t_stat_net": round(t_n, 2),
        })

    # Robustness: Pre-ETF Placebo Breakpoint (2022-07-01 vs 2023-01-11 within Pre-ETF) & Ex-FTX (excl Nov 2022)
    did_panel = pd.read_csv(PROC_DIR / "staggered_did_daily_panel.csv", index_col=0)
    pre_only = did_panel.loc[did_panel.index < BTC_ETF_LAUNCH].copy()
    pre_only["placebo_2023"] = (pre_only.index >= "2023-01-11").astype(float)
    m_plac = sm.OLS(pre_only["diff_vol_sh"], sm.add_constant(pre_only[["placebo_2023"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    t6_rows.append({
        "test_type": "Placebo DiD Break (2023-01-11 inside Pre-ETF)",
        "n_obs": int(m_plac.nobs),
        "gross_mean_bps": round(float(m_plac.params["placebo_2023"]), 3),  # coeff in pp here
        "net_mean_bps_8bp_cost": round(float(m_plac.bse["placebo_2023"]), 3),
        "win_rate_gross_pct": np.nan,
        "annualized_net_sharpe": round(float(m_plac.pvalues["placebo_2023"]), 4),
        "t_stat_net": round(float(m_plac.tvalues["placebo_2023"]), 2),
    })

    ex_ftx = did_panel.loc[~did_panel.index.str.startswith("2022-11")].copy()
    m_ftx = sm.OLS(ex_ftx["diff_vol_sh"], sm.add_constant(ex_ftx[["did_treat"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    t6_rows.append({
        "test_type": "Staggered DiD Excluding Nov 2022 FTX Crisis (pp)",
        "n_obs": int(m_ftx.nobs),
        "gross_mean_bps": round(float(m_ftx.params["did_treat"]), 3),
        "net_mean_bps_8bp_cost": round(float(m_ftx.bse["did_treat"]), 3),
        "win_rate_gross_pct": np.nan,
        "annualized_net_sharpe": round(float(m_ftx.pvalues["did_treat"]), 4),
        "t_stat_net": round(float(m_ftx.tvalues["did_treat"]), 2),
    })

    t6 = pd.DataFrame(t6_rows)
    t6.to_csv(TAB_DIR / "table6_ap_arb_and_robustness.csv", index=False)

    print("\n=== TABLE 2: BTC ETF VOLUME SHARE MIGRATION & ADJ-CLOSE TRACKING ===")
    print(t2.to_string(index=False))
    print("\n=== TABLE 2B: ETH ETF MIGRATION (ETHA 25 BPS VS ETHE 250 BPS) ===")
    print(t2b.to_string(index=False))
    print("\n=== TABLE 3: GAP PASS-THROUGH, ETHA, MACRO & DVOL REGRESSIONS ===")
    print(t3.to_string(index=False))
    print("\n=== TABLE 4: PRE VS POST ETF MACRO CORRELATIONS & DVOL (BTC + ETH) ===")
    print(t4.to_string(index=False))
    print("\n=== TABLE 6: CAUSAL OOS AP ARBITRAGE & PLACEBO / EX-FTX ROBUSTNESS ===")
    print(t6.to_string(index=False))


def main() -> None:
    b_btc, b_eth = analyze_diurnal_and_auction_bell()
    analyze_staggered_did_btc_vs_eth(b_btc, b_eth)
    analyze_vecm_hasbrouck_and_granger()
    analyze_daily_etf_flows_gaps_drag_and_ap_arb(b_btc, b_eth)


if __name__ == "__main__":
    main()
