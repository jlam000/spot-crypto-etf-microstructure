"""Automated integrity and econometrics verification tests for Paper #13."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_raw_and_processed_artifacts_exist() -> None:
    for rel in [
        "data/raw/yahoo_etf_daily.csv",
        "data/raw/yahoo_etf_15m.csv",
        "data/raw/binance_1h_btc.csv",
        "data/raw/binance_15m_btc.csv",
        "data/raw/deribit_dvol_daily.csv",
        "data/processed/etf_daily_panel.csv",
        "data/processed/intraday_15m_profile.csv",
        "data/tables/table1a_pre_post_etf_diurnal.csv",
        "data/tables/table2_etf_migration_tracking.csv",
        "data/tables/table3_etf_gap_and_macro_regs.csv",
        "data/tables/table4_macro_and_weekend_dvol.csv",
    ]:
        p = ROOT / rel
        assert p.exists(), f"Missing artifact: {rel}"
        assert p.stat().st_size > 100, f"Empty artifact: {rel}"


def test_diurnal_concentration_and_close_auction_bell() -> None:
    t1a = pd.read_csv(ROOT / "data/tables/table1a_pre_post_etf_diurnal.csv")
    post_cash = t1a[(t1a["era"].str.startswith("Post")) & (t1a["session"].str.contains("Cash"))].iloc[0]
    pre_cash = t1a[(t1a["era"].str.startswith("Pre")) & (t1a["session"].str.contains("Cash"))].iloc[0]
    assert post_cash["vol_share_pct"] > pre_cash["vol_share_pct"]
    assert post_cash["var_share_pct"] > 35.0

    prof = pd.read_csv(ROOT / "data/processed/intraday_15m_profile.csv").set_index("ny_hhmm")
    assert prof.loc["09:30", "ibit_mean_dvol_M"] > prof.loc["12:00", "ibit_mean_dvol_M"] * 5.0
    assert prof.loc["15:45", "ibit_mean_dvol_M"] > prof.loc["12:00", "ibit_mean_dvol_M"] * 2.0


def test_gap_passthrough_ap_reversion_and_roll_drag() -> None:
    t2 = pd.read_csv(ROOT / "data/tables/table2_etf_migration_tracking.csv").set_index("etf")
    ibit = t2.loc["BlackRock iShares (IBIT)"]
    bito = t2.loc["ProShares Futures ETF (BITO)"]
    assert ibit["vol_share_2026_pct"] > 50.0
    assert ibit["cagr_vs_btc_spot_pp"] > bito["cagr_vs_btc_spot_pp"] + 3.0

    t3 = pd.read_csv(ROOT / "data/tables/table3_etf_gap_and_macro_regs.csv")
    h2a = t3[(t3["model"].str.startswith("H2a")) & (t3["variable"] == "btc_dark_pct")].iloc[0]
    h2b = t3[(t3["model"].str.startswith("H2b")) & (t3["variable"] == "ibit_prem_lag")].iloc[0]
    assert h2a["r2"] > 0.75 and h2a["t_hc3"] > 20.0
    assert h2b["coef"] < -0.10 and h2b["t_hc3"] < -2.0


def test_figures_generated() -> None:
    for fn in [
        "fig1_diurnal_bell_and_close_auction.png",
        "fig2_etf_share_migration_and_drag.png",
        "fig3_weekend_gap_passthrough.png",
        "fig4_macro_beta_and_weekend_dvol.png",
    ]:
        p = ROOT / "paper" / "figures" / fn
        assert p.exists() and p.stat().st_size > 20000
