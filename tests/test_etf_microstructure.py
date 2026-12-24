"""Automated integrity and econometrics verification tests for Paper #13."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_raw_and_processed_artifacts_exist() -> None:
    for rel in [
        "data/raw/yahoo_etf_daily.csv",
        "data/raw/yahoo_etf_15m.csv",
        "data/raw/yahoo_etf_5m.csv",
        "data/raw/binance_1h_btc.csv",
        "data/raw/binance_1h_eth.csv",
        "data/raw/binance_15m_btc.csv",
        "data/raw/binance_15m_eth.csv",
        "data/raw/binance_5m_btc.csv",
        "data/raw/binance_5m_eth.csv",
        "data/raw/deribit_dvol_daily.csv",
        "data/processed/etf_daily_panel.csv",
        "data/processed/staggered_did_daily_panel.csv",
        "data/processed/intraday_15m_profile.csv",
        "data/tables/table1a_pre_post_etf_diurnal.csv",
        "data/tables/table1b_multi_etf_15m_bell.csv",
        "data/tables/table1c_staggered_did.csv",
        "data/tables/table2_etf_migration_tracking.csv",
        "data/tables/table2b_eth_etf_migration.csv",
        "data/tables/table3_etf_gap_and_macro_regs.csv",
        "data/tables/table4_macro_and_weekend_dvol.csv",
        "data/tables/table5_vecm_hasbrouck_granger.csv",
        "data/tables/table6_ap_arb_and_robustness.csv",
    ]:
        p = ROOT / rel
        assert p.exists(), f"Missing artifact: {rel}"
        assert p.stat().st_size > 100, f"Empty artifact: {rel}"


def test_diurnal_staggered_did_and_close_placebos() -> None:
    t1a = pd.read_csv(ROOT / "data/tables/table1a_pre_post_etf_diurnal.csv")
    for asset in ["BTC", "ETH"]:
        post_c = t1a[(t1a["asset"] == asset) & (t1a["era"] == "Post-ETF") & (t1a["session"].str.contains("Cash"))].iloc[0]
        pre_c = t1a[(t1a["asset"] == asset) & (t1a["era"] == "Pre-ETF") & (t1a["session"].str.contains("Cash"))].iloc[0]
        assert post_c["vol_share_pct"] > pre_c["vol_share_pct"]
        assert post_c["var_share_pct"] > pre_c["var_share_pct"]

    t1b = pd.read_csv(ROOT / "data/tables/table1b_multi_etf_15m_bell.csv").set_index("instrument")
    assert t1b.loc["IBIT (Spot BTC)", "close_to_midday_ratio"] > 2.0
    assert t1b.loc["ETHA (Spot ETH)", "close_to_midday_ratio"] > 2.0
    assert t1b.loc["BITO (CME Futures)", "close_to_midday_ratio"] < 1.0

    t1c = pd.read_csv(ROOT / "data/tables/table1c_staggered_did.csv")
    vol_did = t1c[t1c["outcome"] == "US Cash Volume Share (%)"]
    assert (vol_did["did_coef"] > 2.0).all()
    assert (vol_did["t_hac5"] > 4.0).all()


def test_vecm_roll_drag_and_oos_ap_arbitrage() -> None:
    t2 = pd.read_csv(ROOT / "data/tables/table2_etf_migration_tracking.csv").set_index("etf")
    assert t2.loc["BlackRock iShares (IBIT)", "vol_share_2026_pct"] > 50.0
    assert t2.loc["BlackRock iShares (IBIT)", "cagr_vs_spot_pp"] > t2.loc["ProShares Futures ETF (BITO)", "cagr_vs_spot_pp"] + 3.0

    t2b = pd.read_csv(ROOT / "data/tables/table2b_eth_etf_migration.csv").set_index("etf")
    assert t2b.loc["BlackRock iShares ETHA (25 bps)", "vol_share_2026_pct"] > 80.0

    t5 = pd.read_csv(ROOT / "data/tables/table5_vecm_hasbrouck_granger.csv").set_index("pair")
    assert t5.loc["IBIT vs. Binance BTC Spot (5m)", "corr_5m_ret"] > 0.99
    assert t5.loc["IBIT vs. BITO Futures ETF (5m)", "granger_p_a_to_b"] < 0.02

    t6 = pd.read_csv(ROOT / "data/tables/table6_ap_arb_and_robustness.csv").set_index("test_type")
    assert t6.loc["OOS AP Arb (|b_{t-1}| >= 50 bps)", "net_mean_bps_8bp_cost"] > 5.0
    assert t6.loc["Placebo DiD Break (2023-01-11 inside Pre-ETF)", "annualized_net_sharpe"] > 0.05  # p-val > 0.05


def test_ibit_options_staggered_did() -> None:
    t7 = pd.read_csv(ROOT / "data/tables/table7_ibit_options_staggered_did.csv")
    cl_dvol = t7[(t7["window"].str.startswith("Clean_BTC_Only")) & (t7["outcome"].str.startswith("Implied"))].iloc[0]
    cl_rv = t7[(t7["window"].str.startswith("Clean_BTC_Only")) & (t7["outcome"].str.startswith("30d Realized"))].iloc[0]
    cl_vrp = t7[(t7["window"].str.startswith("Clean_BTC_Only")) & (t7["outcome"].str.startswith("Variance Risk"))].iloc[0]
    assert cl_dvol["did_coef"] < -4.0 and cl_dvol["t_hac10"] < -4.0
    assert cl_rv["did_coef"] < -8.0 and cl_rv["t_hac10"] < -4.0
    assert cl_vrp["did_coef"] > 3.0 and cl_vrp["t_hac10"] > 3.0


def test_figures_generated() -> None:
    for fn in [
        "fig1_diurnal_bell_and_close_auction.png",
        "fig2_etf_share_migration_and_drag.png",
        "fig3_weekend_gap_passthrough.png",
        "fig4_macro_beta_and_weekend_dvol.png",
        "fig5_staggered_did_and_ap_arb.png",
        "fig6_ibit_options_launch_did.png",
    ]:
        p = ROOT / "paper" / "figures" / fn
        assert p.exists() and p.stat().st_size > 20000
