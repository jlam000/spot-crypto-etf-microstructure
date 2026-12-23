# Spot Crypto ETFs & 24/7 Microstructure

[![CI Tests](https://github.com/jlam000/spot-crypto-etf-microstructure/actions/workflows/ci.yml/badge.svg)](https://github.com/jlam000/spot-crypto-etf-microstructure/actions/workflows/ci.yml)

**Wall Street Hours in a 24/7 Market: Spot Crypto ETFs, Closing-Auction Clustering, and Weekend Price Discovery**

* **Author:** Dr. Tsz Leung Lam (Independent Researcher, Hong Kong)
* **Paper:** [`paper/PAPER.md`](paper/PAPER.md) | [`paper/PAPER.pdf`](paper/PAPER.pdf) | [`arXiv Source (.tar.gz)`](paper/arxiv/arxiv_submission.tar.gz)
* **Sample:** 39,267 hourly Binance BTC spot bars (2022–2026), 12,401 daily ETF/macro observations (`IBIT`, `FBTC`, `GBTC`, `BITO`, `ETHA`, `ETHE`, `BTC=F`, `ETH=F`, `^GSPC`, `^VIX`), 6,176 synchronized 15-minute intraday bars, and 2,095 daily Deribit `DVOL` changes.

## Key Findings

1. **Wall Street Clock Concentration (`34.35%` Vol / `39.70%` Var):** The 35 weekly U.S. equity cash hours (20.8% of the week) generate **34.35%** of global BTC spot volume (up from **31.86%** pre-ETF) at **$132.6M/hr** (**2.55x** weekend hourly liquidity).
2. **15-Minute Open & AP Close-Auction Bell:** `IBIT` averages **$445.94M/15m** at `09:30 ET`, compresses to **$50.72M/15m** at `12:00 ET`, and surges **2.32x** to **$117.73M/15m** in the `15:45 ET` closing auction. Binance BTC spot spikes synchronously at `09:30 ET` (**$43.55M/15m**, `56.47 bps`) but stays flat at the close (**$18.22M/15m**).
3. **Dark-Window Price Discovery & Overnight AP Arbitrage:** Dark-market BTC moves pass into `IBIT` open gaps with *β* = `1.0621` (*t* = `32.20`, *R*² = `0.8197`) and zero Monday anomaly (*t* = `0.28`), while **22.29%** of lagged cash-hour `IBIT`-minus-BTC residuals mean-revert at the next `09:30 ET` open (*t* = `-2.36`, *p* = `0.0182`).
4. **Futures Roll Drag vs. Physical Consolidation:** On a dividend-reinvested `Adj. Close` basis over 2024–2026, `BITO` suffered **-5.46 pp/yr** CAGR underperformance vs. BTC spot (**-4.65 pp/yr** worse than `IBIT`), propelling `IBIT` to **58.0%** of composite 2026 ETF volume (`$2,166.8M/day`) while 150-bps `GBTC` fell to **4.0%**.
5. **Weekend DVOL Compression:** Deribit BTC `DVOL` declined from **69.93** pre-ETF to **49.30** post-ETF, with weekend volatility ramps nearly halving (`+0.843` to `+0.470` DVOL pts/day) and reverting at Monday open (`-0.293` pts/day).

## Repository Structure

```
├── data/
│   ├── raw/          # Yahoo daily/15m ETF + macro, Binance 15m/1h/1d spot, Deribit DVOL
│   ├── processed/    # Synchronized daily panel & intraday clock profiles
│   └── tables/       # Econometric CSV outputs (Tables 1A, 2, 3, 4)
├── paper/
│   ├── PAPER.md      # Full working paper manuscript
│   ├── PAPER.pdf     # Typeset Tectonic PDF
│   ├── figures/      # 4 publication-grade 300-DPI PNG figures
│   └── arxiv/        # Self-contained LaTeX + .tar.gz bundle
├── scripts/
│   ├── 01_fetch_all_data.py
│   ├── 02_econometrics.py
│   └── 03_make_figures.py
├── tests/
│   └── test_etf_microstructure.py
└── run_all.py
```

## Quickstart

```bash
pip install -r requirements.txt
python run_all.py
pytest -v
```
