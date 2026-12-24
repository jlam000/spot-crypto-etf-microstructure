# Spot Crypto ETFs & 24/7 Microstructure

[![CI Tests](https://github.com/jlam000/spot-crypto-etf-microstructure/actions/workflows/ci.yml/badge.svg)](https://github.com/jlam000/spot-crypto-etf-microstructure/actions/workflows/ci.yml)

**Wall Street Hours in a 24/7 Market: Spot Crypto ETFs, Closing-Auction Clustering, and Weekend Price Discovery**

* **Author:** Dr. Tsz Leung Lam (Independent Researcher, Hong Kong)
* **Paper:** [`paper/PAPER.md`](paper/PAPER.md) | [`paper/PAPER.pdf`](paper/PAPER.pdf) | [`arXiv Source (.tar.gz)`](paper/arxiv/arxiv_submission.tar.gz)
* **Sample:** `50,397` hourly Binance BTC & ETH spot bars (`2021-03` through `2026-12`), `18,504` `5m` and `6,176` `15m` ETF bars (`IBIT`, `FBTC`, `ETHA`, `BITO`) vs. `17,856` `5m` Binance BTC/ETH bars, `12,398` daily ETF/macro observations (`GBTC`, `ETHE`, `BTC=F`, `ETH=F`, `^GSPC`, `^VIX`), and `4,198` daily Deribit `DVOL` records.

## Key Findings

1. **Causal Staggered BTC-vs-ETH Diff-in-Diff (`+2.75 pp` to `+2.94 pp`, *t* = `5.94–6.36`):** Exploiting the 6.4-month gap between Spot BTC ETF (Jan 11, 2024) and Spot ETH ETF (Jul 23, 2024) approvals under asset + date fixed effects confirms Spot ETFs shifted **+2.748 pp** of volume (*p* < `0.0001`) and **+5.697 pp** of variance into U.S. equity cash hours—unchanged when excluding Nov 2022 (`+2.940 pp`, *t* = `6.34`), while a 2023 pre-ETF placebo is insignificant (*p* = `0.115`).
2. **Physical Close-Auction Mechanism vs. Placebos (`2.29x` / `2.24x` vs. `0.66x`):** Physical Spot ETFs (`IBIT` `2.29x`, `ETHA` `2.24x`, `FBTC` `1.76x`) exhibit sharp `15:45 ET` AP creation-redemption spikes, whereas futures-backed `BITO` (`0.66x`) and continuous spot `BTC`/`ETH` (`0.96x–0.99x`) show zero closing-auction cluster.
3. **5-Min VECM & Hasbrouck Information Share (`3,110` contiguous bars):** `IBIT` and Binance BTC co-move at *ρ* = `0.9953` (`5.20 bps` band SD, `47.43% / 52.57%` Hasbrouck IS), `IBIT` strictly Granger-leads `BITO` (*F* = `4.05`, *p* = `0.0070`), and deep Binance ETH spot leads `ETHA` (*F* = `3.37`, *p* = `0.0177`).
4. **Overnight Pass-Through & Causal OOS AP Arbitrage:** Dark-window returns pass into open gaps (`IBIT` *β* = `1.062`, *t* = `32.20`, *R*² = `0.820`; `ETHA` *β* = `1.077`, *t* = `17.73`). Unconditionally fading lagged `IBIT` cash deviations loses `-2.91 bps` net of `8 bps` RT costs, confirming arbitrage-band efficiency, but conditioning on `>= 50 bps` dislocations earns **+18.88 bps** gross / **+10.88 bps** net (`+0.78` Sharpe).
5. **Roll Drag, Winner-Take-Most Consolidation & DVOL Crush:** Dividend-reinvested `BITO` lags BTC spot by **-5.46 pp/yr** (`-4.65 pp/yr` vs. `IBIT`), consolidating volume into 25-bps leaders (`IBIT` `58.0%`; `ETHA` `90.9%`), while `DVOL` dropped (`69.93 -> 49.30` BTC; `79.32 -> 65.00` ETH) and Monday volatility crushes deepened (`-0.293` BTC; `-0.920` ETH pts/day).
6. **Listed `IBIT` Options Launch Staggered DiD (Nov 19, 2024 vs. `ETHA` Apr 9, 2025):** Using `ETH` as a Spot-ETF-matched control (`N = 260d`), Nasdaq's `IBIT` options launch causally compressed `BTC` 30-day realized volatility by **-10.90 pp** (*t* = `-6.08`, placebo *p* = `0.249`) and `DVOL` by **-5.55 pts** (*t* = `-5.39`, deepening to `-11.79 pts`, *t* = `-9.91` through 2026), widening `BTC` VRP `+5.35 pts` (*t* = `+3.83`) before normalizing once `ETHA` options launched, while adding zero incremental cash-hour volume shift (`+0.70 pp`, *t* = `0.83`).

## Repository Structure

```
├── data/
│   ├── raw/          # Yahoo daily/15m/5m ETF+macro, Binance 5m/15m/1h/1d BTC+ETH, Deribit DVOL
│   ├── processed/    # Synchronized daily panel, Staggered DiD panel & intraday profiles
│   └── tables/       # Econometric CSV outputs (Tables 1A, 1B, 1C, 2, 2B, 3, 4, 5, 6)
├── paper/
│   ├── PAPER.md      # Full journal-grade working paper manuscript
│   ├── PAPER.pdf     # Typeset Tectonic PDF
│   ├── figures/      # 5 publication-grade 300-DPI PNG figures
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
