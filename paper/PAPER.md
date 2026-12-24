# Wall Street Hours in a 24/7 Market: Spot Crypto ETFs, Closing-Auction Clustering, and Weekend Price Discovery

**Dr. Tsz Leung Lam**
Independent Researcher, Hong Kong
Email: `jlam000@users.noreply.github.com` | Code & Data: `https://github.com/jlam000/spot-crypto-etf-microstructure`
**JEL Classification:** G12, G14, G15
**Keywords:** Spot Bitcoin ETFs, Spot Ether ETFs, Difference-in-Differences, Closing Auction, Hasbrouck Information Share, Authorized Participant Arbitrage, Futures Roll Drag, DVOL
Date: December 2026

---

## Abstract

We investigate the collision between discrete U.S. equity trading hours (Monday–Friday, 09:30–16:00 ET) and continuous 24/7 cryptocurrency markets across **50,397** hourly Binance spot bars each for Bitcoin and Ether (`2021-03` through `2026-12`), **18,504** synchronized 5-minute U.S. ETF bars, **12,398** daily ETF/benchmark rows (`IBIT`, `FBTC`, `GBTC`, `BITO`, `ETHA`, `ETHE`, `BTC=F`, `ETH=F`, `^GSPC`, `^VIX`), and **4,198** daily Deribit `DVOL` records. Exploiting the **6.4-month staggered SEC launch gap** between Spot Bitcoin ETFs (January 11, 2024) and Spot Ether ETFs (July 23, 2024) in a Two-Way Fixed Effects Difference-in-Differences design, spot ETF introduction causally shifted **+2.748 percentage points** of weekly volume ($t = 5.94, p < 0.0001$) and **+5.697 pp** of return variance ($t = 5.63$) into Wall Street cash hours—robust to excluding November 2022 (`+2.940 pp, t = 6.34`) and passing a pre-ETF 2023 placebo test ($t = 1.58, p = 0.115$). Comparing 15-minute intraday curves across physical vs. non-physical instruments isolates the Authorized Participant (AP) creation-redemption mechanism: `IBIT` (`2.29x` midday volume at `15:45 ET`), `ETHA` (`2.24x`), and `FBTC` (`1.76x`) cluster sharply in the closing auction, whereas futures-backed `BITO` (`0.66x`) and 24/7 spot BTC/ETH (`0.96x–0.99x`) show zero closing spike. At 5-minute resolution (`3,110` contiguous bars), `IBIT` and Binance BTC co-move at $\rho = 0.9953$ (`5.20 bps` band SD, `47.43% / 52.57%` Hasbrouck Information Share), while `IBIT` Granger-leads `BITO` ($F = 4.05, p = 0.0070$) and Binance ETH leads `ETHA` ($F = 3.37, p = 0.0177$). Across dark hours, `IBIT` ($\beta = 1.0621, R^2 = 0.820$) and `ETHA` ($\beta = 1.0771, R^2 = 0.759$) absorb overnight/weekend spot returns smoothly, while an out-of-sample contrarian AP strategy fading lagged `IBIT` cash residuals confirms arbitrage-band efficiency unconditionally (`-2.91 bps` net) yet earns monotonic positive returns once dislocations exceed **25–75 bps** (`+10.88 bps` net after `8 bps` cost, Sharpe `+0.78` above `50 bps`). Finally, dividend-reinvested `BITO` suffered **-5.46 pp/yr** futures roll drag vs. spot (`-4.65 pp/yr` vs. `IBIT`), consolidating flow into low-fee leaders (`IBIT` `58.0%`; `ETHA` `90.9%`), while `DVOL` dropped (`69.93 -> 49.30` BTC; `79.32 -> 65.00` ETH) and turned Monday implied volatility changes sharply negative (`-0.293` BTC; `-0.920` ETH pts/day).

---

## 1. Introduction

Traditional equity exchanges batch order flow into discrete cash sessions (09:30–16:00 ET) anchored by opening and closing auctions, whereas cryptocurrency spot and offshore derivatives trade continuously across all 168 hours of the week. The January 11, 2024 launch of physical U.S. Spot Bitcoin ETFs (`IBIT`, `FBTC`, converted `GBTC`), followed 194 days later by Spot Ether ETFs on July 23, 2024 (`ETHA`, converted `ETHE`), integrated regulated institutional wrappers directly into a 24/7 digital underlying asset.

Because Bitcoin and Ether spot markets operate side-by-side through identical macro regimes while receiving SEC spot-ETF treatment on staggered dates, this dual launch solves the core identification problem confronting single-asset ETF event studies. We pair that causal **BTC-vs-ETH staggered Difference-in-Differences** architecture with multi-venue **5-minute VECM price discovery**, **mechanism placebos** comparing physical ETFs against cash-settled futures (`BITO`) and 24/7 spot venues, **dividend-reinvested futures roll attribution**, and an **out-of-sample Authorized Participant (AP) basis arbitrage backtest**.

---

## 2. Analytical Mechanism & Testable Hypotheses

Consider an ETF backed by a 24/7 risky asset whose fundamental log price evolves continuously across U.S. cash hours ($\mathcal{C}$, $35$ hrs/week) and dark hours ($\mathcal{D}$, $133$ hrs/week) as $P_t$. Let APs face convex overnight inventory holding cost $\frac{1}{2}\gamma \sigma^2_{\mathcal{D}}$ when holding unhedged basket mismatches over night/weekend closures, plus creation/redemption execution wedge $\tau_{\text{AP}} > 0$ at daily NYSE/Nasdaq Net Asset Value (NAV) fixing. Optimizing daily basket creation at the 16:00 ET NAV bell implies four sharp predictions:

1. **Closing-Auction Concentration vs. Non-Physical Placebos (H1):** To avoid carrying unhedged ETF-vs-spot balance-sheet risk across the dark window $\mathcal{D}$, APs concentrate creation/redemption hedging at `15:45–16:00 ET`. Therefore, physical NAV-redeemed wrappers (`IBIT`, `FBTC`, `ETHA`) must display an acute `15:45 ET` volume spike ($V_{15:45} / V_{12:00} \gg 1$), whereas cash-settled CME futures ETFs (`BITO`) and continuous 24/7 crypto spot exchanges exhibit no closing-auction surge ($V_{15:45} / V_{12:00} \le 1$).
2. **Staggered Causal Concentration (H2):** Treated spot ETFs channel traditional institutional rebalancing into $\mathcal{C}$, lifting BTC's U.S.-cash volume and variance share *relative to untreated ETH* specifically during `[2024-01-11 .. 2024-07-22]`, before ETH converges post `2024-07-23`.
3. **Intraday Coupling & Threshold-Bounded Overnight Reversion (H3):** During $\mathcal{C}$, ETFs and 24/7 spot share continuous 5-minute arbitrage locking spreads within $\pm\tau_{\text{AP}}$. At the next 09:30 ET open, dark-window spot returns pass through into ETF opening gaps one-for-one without a systematic Monday premium, while end-of-day basis deviations $b_{t-1}$ mean-revert partially ($\delta \in (-1, 0)$) so that AP arbitrage yields positive net profits *only* when $|b_{t-1}|$ clears round-trip hedging costs.
4. **Structural Fee/Roll Consolidation & Weekend Implied-Vol Compression (H4):** Dividend-reinvested futures ETFs suffer persistent CME contango drag ($c_{\text{roll}} + f_{\text{BITO}} > f_{\text{IBIT}}$), driving volume into the lowest-fee physical trust (`IBIT`, `ETHA`), while Monday ETF liquidity dampens weekend implied-volatility hoarding (`DVOL`).

---

## 3. Data & Empirical Design

Via `scripts/01_fetch_all_data.py`, we assemble a five-part dataset through December 2026:
1. **Continuous 24/7 Hourly Spot Panel (`2021-03-24 .. 2026-12-23`):** **50,397** hourly bars each for Binance `BTCUSDT` and `ETHUSDT`, matching the complete history of Deribit options implied volatility.
2. **Daily ETF & Macro Panel (`yahoo_etf_daily.csv`, 12,398 rows):** Both unadjusted OHLCV and dividend/split-adjusted `Adj. Close` total returns for `IBIT`, `FBTC`, `GBTC`, `BITO` (740 common equity days `2024-01-11 .. 2026-12-21`), `ETHA`, `ETHE` (608 days `2024-07-23 .. 2026-12-21`), CME `BTC=F`/`ETH=F`, `^GSPC`, and `^VIX`.
3. **High-Frequency Synchronized 5-Minute & 15-Minute Intraday Bars:** **18,504** `5m` and **6,176** `15m` Yahoo bars across `IBIT`, `FBTC`, `ETHA`, and `BITO` matched timestamp-for-timestamp against **17,856** `5m` and **5,952** `15m` Binance `BTCUSDT` and `ETHUSDT` spot bars (`2026-10-22 .. 2026-12-23`).
4. **Options Implied Volatility (`deribit_dvol_daily.csv`, 4,198 rows):** Daily `BTC` and `ETH` `DVOL` indices (`2021-03-24 .. 2026-12-22`).

---

## 4. Empirical Results

### 4.1 24/7 Clock Concentration & Physical Closing-Auction Mechanism Tests (H1)

Table 1A compares 24/7 volume and squared-return variance concentration across the 168-hour week over the full **50,397-hour** sample per asset. U.S. equity cash hours (`09:00–15:59 ET`, 20.8% of the week) increased from **30.19%** to **34.35%** of global BTC volume (**+4.16 pp**) and from **31.61%** to **39.69%** of BTC return variance (**+8.08 pp**). Ethereum shows the exact parallel post-July 2024 shift: U.S. cash volume share rose **+3.70 pp** (`28.96% -> 32.66%`) and variance share jumped **+6.25 pp** (`29.46% -> 35.71%`).

| Asset | Era | Weekly Window | Hours | Vol Share (%) | Var Share (%) | Mean Vol (\$M/hr) | Abs Ret (bps) |
|---|---|---|---:|---:|---:|---:|---:|
| BTC | Post-ETF (2024–2026) | U.S. Equity Cash (09:00–15:59 ET) | 5,383 | **34.35** | **39.69** | **132.6** | **49.28** |
| BTC | Post-ETF (2024–2026) | Weekday Overnight (16:00–08:59 ET) | 13,077 | 47.09 | 42.51 | 74.8 | 31.28 |
| BTC | Post-ETF (2024–2026) | Weekend Dark Market (Sat–Sun) | 7,392 | 18.56 | 17.80 | 52.1 | 24.47 |
| BTC | Pre-ETF (2021–2024) | U.S. Equity Cash (09:00–15:59 ET) | 5,116 | 30.19 | 31.61 | 175.8 | 53.07 |
| ETH | Post-ETF (2024–2026) | U.S. Equity Cash (09:00–15:59 ET) | 4,417 | **32.66** | **35.71** | **81.3** | **64.08** |
| ETH | Pre-ETF (2021–2024) | U.S. Equity Cash (09:00–15:59 ET) | 6,082 | 28.96 | 29.46 | 75.2 | 64.41 |

*Full 50,397-hour per-asset distribution of global Binance spot dollar volume and squared returns (2021-03-24 to 2026-12-23).*

Table 1B provides a sharp **mechanism placebo test** at 15-minute intraday granularity across **44–58** equity sessions. All three physical spot trusts exhibit massive closing-auction surges at `15:45 ET`: **`IBIT` `2.29x` midday** (**\$112.80M** vs. **\$49.28M**), **`ETHA` `2.24x` midday** (**\$34.98M** vs. **\$15.61M**), and **`FBTC` `1.76x` midday**. Conversely, cash-settled futures ETF `BITO`—trading on the exact same NYSE Arca tape—displays a **`0.66x`** ratio (declining monotonically into the close), while continuous Binance BTC (`0.96x`) and ETH (`0.99x`) remain completely flat at `15:45 ET` after spiking synchronously at the `09:30 ET` Wall Street open.

| Instrument | Type / Mechanism | Days | 09:30 Open (\$M) | 12:00 Midday (\$M) | 15:45 Close (\$M) | Close / Midday Ratio | Open+Close Share (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `IBIT` | Physical Spot BTC ETF | 58 | **414.66** | 49.28 | **112.80** | **2.29x** | **26.73** |
| `ETHA` | Physical Spot ETH ETF | 58 | **87.44** | 15.61 | **34.98** | **2.24x** | **23.62** |
| `FBTC` | Physical Spot BTC ETF | 58 | 37.58 | 8.55 | 15.03 | **1.76x** | 18.42 |
| `BITO` | CME Futures ETF (Placebo) | 58 | 46.04 | 36.62 | 24.10 | **0.66x** | 7.59 |
| `BTCUSDT` | 24/7 Spot Exchange (Placebo) | 44 | **42.72** | 18.37 | 17.57 | **0.96x** | 10.86 |
| `ETHUSDT` | 24/7 Spot Exchange (Placebo) | 44 | **16.49** | 7.88 | 7.79 | **0.99x** | 10.46 |

*15-minute cash-session intraday concentration: Physical NAV-creation ETFs (`IBIT`, `ETHA`, `FBTC`) vs. CME futures (`BITO`) and 24/7 spot exchanges.*

![Diurnal Bell and Session Concentration](figures/fig1_diurnal_bell_and_close_auction.png)

### 4.2 Causal Identification: Staggered BTC vs. ETH Difference-in-Differences (H2)

To isolate the causal ETF treatment from global crypto cycles, we estimate a Two-Way Fixed Effects (TWFE) Difference-in-Differences specification with **asset fixed effects** and **date fixed effects** ($\gamma_t$), exploiting the January 11 vs. July 23, 2024 approval gap:

$$(y_{\text{BTC}, t} - y_{\text{ETH}, t}) = \alpha_{\Delta} + \beta_{\text{DiD}} \left(\text{Treated}_{\text{BTC}, t} - \text{Treated}_{\text{ETH}, t}\right) + u_t$$

with 5-lag Newey–West HAC standard errors. By construction, $\gamma_t$ cancels every common daily macro shock, and $\text{Treated}_{\text{BTC}, t} - \text{Treated}_{\text{ETH}, t} = 1$ exclusively across `[2024-01-11 .. 2024-07-22]`.

| Sample Window | Dependent Variable ($y_{\text{BTC}} - y_{\text{ETH}}$) | DiD Coef ($\beta_{\text{DiD}}$) | HAC SE | t-Stat | p-Value | Equity / Cal Days |
|---|---|---:|---:|---:|---:|---:|
| Clean 2x2 Staggered (2021-03 to 2024-07-22) | U.S. Cash Volume Share (pp) | **+2.748** | 0.463 | **5.94** | 0.0000 | 869 |
| Clean 2x2 Staggered (2021-03 to 2024-07-22) | U.S. Cash Variance Share (pp) | **+5.697** | 1.012 | **5.63** | 0.0000 | 869 |
| Clean 2x2 Staggered (2021-03 to 2024-07-22) | Deribit DVOL Spread (pts) | **+5.273** | 1.214 | **4.34** | 0.0000 | 1,215 |
| Full Sample TWFE (2021-03 to 2026-12-22) | U.S. Cash Volume Share (pp) | **+2.942** | 0.463 | **6.36** | 0.0000 | 1,500 |
| Full Sample TWFE (2021-03 to 2026-12-22) | U.S. Cash Variance Share (pp) | **+4.694** | 0.973 | **4.83** | 0.0000 | 1,500 |
| Robustness: Excluding Nov 2022 FTX Crisis | U.S. Cash Volume Share (pp) | **+2.940** | 0.464 | **6.34** | 0.0000 | 1,478 |
| Placebo: False Break 2023-01-11 Pre-ETF | U.S. Cash Volume Share (pp) | +0.621 | 0.394 | 1.58 | 0.1150 | 731 |

*Staggered Difference-in-Differences (asset + date fixed effects, 5-lag HAC SEs) with Nov 2022 FTX exclusion and 2023 pre-ETF placebo validation.*

In both the canonical pre-ETH 2×2 window (**+2.748 pp**, $t = 5.94$) and full TWFE sample (**+2.942 pp**, $t = 6.36$), Bitcoin's Wall Street cash-hour share jumped significantly ahead of untreated Ethereum immediately upon January 11, 2024, and variance shifted **+5.697 pp** ($t = 5.63$). Excluding the November 2022 FTX crisis leaves the coefficient unchanged (**+2.940 pp**, $t = 6.34$), while a false placebo break on January 11, 2023 produces no statistically significant jump ($t = 1.58, p = 0.1150$).

![Staggered Diff-in-Diff and OOS AP Payoffs](figures/fig5_staggered_did_and_ap_arb.png)

### 4.3 Fee Consolidation, CME Roll Drag, and Dual-Asset Liquidity Equilibrium (H4)

Table 2 compares dividend-reinvested (`Adj. Close`) total returns and market shares across both Bitcoin ETFs (`2024-01-11 .. 2026-12-21`, Binance BTC Spot `-0.95%` CAGR) and Ether ETFs (`2024-07-23 .. 2026-12-21`).

| ETF Product | Fee (bps) | Mean Vol (\$M/d) | 2024 Share (%) | 2026 Share (%) | Cum. Total Ret (%) | Total Ret CAGR (%) | Gap vs. Spot (pp/yr) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC: BlackRock (`IBIT`) | 25 | **2,166.8** | 53.7 | **58.0** | -5.11 | -1.77 | -0.81 |
| BTC: Fidelity (`FBTC`) | 25 | 373.7 | 16.8 | 8.1 | -5.04 | **-1.74** | **-0.79** |
| BTC: Grayscale (`GBTC`) | 150 | 285.5 | 17.3 | 4.0 | -6.41 | -2.23 | -1.27 |
| BTC: ProShares Futures (`BITO`) | 95 | 561.1 | 12.2 | 29.8 | **-17.74** | **-6.42** | **-5.46** |
| ETH: BlackRock (`ETHA`) | 25 | **598.7** | 48.0 | **90.9** | -57.80 | -30.07 | **-0.35** |
| ETH: Grayscale (`ETHE`) | 250 | 107.8 | 52.0 | 9.1 | -59.28 | -31.10 | -1.38 |

*Dividend-reinvested total return tracking (`Adj. Close`) and market-share consolidation across U.S. Bitcoin and Ether ETFs.*

Winner-take-most consolidation holds identically across both assets: `IBIT` captured **58.0%** of 2026 BTC ETF volume (`~78%` by Q4 2026) and `ETHA` captured **90.9%** of 2026 ETH ETF volume (at just **-0.35 pp/yr** tracking lag vs. `ETH` spot), while 150–250 bps legacy Grayscale trusts fell to single-digit shares (`4.0%` `GBTC`, `9.1%` `ETHE`). Even with 100% cash distribution reinvestment via `Adj. Close`, CME futures-backed `BITO` suffered **-5.46 pp/yr** CAGR drag vs. BTC spot (**-4.65 pp/yr** worse than `IBIT`), reflecting persistent contango roll tax; `BITO`'s elevated 2026 mean volume share (`29.8%`) stemmed from a transient mid-July 2026 options-expiry churn surge peaking at **\$5,559M/day** (`2026-07-17`) before decaying back below `10%` in Q4 2026.

![ETF Share Migration and Total Return Drag](figures/fig2_etf_share_migration_and_drag.png)

### 4.4 High-Frequency 5-Minute VECM, Hasbrouck Information Share, and Lead–Lag Causality

Table 3 evaluates intraday cash-hour price discovery across **3,104–3,110** contiguous within-session 5-minute steps using a backward 1-day (78-bar) demeaned spread $z_{t-1}$ to neutralize slow management-fee and dividend accrual.

| Venue Pair (5-Min Contiguous Bars) | Bars | 5m Ret Corr | Spread SD (bps) | Half-Life (min) | $\alpha_A$ ($t$) | $\alpha_B$ ($t$) | Hasbrouck IS Mid (A / B %) | Granger $B \to A$ ($p$) | Granger $A \to B$ ($p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `IBIT` vs. Binance `BTC` | 3,110 | **0.9953** | 5.20 | 35.3 | -0.156 (-1.42) | -0.121 (-1.12) | 47.43 / **52.57** | 2.10 (0.0988) | 1.17 (0.3215) |
| `ETHA` vs. Binance `ETH` | 3,110 | **0.9894** | 5.11 | 11.0 | **-0.231 (-2.03)** | -0.155 (-1.38) | 46.75 / **53.25** | **3.37 (0.0177)** | 0.57 (0.6354) |
| `IBIT` vs. `FBTC` | 3,104 | 0.9927 | **2.61** | **3.9** | +0.247 (0.94) | **+0.532 (2.03)** | **51.24** / 48.76 | 1.79 (0.1460) | 0.68 (0.5655) |
| `IBIT` vs. `BITO` | 3,104 | 0.9780 | 5.38 | 5.8 | -0.002 (-0.02) | +0.186 (1.76) | **51.39** / 48.61 | 1.86 (0.1338) | **4.05 (0.0070)** |

*Within-session 5-minute VECM estimates (`k=3` lags), Hasbrouck Information Share midpoints, spread half-lives, and Granger causality Wald tests.*

Three sharp hierarchy results emerge: (1) `IBIT` and Binance BTC spot share 5-minute discovery nearly evenly (`47.4% / 52.6%` Hasbrouck midpoint, $\rho = 0.9953$, `5.20 bps` spread SD); (2) on Ether, deep offshore Binance spot strictly Granger-causes `ETHA` ($F = 3.37, p = 0.0177$), forcing `ETHA` to error-correct ($\alpha_A = -0.231, t = -2.03$); and (3) across regulated U.S. wrappers, physical `IBIT` unambiguously Granger-leads futures-based `BITO` ($F = 4.05, p = 0.0070$).

### 4.5 Dark-Window Pass-Through & Causal OOS AP Arbitrage Economics (H3)

Table 4A establishes daily open-gap pass-through and overnight AP arbitrage across `IBIT` ($N = 738$) and `ETHA` ($N = 606$), together with the strict out-of-sample AP mean-reversion trading test in Table 4B.

| Specification / Strategy Hurdle | Variable / Sample | Coef / Gross (bps) | SE / Net (8bp Cost) | t-Stat | p-Val / Sharpe | N / R2 |
|---|---|---:|---:|---:|---:|---:|
| H2a: IBIT Open Gap (%) | `btc_dark_pct` | **1.0621** | 0.0330 | **32.20** | 0.0000 | 738 (`R2=0.820`) |
| H2a: IBIT Open Gap (%) | `is_monday` | 0.0525 | 0.1847 | 0.28 | 0.7761 | 738 (`R2=0.820`) |
| H2b: IBIT Gap Residual (%) | `ibit_prem_lag` | **-0.2229** | 0.0944 | **-2.36** | **0.0182** | 737 (`R2=0.007`) |
| H2c: IBIT Cash Return (%) | `btc_cash_pct` | **0.9929** | 0.0078 | **126.63** | 0.0000 | 737 (`R2=0.964`) |
| H2d: ETHA Open Gap (%) | `eth_dark_pct` | **1.0771** | 0.0607 | **17.73** | 0.0000 | 606 (`R2=0.759`) |
| OOS AP Arb (`>=0 bps` All Days) | Next Open Contrarian | +5.09 bps | -2.91 bps Net | -0.76 | -0.44 Sharpe | 737 (54.0% win) |
| OOS AP Arb (`>=25 bps` Lag Dev) | Next Open Contrarian | +12.54 bps | **+4.54 bps** Net | +0.69 | +0.40 Sharpe | 334 (57.8% win) |
| OOS AP Arb (`>=50 bps` Lag Dev) | Next Open Contrarian | +18.88 bps | **+10.88 bps** Net | +1.33 | **+0.78 Sharpe** | 116 (58.6% win) |
| OOS AP Arb (`>=75 bps` Lag Dev) | Next Open Contrarian | **+21.54 bps** | **+13.54 bps** Net | +1.09 | +0.64 Sharpe | 43 (53.5% win) |

*Daily dark-window price discovery regressions (HC3 SEs) and causal out-of-sample AP arbitrage payoffs gross and net of an 8 bps institutional round-trip cost.*

Both `IBIT` ($\beta = 1.0621$) and `ETHA` ($\beta = 1.0771$) price overnight/weekend dark returns seamlessly without a Monday premium ($p > 0.77$). Economically, unconditionally fading `IBIT` cash-hour residuals earns `+5.09 bps` gross (`-2.91 bps` net of `8 bps` spread/hedge cost), confirming that typical basis noise remains tightly bounded inside the AP no-arbitrage corridor; once dislocations exceed `25–75 bps`, however, gross payoffs climb monotonically (`+12.54 -> +18.88 -> +21.54 bps`), generating `+10.88 bps` net (`+0.78` annualized Sharpe) above `50 bps`.

![Weekend Gap Pass-Through and AP Arbitrage](figures/fig3_weekend_gap_passthrough.png)

### 4.6 Macro Integration & Weekend Volatility Moderation (H4)

Table 5 reports pre- vs. post-ETF equity-market correlations and Deribit `DVOL` weekday/weekend dynamics across both BTC and ETH.

| Asset | Regime | Equity Days | Corr(S&P 500) | Corr(dVIX) | Mean DVOL | Weekend Mean dDVOL | Monday Mean dDVOL |
|---|---|---:|---:|---:|---:|---:|---:|
| BTC | Pre-ETF (2021-03..2024-01) | 704 | 0.3842 | -0.3461 | 69.93 | **+0.843** | +0.019 |
| BTC | Post-ETF (2024-01..2026-12) | 739 | **0.4035** | **-0.3718** | **49.30** | **+0.470** | **-0.293** |
| ETH | Pre-ETF (2021-03..2024-07) | 836 | 0.3607 | -0.3273 | 79.32 | +0.651 | +0.424 |
| ETH | Post-ETF (2024-07..2026-12) | 607 | **0.4837** | **-0.4528** | **65.00** | +0.676 | **-0.920** |

*Pre- vs. Post-ETF equity/VIX correlations and Deribit `DVOL` weekend/Monday implied-volatility shifts across Bitcoin and Ether.*

Equity integration deepened across both assets (`BTC` `0.384 -> 0.404`; `ETH` `0.361 -> 0.484`) alongside strong S&P 500 ($\beta = 1.1064, t = 6.40$) and inverse VIX ($\beta = -0.2322, t = -2.40$) loadings, while CME `BTC=F` basis averages `+0.5449%` ($t = 3.36$) and compresses under VIX stress ($\beta = -0.0170, t = -1.96$). Baseline implied volatility collapsed (`69.9 -> 49.3` BTC; `79.3 -> 65.0` ETH), BTC's weekend `DVOL` drift attenuated (`wknd_x_post` $= -0.5591, t = -1.84, p = 0.0661$), and post-ETF Mondays now exhibit sharp volatility crushes (`-0.293` BTC; `-0.920` ETH pts/day) as institutional open-bell liquidity restores dealer gamma supply.

![Macro Correlation and Weekend DVOL Dynamics](figures/fig4_macro_beta_and_weekend_dvol.png)

### 4.7 Disentangling the Listed ETF Options Shock: `IBIT` (Nov 19, 2024) vs. `ETHA` (Apr 9, 2025)

A sharp identification question links our diurnal and volatility results: did the volatility compression documented in Section 4.6 originate from Spot ETF creation/redemption alone, or from **OCC-cleared listed ETF options**? Nasdaq launched `IBIT` options on **November 19, 2024**, whereas SEC approval for `ETHA` options did not arrive until **April 9, 2025**—creating a clean 141-day staggered natural experiment (`2024-07-23` to `2025-04-08`, $N = 260$ days) during which **both** `BTC` and `ETH` traded via Spot ETFs while **only** `BTC` had U.S.-listed ETF options.

| Window / Identification (`BTC - ETH`, HAC-10 SEs) | Outcome | $N$ | `BTC` Pre | `BTC` Post | `ETH` Pre | `ETH` Post | DiD Coef | SE | $t$-stat | $p$-val |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean `IBIT`-Only (`2024-07..2025-04`)** | **Implied Vol (`DVOL`, pts)** | 260 | 55.65 | 56.35 | 64.00 | 70.26 | **-5.550** | 1.030 | **-5.39** | **0.00000** |
| Both Options vs. Pre (`2025-04..2026-12`) | Implied Vol (`DVOL`, pts) | 743 | 55.65 | **43.87** | 64.00 | 64.01 | **-11.785** | 1.189 | **-9.91** | **0.00000** |
| **Clean `IBIT`-Only (`2024-07..2025-04`)** | **30d Realized Vol (`RV30`, %)** | 260 | 50.37 | 50.77 | 63.09 | 74.39 | **-10.897** | 1.793 | **-6.08** | **0.00000** |
| Both Options vs. Pre (`2025-04..2026-12`) | 30d Realized Vol (`RV30`, %) | 743 | 50.37 | **41.06** | 63.09 | 64.47 | **-10.689** | 2.107 | **-5.07** | **0.00000** |
| Pre-Options Placebo (`2024-09-20` cut) | 30d Realized Vol (`RV30`, %) | 119 | — | — | — | — | +1.903 | 1.652 | +1.15 | 0.24928 |
| **Clean `IBIT`-Only (`2024-07..2025-04`)** | **VRP (`DVOL - RV30`, pts)** | 260 | 5.28 | **5.58** | 0.91 | -4.13 | **+5.348** | 1.396 | **+3.83** | **0.00013** |
| Both Options vs. Pre (`2025-04..2026-12`) | VRP (`DVOL - RV30`, pts) | 743 | 5.28 | 2.81 | 0.91 | -0.46 | -1.096 | 1.473 | -0.74 | 0.45694 |
| Pre-Options Placebo (`2024-09-20` cut) | VRP (`DVOL - RV30`, pts) | 119 | — | — | — | — | +1.107 | 1.165 | +0.95 | 0.34173 |
| Clean `IBIT`-Only (`2024-07..2025-04`) | U.S. Cash Volume Share (%) | 186 | 44.73 | 44.85 | 41.52 | 40.94 | +0.703 | 0.848 | +0.83 | 0.40713 |
| Clean `IBIT`-Only (`2024-07..2025-04`) | U.S. Cash Variance Share (%) | 186 | 52.65 | 48.98 | 48.06 | 41.38 | +3.010 | 2.442 | +1.23 | 0.21769 |

Table 7 and Figure 6 cleanly separate the two institutional channels:
1. **Volatility-Dampening Channel of Listed ETF Options:** Immediately upon `IBIT` options launch, `BTC` 30-day realized volatility fell **`-10.90 pp` relative to unoptioned `ETH` ($t = -6.08$, pre-options placebo $p = 0.249$)** and `BTC DVOL` compressed **`-5.55 pts` ($t = -5.39$)**. Because dealer gamma hedging suppressed realized volatility twice as fast as implied volatility, `BTC` VRP initially widened `+5.35 pts` ($t = +3.83$, placebo $p = 0.342$) before `BTC DVOL` compressed further to `43.87 pts` (`-11.79 pts` vs. `ETH`, $t = -9.91$) in 2025–2026, normalizing the relative VRP spread ($-1.10$ pts, $p = 0.457$).
2. **Diurnal-Clock Channel Belongs to Spot ETFs:** Conditional on both assets already having Spot ETFs, `IBIT` options added an insignificant `+0.70 pp` ($t = 0.83$) to U.S. cash-hour volume share—confirming that the `+2.75 pp` to `+2.94 pp` Wall Street clock shift in Section 4.1 was driven by physical Spot ETF AP creation/redemption rather than option listing.

![IBIT Options Launch Staggered Diff-in-Diff](figures/fig6_ibit_options_launch_did.png)

---

## 5. Conclusion

Using staggered Difference-in-Differences around Bitcoin vs. Ether ETF approvals, 5-minute VECM price discovery, mechanism placebos, out-of-sample AP arbitrage backtests, and the November 19, 2024 `IBIT` options launch natural experiment, we demonstrate that Wall Street wrappers causally anchored 24/7 digital asset discovery into U.S. cash hours (`+2.75 to +2.94 pp`, $t = 5.94–6.36$) and created sharp physical creation-redemption auctions (`IBIT` `2.29x`, `ETHA` `2.24x` vs. futures placebo `BITO` `0.66x`). Structural CME roll drag (`-5.46 pp/yr`) consolidated assets into 25-bps physical leaders (`IBIT` `58.0%`, `ETHA` `90.9%`), cross-clock parity holds within tight `~5.2 bps` 5-minute bounds ($\rho = 0.995$), and OCC-listed `IBIT` options operated specifically through the volatility channel—compressing `BTC` realized volatility by `-10.90 pp` ($t = -6.08$) and `DVOL` by `-5.55 pts` ($t = -5.39$, deepening to `-11.79 pts` through 2026) relative to `ETH` while leaving the Spot ETF diurnal shift intact.

---

## References

1. Ben-David, I., Franzoni, F., & Moussawi, R. (2018). Do ETFs increase volatility? *Journal of Finance*, 73(6), 2471–2535.
2. Callaway, B., & Sant'Anna, P. H. (2021). Difference-in-differences with multiple time periods. *Journal of Econometrics*, 225(2), 200–230.
3. Gonzalo, J., & Granger, C. (1995). Estimation of common long-memory components in cointegrated systems. *Journal of Business & Economic Statistics*, 13(1), 27–35.
4. Hasbrouck, J. (1995). One security, many markets: Determining the contributions to price discovery. *Journal of Finance*, 50(4), 1175–1199.
5. Makarov, I., & Schoar, A. (2020). Trading and arbitrage in cryptocurrency markets. *Journal of Financial Economics*, 135(2), 293–319.
