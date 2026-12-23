# Wall Street Hours in a 24/7 Market: Spot Crypto ETFs, Closing-Auction Clustering, and Weekend Price Discovery

**Dr. Tsz Leung Lam**
Independent Researcher, Hong Kong
Email: `jlam000@users.noreply.github.com` | Code & Data: `https://github.com/jlam000/spot-crypto-etf-microstructure`
**JEL Classification:** G12, G14, G15
**Keywords:** Spot Bitcoin ETFs, IBIT, Market Microstructure, Overnight Price Discovery, Closing Auction, Authorized Participant Arbitrage, Futures Roll Drag, DVOL
Date: December 2026

---

## Abstract

We study the structural collision between traditional U.S. equity market hours (Monday–Friday, 09:30–16:00 ET) and continuous 24/7 cryptocurrency trading across 39,267 hourly Binance spot bars, 12,401 daily U.S. ETF/benchmark observations (`IBIT`, `FBTC`, `GBTC`, `BITO`, `ETHA`, `ETHE`, `BTC=F`, `ETH=F`, `^GSPC`, `^VIX`), 6,176 synchronized 15-minute intraday bars, and 2,095 daily Deribit implied volatility (`DVOL`) records through December 2026. First, Spot ETF adoption concentrated 24/7 Bitcoin discovery into the Wall Street clock: the 35 weekly U.S. equity cash hours (20.8% of the week) now generate **34.35%** of global BTC spot volume (up from **31.86%** pre-ETF) and **39.70%** of 24/7 return variance, at **\$132.6M/hr** (**2.55x** weekend hourly liquidity). At 15-minute resolution, `IBIT` exhibits an acute bimodal microstructure—**\$445.94M/15m** at the `09:30 ET` open bell and a **2.32x** Authorized Participant (AP) close-auction surge at `15:45 ET` (**\$117.73M/15m** vs. **\$50.72M/15m** midday)—while 24/7 BTC spot absorbs an opening liquidity wave (**\$43.55M/15m**) without a closing-auction spike. Second, dark-window BTC returns between Friday `16:00 ET` and the next equity open transmit into `IBIT` open gaps with near-unitary pass-through ($\beta = 1.0621, t = 32.20, R^2 = 0.8197$) and zero Monday risk-premium distortion ($t = 0.28$), while lagged intraday `IBIT`-minus-BTC tracking deviations mean-revert by **22.29%** at the next opening bell ($t = -2.36, p = 0.0182$), identifying active cross-clock AP arbitrage. Third, comparing dividend-reinvested total returns (`Adj. Close`) over 2024–2026 reveals that the futures-based `BITO` suffered **-5.46 pp/yr** in total-return drag vs. BTC spot (**-4.65 pp/yr** worse than `IBIT`), driving an institutional liquidity winner-take-most equilibrium (`IBIT` capturing **58.0%** of 2026 ETF volume vs. **4.0%** for 150-bps `GBTC`). Finally, Deribit `DVOL` dropped from **69.93** pre-ETF to **49.30** post-ETF, with weekend volatility drift nearly halving (`+0.843` to `+0.470` DVOL pts/day) and reverting on Mondays (`-0.293` pts/day).

---

## 1. Introduction

Traditional capital markets segregate price discovery into discrete exchange hours accompanied by opening and closing batch auctions, leaving overnight and weekend information to accumulate in latent order books until the opening bell. Cryptocurrency markets never close: Binance spot and offshore perpetual futures trade continuously across all 168 hours of the week. The January 11, 2024 U.S. SEC approval of physical Spot Bitcoin ETFs (`IBIT`, `FBTC`, converted `GBTC`), followed by Spot Ether ETFs on July 23, 2024 (`ETHA`, converted `ETHE`), created a natural microstructure experiment: institutionalizing Trillion-dollar balance-sheet access through regulated NYSE Arca and Nasdaq wrappers that freeze for 17.5 hours every weeknight and 65.5 hours every weekend.

This clock mismatch raises four first-order asset-pricing and microstructure questions:
1. **Diurnal Synchronization & Close-Auction Distortion (H1):** Has ETF creation/redemption shifted 24/7 spot BTC volume and volatility toward U.S. cash-equity hours (`09:00–15:59 ET`), and do `IBIT` open/close auction bursts spill over into underlying 24/7 spot order flow?
2. **Dark-Market Gap Pass-Through & AP Arbitrage (H2):** When BTC moves while NYSE/Nasdaq are shut—particularly across the 65.5-hour weekend dark window—do `IBIT` opening gaps absorb dark returns efficiently, or do Authorized Participants exploit lagged end-of-day basis dislocations at the opening bell?
3. **Physical Spot Wrappers vs. Futures Roll Drag (H3):** Adjusting properly for monthly futures-gain cash distributions (`Adj. Close` total returns), how large is the realized structural cost of rolling CME Bitcoin futures (`BITO`, 95 bps fee) compared with physical spot trusts (`IBIT`/`FBTC`, 25 bps; `GBTC`, 150 bps), and how has trading share reallocated across issuers?
4. **Macro-Equity Integration & Weekend Volatility Compression (H4):** Did spot ETFs alter BTC's beta to the S&P 500 (`^GSPC`) and CBOE Volatility Index (`^VIX`), compress CME futures basis, or damp the historical weekend surge in Deribit implied volatility (`DVOL`)?

We answer all four questions using an end-to-end open empirical pipeline through December 2026. Every dataset, regression script, and compiled figure is publicly reproducible.

---

## 2. Data & Synchronized Clock Construction

We assemble four complementary datasets via `scripts/01_fetch_all_data.py`:
1. **Daily U.S. ETF & Macro Panel (`yahoo_etf_daily.csv`, 12,401 rows):** Both unadjusted OHLCV and dividend/split-adjusted `Adj. Close` total-return series for Spot BTC ETFs (`IBIT`, `FBTC`, `GBTC`), Futures BTC ETF (`BITO`), Spot/Trust ETH ETFs (`ETHA`, `ETHE`), CME front-month futures (`BTC=F`, `ETH=F`), and equity benchmarks (`^GSPC`, `^VIX`), spanning up to six years and yielding a common post-launch Bitcoin ETF panel from **2024-01-11 through 2026-12-21** (**740** U.S. equity trading days).
2. **Synchronized 15-Minute Intraday ETF Bars (`yahoo_etf_15m.csv`, 6,176 rows):** 60-day intraday 15-minute buckets for `IBIT`, `FBTC`, `ETHA`, and `BITO`, capturing **42–43** full equity sessions at `09:30–15:45 ET` slot precision.
3. **24/7 Continuous Spot Crypto Klines (`binance_1h_btc.csv` & `binance_15m_btc.csv`):** **39,267** hourly Binance `BTCUSDT` bars (`2022-07-01` through `2026-12-23`) split into exact Eastern Time (`America/New_York`) pre-ETF and post-ETF regimes, plus **5,952** synchronized 15-minute bars (`2026-10-22` through `2026-12-23`) and daily spot histories from `2021-03-24`.
4. **Options Implied Volatility (`deribit_dvol_daily.csv`, 4,198 rows):** Daily Deribit BTC and ETH `DVOL` closes covering **2,095** daily volatility changes across both pre-ETF and post-ETF regimes.

To decompose Wall Street cash trading from dark-market discovery on every trading day $t$, we align Binance hourly spot closes to Eastern Time boundaries and define:

$$r^{\text{gap}}_{\text{IBIT}, t} = \ln\!\left(\frac{O_{\text{IBIT}, t}}{C_{\text{IBIT}, t-1}}\right), \qquad r^{\text{dark}}_{\text{BTC}, t} = \ln\!\left(\frac{P^{\text{NY open}}_{\text{BTC}, t}}{P^{\text{NY close}}_{\text{BTC}, t-1}}\right)$$

$$r^{\text{cash}}_{\text{IBIT}, t} = \ln\!\left(\frac{C_{\text{IBIT}, t}}{O_{\text{IBIT}, t}}\right), \qquad r^{\text{cash}}_{\text{BTC}, t} = \ln\!\left(\frac{P^{\text{NY close}}_{\text{BTC}, t}}{P^{\text{NY open}}_{\text{BTC}, t}}\right)$$

where the cash-hour basis residual $b_t = 100 \cdot (r^{\text{cash}}_{\text{IBIT}, t} - r^{\text{cash}}_{\text{BTC}, t})$ measures end-of-day ETF dislocation relative to underlying 24/7 spot.

---

## 3. Hypotheses & Econometric Framework

We test four formal hypotheses using heteroskedasticity-consistent (`HC3`) and Newey–West (`HAC`, 5 lags) standard errors:

- **Hypothesis H1 (Diurnal Concentration & Closing-Auction Clustering):** *U.S. spot ETFs shift 24/7 spot BTC volume and variance shares toward U.S. equity cash hours (09:00–15:59 ET) relative to pre-ETF baselines, while generating acute bimodal `IBIT` volume concentration at `09:30 ET` (open) and `15:45 ET` (AP close auction).*
- **Hypothesis H2 (Dark-Window Pass-Through & Overnight AP Arbitrage):** *IBIT opening gaps pass through dark-market BTC returns one-for-one without a systematic Monday premium, while lagged cash-session dislocations $b_{t-1}$ mean-revert at the next `09:30 ET` opening bell:*
  $$r^{\text{gap}}_{\text{IBIT}, t} - r^{\text{dark}}_{\text{BTC}, t} = \alpha + \delta \, b_{t-1} + \varepsilon_t, \qquad H_0: \delta = 0 \text{ vs. } H_1: \delta < 0.$$
- **Hypothesis H3 (Structural Roll Drag & Issuer Consolidation):** *Using dividend-reinvested total returns (`Adj. Close`), futures-backed `BITO` exhibits multi-hundred-basis-point annual CAGR underperformance vs. low-fee physical spot ETFs (`IBIT`, `FBTC`), accelerating volume consolidation into the lowest-spread physical leader.*
- **Hypothesis H4 (Macro Integration & Weekend Volatility Compression):** *Institutional ETF arbitrage deepens S&P 500 / VIX co-movement and compresses the historical Saturday–Sunday implied volatility buildup ($\Delta \text{DVOL}$) observed pre-ETF.*

---

## 4. Empirical Results

### 4.1 24/7 Session Concentration & the 15-Minute Close Auction Bell (H1)

Table 1A documents the redistribution of 24/7 Binance spot BTC activity across three weekly clock windows before and after January 11, 2024. Despite spanning only 35 of the week's 168 hours (**20.8%** of clock time), U.S. equity cash hours (`09:00–15:59 ET`) increased their share of global BTC spot volume by **+2.49 percentage points** from **31.86%** pre-ETF to **34.35%** post-ETF, capturing **39.70%** of 24/7 return variance. Average hourly BTC dollar volume during Wall Street hours reaches **$132.6M/hr**—nearly double weekday overnight hours (**$74.8M/hr**) and **2.55x** weekend dark hours (**$52.1M/hr**).

| Era | Weekly Window | Hours | Vol Share (%) | Var Share (%) | Mean Vol ($M/hr) | Mean Abs Ret (bps) |
|---|---|---:|---:|---:|---:|---:|
| Post-ETF (2024–2026) | U.S. Equity Cash (09:00–15:59 ET) | 5,383 | **34.35** | **39.70** | **132.6** | **49.28** |
| Post-ETF (2024–2026) | Weekday Overnight (16:00–08:59 ET) | 13,072 | 47.09 | 42.50 | 74.8 | 31.28 |
| Post-ETF (2024–2026) | Weekend Dark Market (Sat–Sun) | 7,392 | 18.56 | 17.80 | 52.1 | 24.47 |
| Pre-ETF (2022–2024) | U.S. Equity Cash (09:00–15:59 ET) | 2,792 | 31.86 | 39.18 | 203.8 | 43.71 |
| Pre-ETF (2022–2024) | Weekday Overnight (16:00–08:59 ET) | 6,787 | 48.01 | 47.42 | 126.3 | 29.33 |
| Pre-ETF (2022–2024) | Weekend Dark Market (Sat–Sun) | 3,841 | 20.14 | 13.41 | 93.6 | 21.08 |

*24/7 Binance BTC spot volume and squared-return variance concentration across weekly Wall Street clock windows (`N = 39,267` hourly bars).*

Table 1B zooms in on synchronized 15-minute intraday slots across **42–43** recent equity sessions. `IBIT` exhibits a pronounced U-shaped institutional curve: trading peaks at **\$445.94M/15m** at `09:30 ET` (`257.27 bps` absolute return reflecting overnight/weekend price absorption), compresses to **\$50.72M/15m** at `12:00 ET` midday, and surges **2.32x** to **\$117.73M/15m** during the final `15:45 ET` closing auction window as APs net daily creation/redemption baskets. By contrast, 24/7 Binance BTC spot volume spikes synchronously at `09:30 ET` (**\$43.55M/15m**, `56.47 bps` absolute return) to arbitrage the opening bell, yet remains flat at the U.S. close (**\$18.64M** midday vs. **\$18.22M** at `15:45 ET`).

| NY Time Slot | Matched Days | IBIT Mean Vol ($M/15m) | BTC Spot Mean Vol ($M/15m) | BTC Abs Ret (bps) | IBIT Abs Ret (bps) |
|---|---:|---:|---:|---:|---:|
| `09:30` Open Bell | 43 | **445.94** | **43.55** | **56.47** | **257.27** |
| `09:45` Post-Open | 43 | 140.59 | 36.80 | 39.60 | 39.96 |
| `10:00` Morning | 43 | 107.18 | 36.53 | 45.11 | 46.39 |
| `12:00` Midday Trough | 43 | **50.72** | 18.64 | 25.47 | 25.76 |
| `15:00` Pre-Close | 42 | 60.05 | 18.79 | 23.68 | 24.01 |
| `15:30` Imbalance | 42 | 69.25 | 18.49 | 18.36 | 18.77 |
| `15:45` AP Close Auction | 42 | **117.73** | 18.22 | 19.83 | 19.83 |

*Synchronized 15-minute intraday volume and absolute return bell curve across recent trading sessions.*

![Diurnal Bell and Session Concentration](figures/fig1_diurnal_bell_and_close_auction.png)

### 4.2 ETF Volume Migration, Structural Tracking Error, and Futures Roll Drag (H3)

Table 2 evaluates the 740-day common sample (`2024-01-11` through `2026-12-21`) across the four primary U.S. Bitcoin ETFs, strictly computing cumulative return and CAGR from `Adj. Close` so that `BITO`'s monthly cash distributions are fully reinvested. Over this horizon, Binance BTC spot moved from `$46,339.16` to `$45,047.52` (**-0.95% CAGR**).

| ETF Product | Expense Ratio (bps) | Mean Vol ($M/day) | 2024 Vol Share (%) | 2026 Vol Share (%) | Cum. Total Ret (%) | Total Ret CAGR (%) | Gap vs. BTC Spot (pp/yr) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BlackRock iShares (`IBIT`) | 25 | **2,166.8** | 53.7 | **58.0** | -5.11 | -1.77 | -0.81 |
| Fidelity Wise Origin (`FBTC`) | 25 | 373.7 | 16.8 | 8.1 | -5.04 | **-1.74** | **-0.79** |
| Grayscale Trust (`GBTC`) | 150 | 285.5 | 17.3 | 4.0 | -6.41 | -2.23 | -1.27 |
| ProShares Futures (`BITO`) | 95 | 561.1 | 12.2 | 29.8 | **-17.74** | **-6.42** | **-5.46** |

*Liquidity migration and dividend-reinvested total-return tracking efficiency across U.S. Bitcoin ETFs (2024-01-11 to 2026-12-21; benchmark Binance BTC Spot CAGR = -0.95%).*

Two structural results emerge:
1. **Fee-and-Liquidity Consolidation:** `IBIT` averages **$2,166.8M/day** and expanded its 4-ETF composite volume share from **53.7%** in 2024 to **58.0%** in 2026, whereas 150-bps `GBTC` collapsed from **17.3%** to **4.0%** and trailed spot by **-1.27 pp/yr** (partially cushioned by closure of its early conversion discount). Both 25-bps leaders (`IBIT`, `FBTC`) tracked within **-0.79 to -0.81 pp/yr** of UTC spot close.
2. **CME Futures Roll Drag:** Even after reinvesting 100% of distributions via `Adj. Close`, futures-based `BITO` delivered **-17.74%** cumulative total return (**-6.42% CAGR**)—lagging BTC spot by **-5.46 pp/yr** and physical `IBIT` by **-4.65 pp/yr**. Subtracting `BITO`'s 95 bps expense ratio implies approximately **~3.7–4.5 pp/yr** of pure CME front-month contango roll cost over 2024–2026, demonstrating why buy-and-hold allocators migrated irreversibly to physical trusts while short-horizon tactical desks still utilized `BITO` (**29.8%** of 2026 trading volume).

![ETF Share Migration and Total Return Drag](figures/fig2_etf_share_migration_and_drag.png)

### 4.3 Overnight & Weekend Price Discovery and AP Arbitrage Mean-Reversion (H2)

Table 3 presents HC3 and HAC regressions for opening-gap price discovery (`H2a`–`H2c`), macro-equity integration (`H3a`), implied volatility seasonality (`H3b`), and CME futures basis (`H3c`).

| Regression Specification | Regressor | Coef | Std. Err. | t-Stat | p-Value | N | R-Squared |
|---|---|---:|---:|---:|---:|---:|---:|
| H2a: IBIT Open Gap (%) | Intercept | -0.0041 | 0.0190 | -0.21 | 0.8310 | 738 | **0.8197** |
| H2a: IBIT Open Gap (%) | `btc_dark_pct` | **1.0621** | 0.0330 | **32.20** | 0.0000 | 738 | **0.8197** |
| H2a: IBIT Open Gap (%) | `is_monday` | 0.0525 | 0.1847 | 0.28 | 0.7761 | 738 | **0.8197** |
| H2b: IBIT Gap Residual (%) | Intercept | 0.0103 | 0.0384 | 0.27 | 0.7878 | 737 | 0.0066 |
| H2b: IBIT Gap Residual (%) | `ibit_prem_lag` | **-0.2229** | 0.0944 | **-2.36** | **0.0182** | 737 | 0.0066 |
| H2c: IBIT Cash Return (%) | `btc_cash_pct` | **0.9929** | 0.0078 | **126.63** | 0.0000 | 737 | **0.9638** |
| H2c: IBIT Cash Return (%) | `ibit_prem_lag` | 0.0637 | 0.0437 | 1.46 | 0.1447 | 737 | **0.9638** |
| H3a: BTC Equity-Day Ret (%) | `gspc_pct` (S&P 500) | **1.1041** | 0.1728 | **6.39** | 0.0000 | 1,444 | 0.1576 |
| H3a: BTC Equity-Day Ret (%) | `gspc_x_post` | -0.3012 | 0.2438 | -1.24 | 0.2166 | 1,444 | 0.1576 |
| H3a: BTC Equity-Day Ret (%) | `d_vix` | **-0.2344** | 0.0966 | **-2.43** | **0.0153** | 1,444 | 0.1576 |
| H3b: Daily Change in DVOL | `is_wknd_day` | **1.3057** | 0.1964 | **6.65** | 0.0000 | 2,095 | 0.1391 |
| H3b: Daily Change in DVOL | `wknd_x_post` | **-0.5591** | 0.3043 | **-1.84** | 0.0661 | 2,095 | 0.1391 |
| H3b: Daily Change in DVOL | `r_btc_pct` | **-0.4421** | 0.0912 | **-4.85** | 0.0000 | 2,095 | 0.1391 |
| H3c: CME BTC=F Basis (%) | Intercept | **0.5449** | 0.1621 | **3.36** | 0.0008 | 716 | 0.0064 |
| H3c: CME BTC=F Basis (%) | `^VIX_c` | **-0.0170** | 0.0087 | **-1.96** | 0.0506 | 716 | 0.0064 |

*Econometric tests of overnight/weekend gap pass-through (`H2a–H2c`, HC3 SEs) and macro/DVOL/CME basis integration (`H3a–H3c`, HAC 5-lag SEs).*

During U.S. equity cash hours (`H2c`), `IBIT` tracks 24/7 BTC spot almost identically ($\beta = 0.9929, t = 126.63, R^2 = 0.9638$). When Wall Street re-opens (`H2a`), dark-window Binance returns pass directly into `IBIT` opening gaps ($\beta = 1.0621, SE = 0.0330, t = 32.20, R^2 = 0.8197$), with zero systematic Monday anomaly ($+0.0525\%, t = 0.28$). Crucially, `H2b` confirms active cross-clock arbitrage: when `IBIT` closes above or below spot-implied parity during day $t-1$ ($b_{t-1}$), **22.29%** of that dislocation reverts in the next morning's opening gap residual ($\delta = -0.2229, SE = 0.0944, t = -2.36, p = 0.0182$), reflecting AP inventory hedging across Binance/CME futures overnight.

![Weekend Gap Pass-Through and AP Arbitrage](figures/fig3_weekend_gap_passthrough.png)

### 4.4 Macro Integration & Weekend Implied Volatility Moderation (H4)

Table 4 summarizes pre-ETF vs. post-ETF macro co-movement across **1,444** equity trading days and Deribit implied volatility across **2,095** daily observations.

| Era | Equity Days | Corr(BTC, S&P 500) | Corr(BTC, dVIX) | Mean DVOL | Weekend Mean dDVOL | Monday Mean dDVOL |
|---|---:|---:|---:|---:|---:|---:|
| Pre-ETF (2021-03 to 2024-01) | 704 | 0.3842 | -0.3461 | **69.93** | **+0.843** | +0.019 |
| Post-ETF (2024-01 to 2026-12) | 740 | **0.4009** | **-0.3702** | **49.30** | **+0.470** | **-0.293** |

*Structural shift in Bitcoin macro-equity correlation and Deribit `DVOL` weekend dynamics before vs. after U.S. Spot ETF launch.*

Equity market integration remained structurally elevated (`corr(BTC, S&P 500)` shifting from **0.3842** to **0.4009**; `corr(BTC, dVIX)` deepening from **-0.3461** to **-0.3702**), with BTC loading significantly on S&P 500 returns ($\beta = 1.1041, t = 6.39$) and inversely on VIX spikes ($\beta = -0.2344, t = -2.43$)—without an abrupt structural break in equity beta (`gspc_x_post` $t = -1.24$), indicating that institutionalization stabilized rather than created macro beta. Simultaneously, option-market microstructure transformed: average `DVOL` fell by more than 20 points (**69.93** to **49.30**), the pre-ETF weekend volatility ramp (`+1.3057` DVOL pts/day, $t = 6.65$) attenuated post-ETF (`wknd_x_post` $= -0.5591, t = -1.84, p = 0.0661$), and post-ETF volatility systematically crushes upon Monday's Wall Street open (`-0.293` vs. `+0.019` pre-ETF) as ETF liquidity restores hedged gamma supply. CME futures basis averages **+0.5449%** ($t = 3.36$) and tightens significantly during VIX stress ($\beta_{\text{VIX}} = -0.0170, t = -1.96$).

![Macro Correlation and Weekend DVOL Dynamics](figures/fig4_macro_beta_and_weekend_dvol.png)

---

## 5. Conclusion & Implications for Market Structure

Physical U.S. Spot Crypto ETFs neither disconnected Bitcoin from macro risk nor eliminated 24/7 price discovery—instead, they synchronized institutional volatility and liquidity to the Wall Street clock. First, **34.35%** of global BTC volume and **39.70%** of 24/7 return variance now cluster inside the 35-hour U.S. cash window, punctuated by `$445.9M` open bells and `$117.7M` AP closing auctions in `IBIT`. Second, dark-window BTC moves transmit seamlessly into `IBIT` opens ($\beta = 1.062, R^2 = 0.820$) while APs arbitrate away **22.3%** of prior-day basis deviations overnight ($t = -2.36$). Third, accounting accurately for dividend reinvestment proves that futures roll costs imposed a **-4.65 pp/yr** performance tax on `BITO` relative to `IBIT`, locking in `IBIT`'s **58.0%** volume dominance over higher-fee legacy trusts (`GBTC` at **4.0%**). Finally, institutional ETF market-making compressed baseline crypto implied volatility (`DVOL` `69.9 -> 49.3`) and replaced persistent weekend fear ramps with systematic Monday volatility mean-reversion.

---

## References

1. Ben-David, I., Franzoni, F., & Moussawi, R. (2018). Do ETFs increase volatility? *Journal of Finance*, 73(6), 2471–2535.
2. Hasbrouck, J. (1995). One security, many markets: Determining the contributions to price discovery. *Journal of Finance*, 50(4), 1175–1199.
3. Makarov, I., & Schoar, A. (2020). Trading and arbitrage in cryptocurrency markets. *Journal of Financial Economics*, 135(2), 293–319.
4. Shum, P., Hejazi, W., Haryanto, E., & Rodier, A. (2016). Intraday share price volatility and leveraged ETF rebalancing. *Review of Finance*, 20(6), 2379–2409.
