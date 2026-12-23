"""
Step 1 (Paper #13): Fetch unified Spot Crypto ETF & 24/7 Microstructure Dataset:
  1. Daily U.S. ETF & Benchmark OHLCV (IBIT, FBTC, GBTC, BITO, ETHA, ETHE, BTC=F, ETH=F, ^GSPC, ^VIX)
     spanning 2021-03 .. 2026-12 (capturing both Pre-ETF and Post-ETF eras!)
  2. Synchronized 15-minute 60-day intraday bars for IBIT, ETHA, BITO (Yahoo Finance)
  3. Synchronized 15-minute 60-day & 1-hour 2021-2026 Binance BTCUSDT & ETHUSDT spot klines
  4. Daily Deribit BTC & ETH DVOL (2021-03 .. 2026-12) and Binance 8h perp funding
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

SESS = requests.Session()
SESS.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "application/json"})

NOW_MS = int(datetime.now(timezone.utc).timestamp() * 1000)
START_DAILY_MS = int(pd.Timestamp("2021-03-24", tz="UTC").timestamp() * 1000)


def fetch_yahoo_1d(tickers: list[str]) -> None:
    rows = []
    for sym in tickers:
        r = SESS.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
            params={"range": "6y", "interval": "1d"},
            timeout=20,
        )
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        ts = res.get("timestamp", [])
        q = res["indicators"]["quote"][0]
        adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", q.get("close", []))
        for t, o, h, l, c, ac, v in zip(
            ts, q.get("open", []), q.get("high", []), q.get("low", []), q.get("close", []), adj, q.get("volume", [])
        ):
            if c is None:
                continue
            rows.append({
                "symbol": sym,
                "date": pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d"),
                "open": o,
                "high": h,
                "low": l,
                "close": float(c),
                "adj_close": float(ac if ac is not None else c),
                "volume": float(v or 0.0),
            })
        time.sleep(0.08)
    df = pd.DataFrame(rows).drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
    df.to_csv(RAW_DIR / "yahoo_etf_daily.csv", index=False)
    print(f"[OK] yahoo_etf_daily.csv: {len(df)} rows across {df['symbol'].nunique()} tickers")


def fetch_yahoo_intraday(tickers: list[str], interval: str, out_name: str) -> None:
    rows = []
    for sym in tickers:
        r = SESS.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
            params={"range": "60d", "interval": interval},
            timeout=20,
        )
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        ts = res.get("timestamp", [])
        q = res["indicators"]["quote"][0]
        for t, o, h, l, c, v in zip(ts, q.get("open", []), q.get("high", []), q.get("low", []), q.get("close", []), q.get("volume", [])):
            if c is None:
                continue
            rows.append({
                "symbol": sym,
                "ts_utc": pd.to_datetime(t, unit="s", utc=True).isoformat(),
                "ts_ms": int(t) * 1000,
                "open": o,
                "high": h,
                "low": l,
                "close": float(c),
                "volume": float(v or 0.0),
            })
        time.sleep(0.08)
    df = pd.DataFrame(rows).drop_duplicates(["symbol", "ts_ms"]).sort_values(["symbol", "ts_ms"])
    df.to_csv(RAW_DIR / out_name, index=False)
    print(f"[OK] {out_name}: {len(df)} rows across {df['symbol'].nunique()} tickers")


def fetch_binance_klines(symbol: str, interval: str, start_ms: int, out_name: str) -> None:
    rows = []
    cur = start_ms
    while cur < NOW_MS:
        r = SESS.get(
            "https://api.binance.com/api/v3/klines",
            params={"symbol": symbol, "interval": interval, "startTime": cur, "endTime": NOW_MS, "limit": 1000},
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        if not data:
            break
        for k in data:
            rows.append({
                "symbol": symbol,
                "ts_ms": int(k[0]),
                "date": pd.to_datetime(int(k[0]), unit="ms", utc=True).strftime("%Y-%m-%d"),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "quote_vol": float(k[7]),
                "trades": int(k[8]),
            })
        if len(data) < 1000:
            break
        cur = int(data[-1][0]) + (86_400_000 if interval == "1d" else 900_000 if interval == "15m" else 300_000 if interval == "5m" else 3_600_000)
        time.sleep(0.05)
    df = pd.DataFrame(rows).drop_duplicates(["symbol", "ts_ms"]).sort_values("ts_ms")
    df.to_csv(RAW_DIR / out_name, index=False)
    print(f"[OK] {out_name}: {len(df)} rows ({df['date'].min()} -> {df['date'].max()})")


def fetch_dvol(ccy: str) -> pd.DataFrame:
    rows = []
    cur_end = NOW_MS
    for _ in range(35):
        r = SESS.get(
            "https://www.deribit.com/api/v2/public/get_volatility_index_data",
            params={"currency": ccy, "start_timestamp": START_DAILY_MS, "end_timestamp": cur_end, "resolution": "1D"},
            timeout=20,
        )
        r.raise_for_status()
        res = r.json().get("result", {})
        data = res.get("data", [])
        if not data:
            break
        rows.extend(data)
        cont = res.get("continuation")
        if not cont or cont >= cur_end or data[0][0] <= START_DAILY_MS:
            break
        cur_end = int(cont) - 1
        time.sleep(0.06)
    df = pd.DataFrame(rows, columns=["ts_ms", "dvol_open", "dvol_high", "dvol_low", "dvol_close"]).drop_duplicates("ts_ms").sort_values("ts_ms")
    df["date"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    df["asset"] = ccy
    return df[["date", "asset", "dvol_close"]]


def main() -> None:
    fetch_yahoo_1d(["IBIT", "FBTC", "GBTC", "BITO", "ETHA", "ETHE", "BTC=F", "ETH=F", "^GSPC", "^VIX"])
    fetch_yahoo_intraday(["IBIT", "FBTC", "ETHA", "BITO"], "15m", "yahoo_etf_15m.csv")
    fetch_yahoo_intraday(["IBIT", "FBTC", "ETHA", "BITO"], "5m", "yahoo_etf_5m.csv")

    # 15m and 5m Binance matching Yahoo's 60-day intraday window (+2d buffer)
    start_62d = NOW_MS - 62 * 86_400 * 1000
    fetch_binance_klines("BTCUSDT", "15m", start_62d, "binance_15m_btc.csv")
    fetch_binance_klines("ETHUSDT", "15m", start_62d, "binance_15m_eth.csv")
    fetch_binance_klines("BTCUSDT", "5m", start_62d, "binance_5m_btc.csv")
    fetch_binance_klines("ETHUSDT", "5m", start_62d, "binance_5m_eth.csv")

    # 1h Binance spanning full 2021-03-24 .. 2026-12 for BTC and ETH (matching DVOL & daily start!)
    fetch_binance_klines("BTCUSDT", "1h", START_DAILY_MS, "binance_1h_btc.csv")
    fetch_binance_klines("ETHUSDT", "1h", START_DAILY_MS, "binance_1h_eth.csv")
    fetch_binance_klines("BTCUSDT", "1d", START_DAILY_MS, "binance_1d_btc.csv")
    fetch_binance_klines("ETHUSDT", "1d", START_DAILY_MS, "binance_1d_eth.csv")

    dvol_df = pd.concat([fetch_dvol("BTC"), fetch_dvol("ETH")], ignore_index=True)
    dvol_df.to_csv(RAW_DIR / "deribit_dvol_daily.csv", index=False)
    print(f"[OK] deribit_dvol_daily.csv: {len(dvol_df)} rows")


if __name__ == "__main__":
    main()
