"""
╔══════════════════════════════════════════════════════════════════╗
║   Universal Crypto Backtest Engine — v2.0                        ║
║   Bybit V5 + pandas-ta | 30+ İndikatör | Supertrend dahil        ║
╚══════════════════════════════════════════════════════════════════╝

TP/SL Mantığı (Gerçekçi Simülasyon):
  - İşlem açılır açılmaz TP ve SL fiyatları KALICI hesaplanır
  - Her barda HIGH ve LOW ile kontrol edilir
  - Aynı barda ikisi birden tetiklenirse OPEN'a daha yakın olan önce gelir
  - Tek Pozisyon: Açık işlem kapanmadan yeni sinyal yok sayılır
"""

import pandas as pd
import numpy as np
from pybit.unified_trading import HTTP
import pandas_ta as ta
from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime, timezone
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)


# ══════════════════════════════════════════════════════════════════════════════
# 1. VERİ MOTORU
# ══════════════════════════════════════════════════════════════════════════════

class BybitDataEngine:

    TOP_30_COINS = [
        "BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT",
        "DOGEUSDT","ADAUSDT","AVAXUSDT","LINKUSDT","DOTUSDT",
        "MATICUSDT","LTCUSDT","TRXUSDT","UNIUSDT","ATOMUSDT",
        "ETCUSDT","XLMUSDT","FILUSDT","APTUSDT","NEARUSDT",
        "INJUSDT","OPUSDT","ARBUSDT","SUIUSDT","SEIUSDT",
        "TIAUSDT","WLDUSDT","FETUSDT","RENDERUSDT","RNDRUSDT"
    ]

    TIMEFRAME_MAP = {"15m":"15","1h":"60","4h":"240","1d":"D"}

    def __init__(self):
        self.client = HTTP(testnet=False)
        logger.info("BybitDataEngine başlatıldı.")

    def fetch_klines(self, symbol: str, interval: str, limit: int = 500) -> pd.DataFrame:
        bybit_interval = self.TIMEFRAME_MAP.get(interval)
        if not bybit_interval:
            raise ValueError(f"Geçersiz zaman dilimi: {interval}")

        logger.info(f"Veri çekiliyor: {symbol} | {interval} | {limit} mum")

        try:
            response = self.client.get_kline(
                category="linear", symbol=symbol,
                interval=bybit_interval, limit=min(limit, 1000)
            )
        except Exception as e:
            raise ConnectionError(f"Bybit API bağlantı hatası: {e}")

        if response.get("retCode") != 0:
            raise ValueError(f"API hata kodu: {response.get('retMsg')}")

        raw = response["result"]["list"]
        if not raw:
            raise ValueError(f"{symbol}/{interval} için veri bulunamadı.")

        df = pd.DataFrame(raw, columns=["timestamp","open","high","low","close","volume","turnover"])
        df = df.iloc[::-1].reset_index(drop=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="ms", utc=True)
        for col in ["open","high","low","close","volume"]:
            df[col] = df[col].astype(float)
        df.set_index("timestamp", inplace=True)
        df.drop(columns=["turnover"], inplace=True, errors="ignore")

        logger.info(f"✓ {len(df)} mum | {df.index[0].date()} → {df.index[-1].date()}")
        return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. İNDİKATÖR MOTORU — 30+ İndikatör
# ══════════════════════════════════════════════════════════════════════════════

class IndicatorEngine:

    SUPPORTED_INDICATORS = {
        # ── Trend ─────────────────────────────────────────────────────
        "SUPERTREND": {"period": 7,  "multiplier": 3.0},
        "EMA":        {"period": 20},
        "SMA":        {"period": 20},
        "WMA":        {"period": 20},
        "DEMA":       {"period": 20},
        "TEMA":       {"period": 20},
        "HMA":        {"period": 20},
        "ALMA":       {"period": 9, "sigma": 6, "offset": 0.85},
        "ZLMA":       {"period": 20},
        "VWMA":       {"period": 20},
        "KAMA":       {"period": 10},
        "ICHIMOKU":   {"tenkan": 9, "kijun": 26, "senkou": 52},
        "PSAR":       {"step": 0.02, "max_step": 0.2},
        # ── Momentum ──────────────────────────────────────────────────
        "RSI":        {"period": 14},
        "STOCH":      {"k": 14, "d": 3, "smooth_k": 3},
        "STOCHRSI":   {"period": 14, "rsi_period": 14, "k": 3, "d": 3},
        "MACD":       {"fast": 12, "slow": 26, "signal": 9},
        "CCI":        {"period": 20},
        "WILLR":      {"period": 14},
        "ROC":        {"period": 10},
        "MOM":        {"period": 10},
        "TSI":        {"fast": 13, "slow": 25, "signal": 13},
        "PPO":        {"fast": 12, "slow": 26, "signal": 9},
        "UO":         {"fast": 7,  "medium": 14, "slow": 28},
        # ── Volatilite ────────────────────────────────────────────────
        "BB":         {"period": 20, "std": 2.0},
        "ATR":        {"period": 14},
        "NATR":       {"period": 14},
        "KELTNER":    {"period": 20, "scalar": 2.0},
        "DONCHIAN":   {"lower_length": 20, "upper_length": 20},
        "BBWIDTH":    {"period": 20, "std": 2.0},
        # ── Hacim ─────────────────────────────────────────────────────
        "VWAP":       {},
        "OBV":        {},
        "MFI":        {"period": 14},
        "CMF":        {"period": 20},
        "ADL":        {},
        "EOM":        {"period": 14},
        "VPT":        {},
        # ── Trend Gücü ────────────────────────────────────────────────
        "ADX":        {"period": 14},
        "AROON":      {"period": 25},
        "DPO":        {"period": 20},
        "VORTEX":     {"period": 14},
        # ── Diğer ────────────────────────────────────────────────────
        "CHOP":       {"period": 14},
        "SQUEEZE":    {"bb_period": 20, "bb_std": 2.0, "kc_period": 20, "kc_scalar": 1.5},
    }

    def add_indicators(self, df: pd.DataFrame, indicator_configs: list) -> pd.DataFrame:
        df = df.copy()
        for cfg in indicator_configs:
            name   = cfg.get("name","").upper()
            params = cfg.get("params", {})
            try:
                df = self._calc(df, name, params)
                logger.debug(f"İndikatör OK: {name}")
            except Exception as e:
                logger.warning(f"İndikatör hatası [{name}]: {e}")
        return df

    def _calc(self, df, name, p):

        if name == "SUPERTREND":
            per  = int(p.get("period", 7))
            mult = float(p.get("multiplier", 3.0))
            st = ta.supertrend(df["high"], df["low"], df["close"], length=per, multiplier=mult)
            if st is not None:
                for col in st.columns:
                    df[col] = st[col]
                d = [c for c in st.columns if "SUPERTd" in c]
                l = [c for c in st.columns if "SUPERTl" in c]
                s = [c for c in st.columns if "SUPERTs" in c]
                if d: df[f"ST_DIR_{per}_{mult}"]   = st[d[0]]
                if l: df[f"ST_LONG_{per}_{mult}"]  = st[l[0]]
                if s: df[f"ST_SHORT_{per}_{mult}"]  = st[s[0]]

        elif name == "EMA":
            n = int(p.get("period",20)); df[f"EMA_{n}"] = ta.ema(df["close"], length=n)
        elif name == "SMA":
            n = int(p.get("period",20)); df[f"SMA_{n}"] = ta.sma(df["close"], length=n)
        elif name == "WMA":
            n = int(p.get("period",20)); df[f"WMA_{n}"] = ta.wma(df["close"], length=n)
        elif name == "DEMA":
            n = int(p.get("period",20)); df[f"DEMA_{n}"] = ta.dema(df["close"], length=n)
        elif name == "TEMA":
            n = int(p.get("period",20)); df[f"TEMA_{n}"] = ta.tema(df["close"], length=n)
        elif name == "HMA":
            n = int(p.get("period",20)); df[f"HMA_{n}"] = ta.hma(df["close"], length=n)
        elif name == "ZLMA":
            n = int(p.get("period",20))
            r = ta.zlma(df["close"], length=n)
            if r is not None: df[f"ZLMA_{n}"] = r
        elif name == "VWMA":
            n = int(p.get("period",20)); df[f"VWMA_{n}"] = ta.vwma(df["close"], df["volume"], length=n)
        elif name == "KAMA":
            n = int(p.get("period",10)); df[f"KAMA_{n}"] = ta.kama(df["close"], length=n)

        elif name == "ALMA":
            n  = int(p.get("period",9))
            sg = float(p.get("sigma",6))
            of = float(p.get("offset",0.85))
            df[f"ALMA_{n}"] = ta.alma(df["close"], length=n, sigma=sg, offset=of)

        elif name == "ICHIMOKU":
            tk = int(p.get("tenkan",9)); kj = int(p.get("kijun",26)); sk = int(p.get("senkou",52))
            ichi, _ = ta.ichimoku(df["high"], df["low"], df["close"], tenkan=tk, kijun=kj, senkou=sk)
            if ichi is not None:
                for col in ichi.columns: df[col] = ichi[col]

        elif name == "PSAR":
            step = float(p.get("step",0.02)); ms = float(p.get("max_step",0.2))
            ps = ta.psar(df["high"], df["low"], df["close"], step=step, max_step=ms)
            if ps is not None:
                for col in ps.columns: df[col] = ps[col]
                lc = [c for c in ps.columns if "PSARl" in c]
                sc = [c for c in ps.columns if "PSARs" in c]
                if lc: df["PSAR_LONG"]  = ps[lc[0]]
                if sc: df["PSAR_SHORT"] = ps[sc[0]]

        elif name == "RSI":
            n = int(p.get("period",14)); df[f"RSI_{n}"] = ta.rsi(df["close"], length=n)

        elif name == "STOCH":
            k=int(p.get("k",14)); d=int(p.get("d",3)); sk=int(p.get("smooth_k",3))
            st = ta.stoch(df["high"], df["low"], df["close"], k=k, d=d, smooth_k=sk)
            if st is not None:
                df[f"STOCH_k_{k}"] = st[f"STOCHk_{k}_{d}_{sk}"]
                df[f"STOCH_d_{k}"] = st[f"STOCHd_{k}_{d}_{sk}"]

        elif name == "STOCHRSI":
            n=int(p.get("period",14)); rp=int(p.get("rsi_period",14))
            k=int(p.get("k",3)); d=int(p.get("d",3))
            sr = ta.stochrsi(df["close"], length=n, rsi_length=rp, k=k, d=d)
            if sr is not None:
                for col in sr.columns: df[col] = sr[col]

        elif name == "MACD":
            f=int(p.get("fast",12)); s=int(p.get("slow",26)); sg=int(p.get("signal",9))
            m = ta.macd(df["close"], fast=f, slow=s, signal=sg)
            if m is not None:
                df[f"MACD_{f}_{s}_{sg}"]  = m[f"MACD_{f}_{s}_{sg}"]
                df[f"MACDs_{f}_{s}_{sg}"] = m[f"MACDs_{f}_{s}_{sg}"]
                df[f"MACDh_{f}_{s}_{sg}"] = m[f"MACDh_{f}_{s}_{sg}"]

        elif name == "CCI":
            n=int(p.get("period",20)); df[f"CCI_{n}"] = ta.cci(df["high"],df["low"],df["close"],length=n)
        elif name == "WILLR":
            n=int(p.get("period",14)); df[f"WILLR_{n}"] = ta.willr(df["high"],df["low"],df["close"],length=n)
        elif name == "ROC":
            n=int(p.get("period",10)); df[f"ROC_{n}"] = ta.roc(df["close"], length=n)
        elif name == "MOM":
            n=int(p.get("period",10)); df[f"MOM_{n}"] = ta.mom(df["close"], length=n)

        elif name == "TSI":
            f=int(p.get("fast",13)); s=int(p.get("slow",25)); sg=int(p.get("signal",13))
            r = ta.tsi(df["close"], fast=f, slow=s, signal=sg)
            if r is not None:
                for col in r.columns: df[col] = r[col]

        elif name == "PPO":
            f=int(p.get("fast",12)); s=int(p.get("slow",26)); sg=int(p.get("signal",9))
            r = ta.ppo(df["close"], fast=f, slow=s, signal=sg)
            if r is not None:
                for col in r.columns: df[col] = r[col]

        elif name == "UO":
            f=int(p.get("fast",7)); m=int(p.get("medium",14)); s=int(p.get("slow",28))
            df[f"UO_{f}_{m}_{s}"] = ta.uo(df["high"],df["low"],df["close"],fast=f,medium=m,slow=s)

        elif name == "BB":
            n=int(p.get("period",20)); std=float(p.get("std",2.0))
            bb = ta.bbands(df["close"], length=n, std=std)
            if bb is not None:
                df[f"BB_upper_{n}"] = bb[f"BBU_{n}_{std}"]
                df[f"BB_mid_{n}"]   = bb[f"BBM_{n}_{std}"]
                df[f"BB_lower_{n}"] = bb[f"BBL_{n}_{std}"]
                df[f"BB_pct_{n}"]   = bb[f"BBP_{n}_{std}"]

        elif name == "ATR":
            n=int(p.get("period",14)); df[f"ATR_{n}"] = ta.atr(df["high"],df["low"],df["close"],length=n)
        elif name == "NATR":
            n=int(p.get("period",14)); df[f"NATR_{n}"] = ta.natr(df["high"],df["low"],df["close"],length=n)

        elif name == "KELTNER":
            n=int(p.get("period",20)); sc=float(p.get("scalar",2.0))
            kc = ta.kc(df["high"],df["low"],df["close"],length=n,scalar=sc)
            if kc is not None:
                uc=[c for c in kc.columns if "KCU" in c]
                bc=[c for c in kc.columns if "KCB" in c]
                lc=[c for c in kc.columns if "KCL" in c]
                if uc: df[f"KC_upper_{n}"] = kc[uc[0]]
                if bc: df[f"KC_basis_{n}"] = kc[bc[0]]
                if lc: df[f"KC_lower_{n}"] = kc[lc[0]]

        elif name == "DONCHIAN":
            ll=int(p.get("lower_length",20)); ul=int(p.get("upper_length",20))
            dc = ta.donchian(df["high"],df["low"],lower_length=ll,upper_length=ul)
            if dc is not None:
                for col in dc.columns: df[col] = dc[col]

        elif name == "BBWIDTH":
            n=int(p.get("period",20)); std=float(p.get("std",2.0))
            bb = ta.bbands(df["close"],length=n,std=std)
            bw_col = f"BBB_{n}_{std}"
            if bb is not None and bw_col in bb.columns:
                df[f"BBWIDTH_{n}"] = bb[bw_col]

        elif name == "VWAP":
            df["VWAP"] = ta.vwap(df["high"],df["low"],df["close"],df["volume"])
        elif name == "OBV":
            df["OBV"] = ta.obv(df["close"],df["volume"])
        elif name == "MFI":
            n=int(p.get("period",14)); df[f"MFI_{n}"] = ta.mfi(df["high"],df["low"],df["close"],df["volume"],length=n)
        elif name == "CMF":
            n=int(p.get("period",20)); df[f"CMF_{n}"] = ta.cmf(df["high"],df["low"],df["close"],df["volume"],length=n)
        elif name == "ADL":
            df["ADL"] = ta.ad(df["high"],df["low"],df["close"],df["volume"])
        elif name == "EOM":
            n=int(p.get("period",14)); df[f"EOM_{n}"] = ta.eom(df["high"],df["low"],df["close"],df["volume"],length=n)
        elif name == "VPT":
            df["VPT"] = ta.pvt(df["close"],df["volume"])

        elif name == "ADX":
            n=int(p.get("period",14))
            adx = ta.adx(df["high"],df["low"],df["close"],length=n)
            if adx is not None:
                df[f"ADX_{n}"] = adx[f"ADX_{n}"]
                df[f"DMP_{n}"] = adx[f"DMP_{n}"]
                df[f"DMN_{n}"] = adx[f"DMN_{n}"]

        elif name == "AROON":
            n=int(p.get("period",25))
            ar = ta.aroon(df["high"],df["low"],length=n)
            if ar is not None:
                df[f"AROON_up_{n}"]   = ar[f"AROONU_{n}"]
                df[f"AROON_down_{n}"] = ar[f"AROOND_{n}"]

        elif name == "DPO":
            n=int(p.get("period",20)); df[f"DPO_{n}"] = ta.dpo(df["close"],length=n)

        elif name == "VORTEX":
            n=int(p.get("period",14))
            vx = ta.vortex(df["high"],df["low"],df["close"],length=n)
            if vx is not None:
                df[f"VTXP_{n}"] = vx[f"VTXP_{n}"]
                df[f"VTXM_{n}"] = vx[f"VTXM_{n}"]

        elif name == "CHOP":
            n=int(p.get("period",14)); df[f"CHOP_{n}"] = ta.chop(df["high"],df["low"],df["close"],length=n)

        elif name == "SQUEEZE":
            bp=int(p.get("bb_period",20)); bs=float(p.get("bb_std",2.0))
            kp=int(p.get("kc_period",20)); ks=float(p.get("kc_scalar",1.5))
            sq = ta.squeeze(df["high"],df["low"],df["close"],
                            bb_length=bp,bb_std=bs,kc_length=kp,kc_scalar=ks)
            if sq is not None:
                for col in sq.columns: df[col] = sq[col]

        else:
            raise ValueError(f"Desteklenmeyen indikatör: {name}")

        return df


# ══════════════════════════════════════════════════════════════════════════════
# 3. KURAL DEĞERLENDİRİCİ
# ══════════════════════════════════════════════════════════════════════════════

class RuleEvaluator:

    def evaluate_rules(self, df: pd.DataFrame, rules: list, idx: int) -> bool:
        if idx < 1:
            return False
        cur  = df.iloc[idx]
        prev = df.iloc[idx - 1]
        for rule in rules:
            try:
                if not self._eval_one(cur, prev, rule):
                    return False
            except Exception as e:
                logger.debug(f"Kural hatası: {e}")
                return False
        return True

    def _eval_one(self, cur, prev, rule) -> bool:
        col_a    = rule.get("indicator_a")
        operator = rule.get("operator", "gt")
        col_b    = rule.get("indicator_b")
        value_b  = rule.get("value_b")

        a_cur  = cur.get(col_a)
        a_prev = prev.get(col_a)
        if pd.isna(a_cur) or a_cur is None:
            return False

        if col_b is not None and col_b != "":
            b_cur  = cur.get(col_b)
            b_prev = prev.get(col_b, b_cur)
            if pd.isna(b_cur):
                return False
        elif value_b is not None:
            b_cur = b_prev = float(value_b)
        else:
            return False

        a_cur = float(a_cur); a_prev = float(a_prev) if not pd.isna(a_prev) else a_cur
        b_cur = float(b_cur); b_prev = float(b_prev) if not pd.isna(b_prev) else b_cur

        if operator == "crosses_above": return a_prev < b_prev and a_cur > b_cur
        if operator == "crosses_below": return a_prev > b_prev and a_cur < b_cur
        if operator == "gt":  return a_cur > b_cur
        if operator == "lt":  return a_cur < b_cur
        if operator == "gte": return a_cur >= b_cur
        if operator == "lte": return a_cur <= b_cur
        if operator == "eq":  return abs(a_cur - b_cur) < 1e-8
        raise ValueError(f"Bilinmeyen operatör: {operator}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. BACKTEST MOTORU
# ══════════════════════════════════════════════════════════════════════════════

class BacktestEngine:
    """
    Çekirdek Kurallar:
    1. İşlem açılır → TP/SL anında hesaplanır, değişmez
    2. Her barda HIGH/LOW ile TP/SL kontrol edilir
    3. Aynı barda TP+SL → OPEN'a yakınlıkla hangisi önce gelirse o
    4. Açık işlem varken yeni sinyal değerlendirilmez (tek pozisyon)
    """

    def __init__(self, commission_rate: float = 0.0006):
        self.commission_rate  = commission_rate
        self.data_engine      = BybitDataEngine()
        self.indicator_engine = IndicatorEngine()
        self.rule_evaluator   = RuleEvaluator()

    def run(self, config: dict) -> dict:
        symbol          = config["symbol"]
        interval        = config["interval"]
        limit           = int(config.get("limit", 500))
        indicators      = config.get("indicators", [])
        long_rules      = config.get("long_rules", [])
        short_rules     = config.get("short_rules", [])
        tp_pct          = float(config.get("tp_pct", 2.0)) / 100.0
        sl_pct          = float(config.get("sl_pct", 1.0)) / 100.0
        initial_capital = float(config.get("initial_capital", 1000.0))
        direction       = config.get("direction", "both")

        df      = self.data_engine.fetch_klines(symbol, interval, limit)
        df      = self.indicator_engine.add_indicators(df, indicators)
        warmup  = self._warmup(indicators)

        capital      = initial_capital
        position     = None
        trades       = []
        equity_curve = []

        logger.info(f"Simülasyon başladı | Warmup:{warmup} | {len(df)-warmup} aktif bar")

        for i in range(warmup, len(df)):
            row    = df.iloc[i]
            open_p = row["open"]; high_p = row["high"]
            low_p  = row["low"];  close_p = row["close"]
            bar_t  = df.index[i]

            # ── A) AÇIK POZİSYON: TP/SL KONTROL ──────────────────────
            if position is not None:
                tp_p     = position["tp_price"]
                sl_p     = position["sl_price"]
                pos_type = position["type"]

                if pos_type == "long":
                    hit_tp = high_p >= tp_p
                    hit_sl = low_p  <= sl_p
                else:
                    hit_tp = low_p  <= tp_p
                    hit_sl = high_p >= sl_p

                exit_reason = None
                exit_price  = None

                if hit_tp and hit_sl:
                    # Her ikisi aynı bar → hangisi open'a daha yakın önce gelir
                    if abs(open_p - sl_p) <= abs(open_p - tp_p):
                        exit_price, exit_reason = sl_p, "SL"
                    else:
                        exit_price, exit_reason = tp_p, "TP"
                elif hit_tp:
                    exit_price, exit_reason = tp_p, "TP"
                elif hit_sl:
                    exit_price, exit_reason = sl_p, "SL"

                if exit_reason:
                    t = self._close(position, exit_price, exit_reason, bar_t, capital)
                    capital += t["pnl_usd"]
                    trades.append(t)
                    position = None
                    logger.debug(f"  [{exit_reason}] {t['pnl_pct']:+.3f}% | ${capital:.2f}")

            # ── B) POZİSYON YOK: YENİ SİNYAL (tek pozisyon prensibi) ──
            if position is None:
                # LONG
                if direction in ("long","both") and long_rules:
                    if self.rule_evaluator.evaluate_rules(df, long_rules, i):
                        tp_price = close_p * (1 + tp_pct)
                        sl_price = close_p * (1 - sl_pct)
                        position = {
                            "type": "long", "entry_price": close_p,
                            "tp_price": tp_price, "sl_price": sl_price,
                            "entry_time": bar_t, "entry_idx": i,
                        }
                        logger.debug(f"LONG  @ {close_p:.4f} | TP:{tp_price:.4f} SL:{sl_price:.4f}")
                        equity_curve.append({"time": bar_t.isoformat(), "equity": round(capital,2)})
                        continue  # Bu barda short bakma

                # SHORT (long açılmadıysa)
                if direction in ("short","both") and short_rules:
                    if self.rule_evaluator.evaluate_rules(df, short_rules, i):
                        tp_price = close_p * (1 - tp_pct)
                        sl_price = close_p * (1 + sl_pct)
                        position = {
                            "type": "short", "entry_price": close_p,
                            "tp_price": tp_price, "sl_price": sl_price,
                            "entry_time": bar_t, "entry_idx": i,
                        }
                        logger.debug(f"SHORT @ {close_p:.4f} | TP:{tp_price:.4f} SL:{sl_price:.4f}")

            equity_curve.append({"time": bar_t.isoformat(), "equity": round(capital, 2)})

        # Simülasyon sonu — açık pozisyon zaman kapanışı
        if position is not None:
            last = df.iloc[-1]
            t = self._close(position, last["close"], "TIME", df.index[-1], capital)
            capital += t["pnl_usd"]
            trades.append(t)

        return self._stats(trades, initial_capital, capital, equity_curve, config)

    def _close(self, pos, exit_price, reason, exit_time, capital) -> dict:
        entry = pos["entry_price"]
        raw   = (exit_price - entry) / entry if pos["type"] == "long" else (entry - exit_price) / entry
        net   = raw - 2 * self.commission_rate
        return {
            "type":        pos["type"],
            "entry_price": round(entry, 6),
            "exit_price":  round(exit_price, 6),
            "tp_price":    round(pos["tp_price"], 6),
            "sl_price":    round(pos["sl_price"], 6),
            "entry_time":  pos["entry_time"].isoformat(),
            "exit_time":   exit_time.isoformat(),
            "exit_reason": reason,
            "pnl_pct":     round(net * 100, 4),
            "pnl_usd":     round(capital * net, 4),
        }

    def _stats(self, trades, initial_capital, final_capital, equity_curve, config) -> dict:
        if not trades:
            return {"status":"no_trades",
                    "message":"Kural setiniz için sinyal üretilemedi. İndikatör kolon isimlerini kontrol edin.",
                    "config": config}

        winning = [t for t in trades if t["pnl_pct"] > 0]
        losing  = [t for t in trades if t["pnl_pct"] <= 0]
        tp_hits = [t for t in trades if t["exit_reason"] == "TP"]
        sl_hits = [t for t in trades if t["exit_reason"] == "SL"]
        longs   = [t for t in trades if t["type"] == "long"]
        shorts  = [t for t in trades if t["type"] == "short"]
        total   = len(trades)

        sum_win  = sum(t["pnl_pct"] for t in winning)
        sum_loss = abs(sum(t["pnl_pct"] for t in losing))
        pf       = round(sum_win / sum_loss, 4) if sum_loss > 0 else 9999

        eq  = [e["equity"] for e in equity_curve]
        arr = np.array(eq)
        pk  = np.maximum.accumulate(arr)
        dd  = float(abs(((arr - pk) / np.where(pk>0,pk,1) * 100).min()))

        pnl_a  = np.array([t["pnl_pct"] for t in trades])
        sharpe = float(np.mean(pnl_a)/np.std(pnl_a)*np.sqrt(252)) if np.std(pnl_a) > 0 else 0

        return {
            "status":          "success",
            "symbol":          config["symbol"],
            "interval":        config["interval"],
            "total_trades":    total,
            "winning_trades":  len(winning),
            "losing_trades":   len(losing),
            "tp_hits":         len(tp_hits),
            "sl_hits":         len(sl_hits),
            "long_trades":     len(longs),
            "short_trades":    len(shorts),
            "win_rate":        round(len(winning)/total*100, 2),
            "net_pnl_pct":     round((final_capital-initial_capital)/initial_capital*100, 4),
            "net_pnl_usd":     round(final_capital-initial_capital, 2),
            "final_capital":   round(final_capital, 2),
            "avg_win_pct":     round(np.mean([t["pnl_pct"] for t in winning]),4) if winning else 0,
            "avg_loss_pct":    round(np.mean([t["pnl_pct"] for t in losing]),4)  if losing  else 0,
            "profit_factor":   pf,
            "max_drawdown_pct":round(dd, 4),
            "sharpe_ratio":    round(sharpe, 4),
            "trades":          trades,
            "equity_curve":    equity_curve[-300:],
        }

    def _warmup(self, indicators: list) -> int:
        mx = 60
        for ind in indicators:
            for k, v in ind.get("params", {}).items():
                if any(x in k for x in ["period","slow","senkou","kijun"]):
                    try: mx = max(mx, int(v)*3)
                    except: pass
        return mx


# ══════════════════════════════════════════════════════════════════════════════
# 5. FLASK ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

engine = BacktestEngine()

@app.route("/api/symbols",    methods=["GET"])
def get_symbols():    return jsonify({"symbols": BybitDataEngine.TOP_30_COINS})

@app.route("/api/indicators", methods=["GET"])
def get_indicators(): return jsonify({"indicators": IndicatorEngine.SUPPORTED_INDICATORS})

@app.route("/api/backtest",   methods=["POST"])
def run_backtest():
    try:
        cfg = request.get_json(force=True)
        if not cfg: return jsonify({"error":"Geçersiz JSON"}), 400
        for f in ["symbol","interval","tp_pct","sl_pct"]:
            if f not in cfg: return jsonify({"error":f"Eksik alan: {f}"}), 400
        logger.info(f"► {cfg['symbol']}/{cfg['interval']} TP:{cfg['tp_pct']}% SL:{cfg['sl_pct']}%")
        return jsonify(engine.run(cfg))
    except ConnectionError as e: return jsonify({"error":str(e),"type":"connection_error"}), 503
    except ValueError      as e: return jsonify({"error":str(e),"type":"validation_error"}), 400
    except Exception       as e:
        logger.exception(e)
        return jsonify({"error":f"Sunucu hatası: {e}","type":"server_error"}), 500

@app.route("/api/health", methods=["GET"])
def health(): return jsonify({"status":"ok","time":datetime.now(timezone.utc).isoformat()})

if __name__ == "__main__":
    logger.info("═"*60)
    logger.info("  Universal Crypto Backtest Engine — v2.0")
    logger.info("  http://localhost:5000")
    logger.info("═"*60)
    app.run(host="0.0.0.0", port=5000, debug=False)
