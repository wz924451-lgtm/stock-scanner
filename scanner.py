
import os
import json
from pathlib import Path
import time
import io
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from scipy.signal import find_peaks

# =====================================
# V2 美股成交额前800 日线周线监控
# =====================================

TOP_N = 800
RANK_DAYS = 20
VOL_RATIO = 1.5
MIN_RR = 2.0
BATCH_SIZE = 80
MIN_COVERAGE = 0.90

WEBHOOK = os.getenv("DISCORD_WEBHOOK", "")
NY = ZoneInfo("America/New_York")
NOW = datetime.now(NY)

# =====================================
# Discord 通知
# =====================================

def notify(message):
    print(message, flush=True)

    if not WEBHOOK:
        return

    for i in range(0, len(message), 1800):
        payload = {
            "content": message[i:i+1800],
            "allowed_mentions": {"parse": []}
        }

        for attempt in range(3):
            r = requests.post(
                WEBHOOK,
                json=payload,
                timeout=30
            )

            if r.status_code == 429:
                time.sleep(
                    float(r.json().get("retry_after", 3))
                )
                continue

            r.raise_for_status()
            break
        else:
            raise RuntimeError("Discord发送失败")

        time.sleep(1)


# =====================================
# 获取美股及ETF名单
# =====================================

def get_symbols():
    base = (
        "https://www.nasdaqtrader.com/"
        "dynamic/SymDir/"
    )

    symbols = set()

    for filename, column in [
        ("nasdaqlisted.txt", "Symbol"),
        ("otherlisted.txt", "ACT Symbol")
    ]:
        r = requests.get(
            base + filename,
            timeout=60
        )
        r.raise_for_status()

        df = pd.read_csv(
            io.StringIO(r.text),
            sep="|"
        )

        df = df[df["Test Issue"] == "N"]

        for _, row in df.iterrows():
            s = str(row[column]).strip()
            name = str(
                row.get("Security Name", "")
            ).lower()

            is_etf = row.get("ETF") == "Y"

            excluded = [
                "warrant",
                "rights",
                "preferred",
                "depositary shares",
                "units",
                "notes",
                "debenture"
            ]

            if not is_etf and any(
                word in name for word in excluded
            ):
                continue

            if not s or s == "nan":
                continue

            if any(c in s for c in "$^/ "):
                continue

            symbols.add(s.replace(".", "-"))

    return sorted(symbols)


# =====================================
# 下载行情
# =====================================

def download_data(symbols, period):
    result = {}

    for start in range(
        0, len(symbols), BATCH_SIZE
    ):
        batch = symbols[
            start:start+BATCH_SIZE
        ]

        pending = list(batch)

        for attempt in range(3):
            if not pending:
                break

            try:
                raw = yf.download(
                    pending,
                    period=period,
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=False,
                    threads=4,
                    progress=False,
                    timeout=30
                )

                for s in list(pending):
                    try:
                        if isinstance(
                            raw.columns,
                            pd.MultiIndex
                        ):
                            df = raw[s].copy()
                        else:
                            if len(pending) != 1:
                                continue
                            df = raw.copy()

                        df = df[
                            ["Open", "High", "Low",
                             "Close", "Volume"]
                        ].dropna()

                        df.index = pd.to_datetime(
                            df.index
                        ).tz_localize(None)

                        df = df.sort_index()

                        if NOW.hour < 16:
                            df = df[
                                df.index.date < NOW.date()
                            ]

                        if len(df) >= RANK_DAYS:
                            result[s] = df
                            pending.remove(s)

                    except Exception:
                        continue

            except Exception as e:
                print(
                    "下载异常:",
                    type(e).__name__
                )

            if pending:
                time.sleep(3 * (attempt + 1))

        print(
            f"下载进度: "
            f"{min(start+BATCH_SIZE,len(symbols))}"
            f"/{len(symbols)}",
            flush=True
        )

        time.sleep(1)

    return result


# =====================================
# 成交额排名
# =====================================

def rank_symbols(data):
    rows = []

    for symbol, df in data.items():
        recent = df.tail(RANK_DAYS)

        if len(recent) < RANK_DAYS:
            continue

        if (
            NOW.date() - recent.index[-1].date()
        ).days > 4:
            continue

        amount = (
            recent["Close"] *
            recent["Volume"]
        ).mean()

        if np.isfinite(amount) and amount > 0:
            rows.append({
                "symbol": symbol,
                "amount": float(amount)
            })

    if not rows:
        raise RuntimeError("没有有效排名数据")

    ranking = pd.DataFrame(rows)

    return ranking.sort_values(
        "amount",
        ascending=False
    ).head(TOP_N)


# =====================================
# 日线转换周线
# =====================================

def weekly_data(df):
    w = df.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }).dropna()

    # 周线只使用已经结束的自然交易周。
    if len(w) and (
        w.index[-1].date() > NOW.date()
        or (
            w.index[-1].date() == NOW.date()
            and NOW.hour < 16
        )
    ):
        w = w.iloc[:-1]

    return w


# =====================================
# 周线趋势
# =====================================

def weekly_trend(df):
    w = weekly_data(df)

    if len(w) < 20:
        return 0

    ema = w["Close"].ewm(
        span=20,
        adjust=False
    ).mean()

    close = w["Close"].iloc[-1]

    if (
        close > ema.iloc[-1]
        and ema.iloc[-1] > ema.iloc[-2]
    ):
        return 1

    if (
        close < ema.iloc[-1]
        and ema.iloc[-1] < ema.iloc[-2]
    ):
        return -1

    return 0


# =====================================
# ATR 波动率
# =====================================

def atr_value(df):
    previous = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous).abs(),
        (df["Low"] - previous).abs()
    ], axis=1).max(axis=1)

    return float(
        tr.rolling(14).mean().iloc[-2]
    )


# =====================================
# 信号及盈亏比
# =====================================

def make_signal(
    name, direction, entry,
    stop, target, volume_ratio
):
    risk = direction * (entry - stop)
    reward = direction * (target - entry)

    if risk <= 0 or reward <= 0:
        return None

    rr = reward / risk

    if rr < MIN_RR:
        return None

    return {
        "pattern": name,
        "direction": direction,
        "entry": round(entry, 2),
        "stop": round(stop, 2),
        "target": round(target, 2),
        "rr": round(rr, 2),
        "volume": round(volume_ratio, 2)
    }


# =====================================
# 四大形态识别
# =====================================

def detect_patterns(df, trend):
    if len(df) < 65:
        return []

    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    o = df["Open"].to_numpy(dtype=float)
    v = df["Volume"].to_numpy(dtype=float)

    n = len(df)
    entry = c[-1]
    atr = atr_value(df)
    avg_volume = np.mean(v[-21:-1])

    if avg_volume <= 0 or atr <= 0:
        return []

    vr = v[-1] / avg_volume


    signals = []

    def add(name, direction, stop, target):
        if vr < VOL_RATIO:
            return
        if direction != trend and not (name.startswith("W底") or "射击之星" in name or "对称" in name):
            return

        signal = make_signal(
            name, direction, entry,
            stop, target, vr
        )

        if signal:
            signals.append(signal)

    def early(name, direction, anchor, stop=None, target=None):
        # Compare previous bar as well as persistent state to suppress repeats.
        signals.append(dict(pattern=name, direction=direction, entry=round(entry,2),
            stop=None if stop is None else round(stop,2),
            target=None if target is None else round(target,2), rr=None,
            volume=round(vr,2), stage="提前预警", anchor=str(df.index[anchor].date())))

    # ---------------------------------
    # 1. 牛旗形态
    # ---------------------------------

    for length in range(5, 16):
        end = n - 1
        start = end - length

        pole_start = start - 10

        pole_low = np.min(
            l[pole_start:start]
        )

        pole_high = h[start]

        pole_height = pole_high - pole_low

        if pole_low <= 0:
            continue

        if pole_height / pole_low < 0.10:
            continue

        flag_h = h[start:end]
        flag_l = l[start:end]

        x = np.arange(length)

        sh, ih = np.polyfit(x, flag_h, 1)
        sl, il = np.polyfit(x, flag_l, 1)

        if sh >= 0 or sl >= 0:
            continue

        if abs(sh-sl) > 0.35 * atr:
            continue

        retracement = (
            pole_high - np.min(flag_l)
        )

        if not (
            0.10 * pole_height
            <= retracement
            <= 0.50 * pole_height
        ):
            continue

        if (
            np.mean(v[start:end])
            >= np.mean(v[pole_start:start])
        ):
            continue

        resistance = sh * length + ih
        prev_resistance = (
            sh * (length-1) + ih
        )

        if trend == 1 and 0 <= resistance-entry <= 0.5*atr and entry > c[-2] and entry >= sl*length+il:
            early("牛旗", 1, start, resistance-atr, resistance+pole_height)
            break

        if (
            entry > resistance
            and c[-2] <= prev_resistance
        ):
            stop = resistance - atr
            target = resistance + pole_height

            add(
                "牛旗突破",
                1, stop, target
            )
            break

    # ---------------------------------
    # 2. 三类三角形
    # ---------------------------------
    for length in [20, 30, 40, 50]:
        hh, ll = h[-length-1:-1], l[-length-1:-1]
        p = find_peaks(hh, distance=4)[0][-3:]
        t = find_peaks(-ll, distance=4)[0][-3:]
        if len(p)<2 or len(t)<2: continue
        sh, ih = np.polyfit(p, hh[p], 1)
        sl, il = np.polyfit(t, ll[t], 1)
        flat_h = np.ptp(hh[p]) <= 0.015*np.mean(hh[p])
        flat_l = np.ptp(ll[t]) <= 0.015*np.mean(ll[t])
        if flat_h and sl>0 and not flat_l:
            sh, ih, name, direction = 0., np.mean(hh[p]), "上升三角形", 1
        elif flat_l and sh<0 and not flat_h:
            sl, il, name, direction = 0., np.mean(ll[t]), "下降三角形", -1
        elif sh<0 and sl>0 and not flat_h and not flat_l:
            name, direction = "对称三角形", 0
        else: continue
        if sl<=sh: continue
        start = min(p[0],t[0]); apex = (ih-il)/(sl-sh)
        height = (sh-sl)*start+ih-il
        upper, lower = sh*length+ih, sl*length+il
        if height<=2*atr or upper<=lower or apex<=length: continue
        x = np.arange(start,length)
        if np.any(c[n-length-1+start:n-1] > sh*x+ih+0.5*atr) or np.any(c[n-length-1+start:n-1] < sl*x+il-0.5*atr): continue
        if lower<=entry<=upper and (length-start)/(apex-start)>=0.8 and 0<apex-length<=3:
            early(name,direction,n-length-1+start)
            break
        if direction>=0 and entry>upper and c[-2]<=sh*(length-1)+ih:
            add(name+"向上突破",1,upper-atr,upper+height); break
        if direction<=0 and entry<lower and c[-2]>=sl*(length-1)+il:
            add(name+"向下突破",-1,lower+atr,lower-height); break

    # ---------------------------------
    # 3. W底
    # ---------------------------------

    length = min(80, n-1)

    lows = l[-length-1:-1]
    highs = h[-length-1:-1]
    closes = c[-length-1:-1]

    bottoms, _ = find_peaks(
        -lows,
        distance=8,
        prominence=atr
    )

    # Second bottom can be the current bar; no future bars required.
    for b2 in range(n-3,n):
        if l[b2] != min(l[b2-2:]): continue
        for b1 in range(max(5,b2-60),b2-9):
            if l[b1] != min(l[b1-2:b1+3]): continue
            if abs(l[b1]-l[b2])/l[b1]>0.03: continue
            neck=max(h[b1:b2+1]); bottom=min(l[b1],l[b2])
            if neck/bottom<1.08 or max(h[max(0,b1-15):b1])<l[b1]*1.08: continue
            body=abs(c[-1]-o[-1]); span=h[-1]-l[-1]
            reversal=(c[-1]>h[-2] or (span>0 and min(c[-1],o[-1])-l[-1]>=2*max(body,0.01) and c[-1]>=l[-1]+0.6*span) or (c[-1]>o[-1] and c[-2]<o[-2] and o[-1]<=c[-2] and c[-1]>=o[-2]))
            stop=bottom-0.25*atr
            if reversal and v[b2]<=np.mean(v[b2-10:b2]) and entry>stop and (neck-entry)/(entry-stop)>=MIN_RR:
                early("W底",1,b1,stop,neck); break
        else: continue
        break
    found = False

    for j in range(
        len(bottoms)-1, 0, -1
    ):
        b2 = bottoms[j]

        for i in range(j-1, -1, -1):
            b1 = bottoms[i]

            gap = b2-b1

            if not 10 <= gap <= 60:
                continue

            low1 = lows[b1]
            low2 = lows[b2]

            if low1 <= 0:
                continue

            if (
                abs(low1-low2)/low1
                > 0.03
            ):
                continue

            if b1 < 5:
                continue

            if (
                np.max(
                    highs[max(0,b1-15):b1]
                ) < low1 * 1.08
            ):
                continue

            neckline = np.max(
                highs[b1:b2+1]
            )

            bottom = min(low1, low2)
            height = neckline-bottom

            if height/bottom < 0.08:
                continue

            if np.min(
                lows[b2:]
            ) < bottom-0.25*atr:
                continue

            if np.any(
                closes[b2+1:] > neckline
            ):
                continue

            if (
                entry > neckline
                and c[-2] <= neckline
            ):
                stop = neckline-atr
                target = neckline+height

                add(
                    "W底颈线突破",
                    1, stop, target
                )

                found = True
                break

        if found:
            break

    # ---------------------------------
    # 4. 二次上涨射击之星
    # ---------------------------------

    for k in (n-1, n-2):

        body = abs(c[k]-o[k])
        upper = h[k]-max(c[k],o[k])
        lower = min(c[k],o[k])-l[k]
        total = h[k]-l[k]

        shooting_star = (
            total >= 0.8*atr
            and upper >= 2*max(body,0.01)
            and upper >= 0.55*total
            and lower <= 0.20*total
            and body <= 0.35*total
        )

        if shooting_star:
            start = k-30
            hh = h[start:k]
            ll = l[start:k]

            peaks, _ = find_peaks(
                hh, distance=5
            )

            troughs, _ = find_peaks(
                -ll, distance=5
            )

            for peak in reversed(peaks):
                between = troughs[
                    troughs > peak
                ]

                if not len(between):
                    continue

                trough = between[
                    np.argmin(ll[between])
                ]

                first_high = hh[peak]
                pullback_low = ll[trough]

                first_low = np.min(
                    ll[:peak+1]
                )

                if first_low <= 0:
                    continue

                first_rally = (
                    first_high/first_low-1
                )

                pullback = (
                    first_high-pullback_low
                )

                second_rally = (
                    h[k]-pullback_low
                )

                if (
                    first_rally >= 0.05
                    and pullback >= atr
                    and second_rally >= 2*atr
                    and h[k] >= 0.98*first_high
                    and (k == n-1 or entry < l[k])
                ):
                    stop = max(
                        h[k], first_high
                    ) + 0.1*atr

                    target = pullback_low

                    if k == n-1:
                        early("二次上涨射击之星", -1, k, stop, target)
                    else:
                        add("二次上涨射击之星", -1, stop, target)
                    break

    return signals


# =====================================
# 报警格式
# =====================================

STATE = Path("scanner_state.json")
try:
    seen = json.loads(STATE.read_text()) if STATE.exists() else {}
except (ValueError, OSError):
    seen = {}

def send_signal(symbol, period, signal):
    stage = signal.get("stage", "突破确认")
    key = "|".join([symbol,period,signal["pattern"],stage])
    today = NOW.date().isoformat()
    previous = seen.get(key, {})
    # A cooldown also handles small shifts in fitted shape anchors.
    days = 21 if period == "周线" else 7
    if previous and (NOW.date()-datetime.fromisoformat(previous["date"]).date()).days < days:
        return False

    direction = (
        "做多"
        if signal["direction"] == 1
        else ("做空" if signal["direction"] == -1 else "待突破")
    )

    emoji = (
        "🟢"
        if signal["direction"] == 1
        else ("🔴" if signal["direction"] == -1 else "🟡")
    )

    message = (
        f"{emoji} **{symbol} | {period}**\n"
        f"阶段：{stage}\n"
        f"形态：{signal['pattern']}\n"
        f"方向：{direction}\n"
        f"参考入场：${signal['entry']}\n"
        f"参考止损：{signal['stop'] if signal['stop'] is not None else '待确认'}\n"
        f"理论目标：{signal['target'] if signal['target'] is not None else '待确认'}\n"
        f"理论盈亏比：{signal['rr'] if signal['rr'] is not None else '待确认'}\n"
        f"成交量：{signal['volume']}倍\n"
        f"图表：https://www.tradingview.com/"
        f"chart/?symbol={symbol}\n"
        f"仅为形态筛选信号"
    )

    notify(message)
    seen[key] = {"date": today, "anchor": signal.get("anchor", today)}
    STATE.write_text(json.dumps(seen, ensure_ascii=False))
    return True


# =====================================
# 主程序
# =====================================

def main():
    import pandas_market_calendars as mcal

    calendar = mcal.get_calendar("NYSE")

    schedule = calendar.schedule(
        start_date=NOW.date(),
        end_date=NOW.date()
    )

    if schedule.empty:
        print("今日休市")
        return

    close_time = schedule.iloc[0][
        "market_close"
    ]

    if pd.Timestamp(NOW) < (
        close_time + pd.Timedelta(minutes=20)
    ):
        print("尚未完成收盘等待")
        return

    notify(
        "📊 开始美股成交额前800扫描"
    )

    symbols = get_symbols()

    print(
        f"股票池数量：{len(symbols)}"
    )

    rank_data = download_data(
        symbols, "3mo"
    )

    coverage = (
        len(rank_data)/len(symbols)
    )

    if coverage < MIN_COVERAGE:
        raise RuntimeError(
            f"行情覆盖率仅{coverage:.1%}，"
            "排名数据不完整"
        )

    ranking = rank_symbols(rank_data)

    if len(ranking) < TOP_N:
        raise RuntimeError(
            "有效排名不足800只"
        )

    ranking.to_csv(
        "top800.csv",
        index=False
    )

    top_symbols = ranking[
        "symbol"
    ].tolist()

    del rank_data

    history = download_data(
        top_symbols, "2y"
    )

    if len(history) < TOP_N:
        raise RuntimeError(
            f"仅获取{len(history)}只历史行情，"
            "未完成800只扫描"
        )

    # 判断本周是否还有交易日
    friday = NOW.date() + timedelta(
        days=4-NOW.weekday()
    )

    future_sessions = calendar.schedule(
        start_date=NOW.date(),
        end_date=friday
    )

    week_finished = (
        len(future_sessions) == 1
    )

    count = 0
    skipped = []

    for symbol in top_symbols:
        df = history[symbol]

        if (
            df.index[-1].date()
            != NOW.date()
        ):
            skipped.append(symbol)
            continue

        trend = weekly_trend(df)

        # 日线信号
        for signal in detect_patterns(
            df, trend
        ):
            count += int(send_signal(symbol, "日线", signal))

        # 周线仅在本周最后交易日扫描
        if week_finished:
            w = df.resample(
                "W-FRI"
            ).agg({
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum"
            }).dropna()

            if len(w) >= 65:
                ema = w["Close"].ewm(
                    span=20,
                    adjust=False
                ).mean()

                wt = 0

                if (
                    w["Close"].iloc[-2]
                    > ema.iloc[-2]
                    > ema.iloc[-3]
                ):
                    wt = 1

                elif (
                    w["Close"].iloc[-2]
                    < ema.iloc[-2]
                    < ema.iloc[-3]
                ):
                    wt = -1

                for signal in detect_patterns(
                    w, wt
                ):
                    count += int(send_signal(symbol, "周线", signal))

    notify(
        f"扫描结束\n"
        f"排名行情覆盖率：{coverage:.1%}\n"
        f"有效扫描：{TOP_N-len(skipped)}只\n"
        f"数据过期跳过：{len(skipped)}只\n"
        f"符合条件：{count}个信号"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        notify(
            f"⚠️ 扫描失败："
            f"{type(e).__name__}"
        )
        raise
