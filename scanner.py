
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
# V3.0 美股成交额前800 日线周线·长周期三角形/VCP + 全历史长箱体突破
# =====================================

TOP_N = 800
TRIANGLE_ENABLED = False  # 暂停日线/周线三角形；其他形态继续扫描
RANK_DAYS = 20
VOL_RATIO = 1.5
MIN_RR = 2.0
BATCH_SIZE = 80
MIN_COVERAGE = 0.90
DAILY_WINDOWS = (30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 350, 500, 750)
WEEKLY_WINDOWS = (15, 20, 30, 40, 50, 65, 80, 104, 130, 156, 208, 260)
DAILY_MIN_SPAN = 30
WEEKLY_MIN_SPAN = 15
DAILY_FOCUS_SPAN = 60
WEEKLY_FOCUS_SPAN = 26

# 新增形态：用户指定最少30根已完成的横盘K线，不计突破K线。
BOX_MIN_BARS = 30
BOX_MAX_WIDTH = 0.15  # 箱体高低差 / 箱底，最多15%
BOX_TOUCH_BAND = 0.15  # 接近上下沿的区间宽度比例
BOX_MAX_DRIFT = 0.25  # 前后各1/3收盘中位数的差不超过箱体高度25%
# 箱体长度没有人为上限。行情源可提供的完整历史即实际边界。
BOX_HISTORY_PERIOD = "max"

WEBHOOK = os.getenv("DISCORD_WEBHOOK", "")
NY = ZoneInfo("America/New_York")
NOW = datetime.now(NY)
MANUAL_TEST = (os.getenv("GITHUB_EVENT_NAME", "") == "workflow_dispatch"
               or os.getenv("SCANNER_TEST", "") == "1")

# =====================================
# Discord 通知
# =====================================

def notify(message):
    if MANUAL_TEST:
        message = f"🧪 【手动测试】行情截至 {NOW.date():%Y-%m-%d}\n" + message
    print(message, flush=True)

    if not WEBHOOK:
        return

    for i in range(0, len(message), 1800):
        payload = {
            "content": message[i:i+1800],
            "allowed_mentions": {"parse": []}, "flags": 4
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

                        # NOW is the selected completed session in test mode.
                        # Always exclude subsequent/unfinished daily bars.
                        df = df[df.index.date <= NOW.date()]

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

def completed_week_info(calendar, scan_date):
    """Use the actual NYSE calendar, including shortened holiday weeks.
    Return (Friday label, final trading session) of the latest completed week.
    """
    friday = scan_date + timedelta(days=4-scan_date.weekday())
    sessions = calendar.schedule(start_date=scan_date-timedelta(days=28), end_date=friday)
    dates = pd.DatetimeIndex(sessions.index).normalize()
    weeks = {}
    for stamp in dates:
        label = stamp.date() + timedelta(days=4-stamp.weekday())
        weeks[label] = stamp.date()
    completed = [(label, last) for label, last in weeks.items() if last <= scan_date]
    return max(completed, default=(None, None))


def weekly_data(df, completed_label):
    """Aggregate daily bars, retaining only already-completed trading weeks."""
    w = df.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }).dropna()
    if completed_label is None:
        return w.iloc[:0]
    return w[w.index.date <= completed_label]


def weekly_trend(df, completed_label):
    w = weekly_data(df, completed_label)
    if len(w) < 20:
        return 0
    ema = w["Close"].ewm(span=20, adjust=False).mean()
    close = w["Close"].iloc[-1]
    if close > ema.iloc[-1] and ema.iloc[-1] > ema.iloc[-2]:
        return 1
    if close < ema.iloc[-1] and ema.iloc[-1] < ema.iloc[-2]:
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
# 三角形专用识别
# =====================================

def detect_vcp(df, trend):
    """Three completed contractions; use only bars before the alert bar for fitting."""
    if len(df) < 65:
        return []
    h, l, c, v = (df[k].to_numpy(dtype=float) for k in ("High", "Low", "Close", "Volume"))
    n = len(df)
    atr = atr_value(df)
    avg = np.mean(v[-21:-1])
    if not np.isfinite(atr) or atr <= 0 or avg <= 0 or trend != 1:
        return []
    vr = v[-1] / avg
    for length in (40, 60, 80, 120):
        if n <= length:
            continue
        base = n-length-1
        hh, ll = h[base:-1], l[base:-1]
        peaks = find_peaks(hh, distance=3, prominence=0.6*atr)[0]
        troughs = find_peaks(-ll, distance=3, prominence=0.6*atr)[0]
        # Alternate each peak with the deepest trough before the next peak.
        pairs = []
        for j, peak in enumerate(peaks):
            end = peaks[j+1] if j+1 < len(peaks) else length
            ts = troughs[(troughs > peak) & (troughs < end)]
            if len(ts):
                pairs.append((int(peak), int(ts[np.argmin(ll[ts])])) )
        if len(pairs) < 3:
            continue
        pairs = pairs[-3:]
        pp, tt = map(np.array, zip(*pairs))
        depths = (hh[pp]-ll[tt])/hh[pp]
        if not (depths[0] >= .08 and depths[1] <= .75*depths[0]
                and depths[2] <= .75*depths[1] and .005 <= depths[2] <= .06):
            continue
        if not np.all(np.diff(ll[tt]) > 0):
            continue
        pivot = float(np.max(hh[pp]))
        if np.ptp(hh[pp]) > .05*pivot or length-tt[-1] > 8:
            continue
        vols = [np.mean(v[base+a:base+b+1]) for a,b in pairs]
        if not (vols[2] < vols[1] < vols[0] and vols[2] <= .8*avg):
            continue
        if np.any(c[base+pp[0]:-1] > pivot) or np.min(l[base+tt[-1]+1:]) < ll[tt[-1]]-.25*atr:
            continue
        entry = c[-1]
        stop = float(ll[tt[-1]]-.1*atr)
        target = float(pivot + hh[pp[0]]-ll[tt[0]])
        geometry = dict(kind="vcp", base=base, start=int(pp[0]), length=length,
                        peaks=pp.tolist(), troughs=tt.tolist(), pivot=pivot,
                        depths=depths.tolist(), upper=pivot, lower=float(ll[tt[-1]]))
        if 0 <= pivot-entry <= min(atr, .03*pivot) and entry > c[-2] and vr <= 1.2:
            signal = dict(pattern="VCP波动收缩", direction=1, entry=round(entry,2),
                          stop=None, target=None, rr=None, volume=round(vr,2), stage="提前预警")
        elif entry > pivot and c[-2] <= pivot and vr >= VOL_RATIO:
            signal = make_signal("VCP波动收缩向上突破", 1, entry, stop, target, vr)
            if signal is None:
                continue
        else:
            continue
        signal.update(geometry=geometry, anchor=str(df.index[base+pp[0]].date()))
        return [signal]
    return []


def detect_second_shooting_star(df):
    """Completed candles only: first rise, pullback, second rise, shooting star."""
    if len(df) < 25:
        return []
    out = []
    o,h,l,c,v = (df[k].to_numpy(dtype=float) for k in ("Open","High","Low","Close","Volume"))
    for j in (len(df)-1, len(df)-2):
        if j < 24 or not np.isfinite([o[j],h[j],l[j],c[j]]).all():
            continue
        span = h[j]-l[j]
        body = abs(c[j]-o[j])
        upper = h[j]-max(o[j],c[j])
        lower = min(o[j],c[j])-l[j]
        if span <= 0 or body > .35*span or upper < max(2*body,.60*span) or lower > .15*span:
            continue
        base = max(0,j-60)
        if not np.isfinite(h[base:j+1]).all() or not np.isfinite(l[base:j+1]).all():
            continue
        peaks = find_peaks(h[base:j], distance=3)[0]+base
        match = None
        for p in reversed(peaks):
            if p-base < 3 or j-p < 5:
                continue
            a = base+int(np.argmin(l[base:p]))
            b = p+1+int(np.argmin(l[p+1:j]))
            if b-p < 2 or j-b < 2 or l[a]<=0 or l[b]<=0:
                continue
            if h[p]/l[a]-1 < .08 or (h[p]-l[b])/h[p] < .04:
                continue
            if h[j]/l[b]-1 < .05 or h[j] < .95*h[p]:
                continue
            if h[j] < max(h[b:j])*.995 or l[b] <= l[a]:
                continue
            match = (a,int(p),b)
            break
        if match is None:
            continue
        confirmed = j == len(df)-2
        if confirmed and (not np.isfinite(l[-1]) or l[-1]>=l[j] or h[-1]>=h[j]):
            continue
        a,p,b = match
        avg = np.mean(v[j-20:j])
        vr = round(float(v[j]/avg),2) if np.isfinite(avg) and avg>0 and np.isfinite(v[j]) else None
        out.append(dict(pattern="二次上涨射击之星", direction=-1,
                        stage="跌破确认" if confirmed else "形态预警",
                        entry=float(l[j]),stop=float(max(h[j],h[p])),target=None,rr=None,volume=vr,
                        anchor=str(df.index[j].date()),
                        geometry=dict(kind="shooting_star",base=a,start=0,length=len(df)-1-a,
                                      points=[a,p,b,j],star=j)))
    return out


def detect_box_breakout(df):
    """最长合格箱体：至少30根完整K线，突破K线不参与拟合。
    没有最长根数限制。宽度、触边、横向漂移等原有质量规则不变。
    """
    n = len(df)
    if n <= BOX_MIN_BARS:
        return []
    h,l,c,v = (df[k].to_numpy(dtype=float) for k in ("High","Low","Close","Volume"))
    if not np.isfinite(c[-1]):
        return []
    avg = np.mean(v[-21:-1])
    vr = round(float(v[-1]/avg),2) if np.isfinite(avg) and avg>0 else None
    # 从突破前一根向过去累积边界，O(n)预筛选全部长度。
    # 再按最长优先检验原始几何条件，不限制形态根数。
    valid = np.logical_and.reduce((np.isfinite(h[:-1]), np.isfinite(l[:-1]), np.isfinite(c[:-1])))
    suffix_valid = np.logical_and.accumulate(valid[::-1])[::-1]
    upper_all = np.maximum.accumulate(h[:-1][::-1])[::-1]
    lower_all = np.minimum.accumulate(l[:-1][::-1])[::-1]
    widths = upper_all-lower_all
    up = (c[-1]>upper_all) & (c[-2]<=upper_all)
    down = (c[-1]<lower_all) & (c[-2]>=lower_all)
    # Never divide by invalid/zero lower price.
    eligible = (suffix_valid & (lower_all>0) & (widths>0)
                & (widths<=BOX_MAX_WIDTH*lower_all)
                & (up|down) & ((n-1-np.arange(n-1))>=BOX_MIN_BARS))
    for base in np.flatnonzero(eligible):
        length=n-1-base
        hh,ll,cc=h[base:-1],l[base:-1],c[base:-1]
        upper,lower=float(upper_all[base]),float(lower_all[base])
        width=upper-lower
        direction=1 if up[base] else -1
        near_high=np.flatnonzero(hh>=upper-width*BOX_TOUCH_BAND)
        near_low=np.flatnonzero(ll<=lower+width*BOX_TOUCH_BAND)
        if (len(near_high)<2 or len(near_low)<2 or
                near_high[-1]-near_high[0]<5 or near_low[-1]-near_low[0]<5):
            continue
        third=length//3
        if abs(np.median(cc[:third])-np.median(cc[-third:]))>BOX_MAX_DRIFT*width:
            continue
        mid=length//2
        if not (near_high[0]<mid<=near_high[-1] and near_low[0]<mid<=near_low[-1]):
            continue
        return [dict(pattern="横盘向上突破" if direction==1 else "横盘向下突破",
                     direction=direction,entry=round(float(c[-1]),2),stop=None,target=None,rr=None,
                     volume=vr,stage="突破确认",
                     anchor=str(df.index[base].date()),
                     geometry=dict(kind="box",base=int(base),start=0,length=int(length),
                                   upper=upper,lower=lower,width_pct=width/lower))]
    return []


def triangle_distances(length):
    # Multi-scale search: finer pivots plus coarser, major swing pivots.
    # Long windows use proportionate spacing to avoid thousands of noisy
    # intrawindow pivot pairs; the original distances remain for short windows.
    fine = max(4, length // 50)
    return tuple(sorted({fine, max(fine, length // 12), max(fine, length // 8),
                         max(fine, length // 6)}))


def alternating_count(peaks, troughs):
    """Number of alternating high/low touches, ignoring ambiguous same bars."""
    p, t = set(map(int, peaks)), set(map(int, troughs))
    last, count = 0, 0
    for x in sorted(p ^ t):
        side = 1 if x in p else -1
        if side != last:
            count += 1
            last = side
    return count


def line_candidates(pivots, values, closes, atr, upper, min_span):
    """Fit potential boundaries from the entire pivot set, not the latest 3.
    Only use pre-signal-bar data. Each boundary must have two or more distinct
    confirmed touches and must contain all subsequent historical closes within
    the original 0.5 ATR tolerance. Vectorized pair generation; cap per kind.
    """
    if len(pivots) < 2:
        return []
    x = np.asarray(pivots, dtype=int)
    y = values[x]
    i, j = np.triu_indices(len(x), 1)
    enough = x[j] - x[i] >= max(3, int(np.ceil(0.30 * (min_span - 1))))
    i, j = i[enough], j[enough]
    if not len(i):
        return []

    slopes = (y[j] - y[i]) / (x[j] - x[i])
    # Keep the original 1.5% rule for horizontal boundaries.
    flat = np.abs(y[j] - y[i]) <= 0.015 * (y[i] + y[j]) / 2
    valid = flat | (slopes < 0 if upper else slopes > 0)
    i, j, flat, slopes = i[valid], j[valid], flat[valid], slopes[valid]
    if not len(i):
        return []
    slopes = np.where(flat, 0.0, slopes)
    intercepts = np.where(flat, (y[i] + y[j]) / 2, y[i] - slopes * x[i])
    tolerance = 0.5 * atr

    errors = np.abs(slopes[:, None] * x[None, :] + intercepts[:, None] - y)
    touches = errors <= tolerance
    rows = np.arange(len(i))
    # Both original anchors must really touch their fitted line.
    keep = touches[rows, i] & touches[rows, j]
    slopes, intercepts, flat = slopes[keep], intercepts[keep], flat[keep]
    touches, errors = touches[keep], errors[keep]
    if not len(slopes):
        return []

    first = np.argmax(touches, axis=1)
    last = len(x) - 1 - np.argmax(touches[:, ::-1], axis=1)
    starts, ends = x[first], x[last]
    count = touches.sum(axis=1)
    extent = ends - starts
    positions = np.arange(len(closes))
    boundary = slopes[:, None] * positions + intercepts[:, None]
    bad = (closes[None, :] > boundary + tolerance if upper
           else closes[None, :] < boundary - tolerance)
    historical_ok = ~np.any(bad & (positions[None, :] >= starts[:, None]), axis=1)
    mean_error = (errors * touches).sum(axis=1) / np.maximum(count, 1)

    # Keep a bounded, diverse set of sloping and flat lines. The search still
    # evaluates every eligible pair before ranking; this cap keeps 800 symbols practical.
    out = []
    for kind in (False, True):
        candidates = np.flatnonzero(historical_ok & (flat == kind))
        if not len(candidates):
            continue
        order = sorted(candidates, key=lambda k: (extent[k], count[k], -mean_error[k]),
                       reverse=True)
        chosen = []
        for k in order:
            slope, intercept = float(slopes[k]), float(intercepts[k])
            # Collapse nearly identical boundaries, not distinct swing structures.
            if any(abs((slope - a) * len(closes) + intercept - b) <= 0.10 * atr
                   and abs(intercept - b) <= 0.15 * atr
                   and abs(int(starts[k]) - st) <= 2
                   for a, b, st in chosen):
                continue
            chosen.append((slope, intercept, int(starts[k])))
            out.append(dict(slope=slope, intercept=intercept, flat=bool(kind),
                            points=x[touches[k]], start=int(starts[k]),
                            end=int(ends[k]), error=float(mean_error[k])))
            if len(chosen) >= 8:
                break
    return out


def detect_patterns(df, trend, weekly=False, stats=None, symbol=None, include_vcp=True):
    """Find long, valid triangles; rank alerts by actual shape span.
    Stats count geometric candidates even if no strict alert is triggered.
    """
    if stats is not None:
        stats["checked"] += 1
    # Weekly ATR and the previous 20-week volume average need 22 bars,
    # not 65. Daily retains the original history requirement.
    if len(df) < (22 if weekly else 65):
        if stats is not None:
            stats["short_history"] += 1
        return []

    h, l, c, v = (df[k].to_numpy(dtype=float) for k in ("High", "Low", "Close", "Volume"))
    n = len(df)
    entry = c[-1]
    atr = atr_value(df)
    avg_volume = np.mean(v[-21:-1])
    if (not np.isfinite(atr) or atr <= 0 or not np.isfinite(avg_volume)
            or avg_volume <= 0):
        if stats is not None:
            stats["invalid_data"] += 1
        return []
    vr = v[-1] / avg_volume
    if not np.isfinite(vr):
        if stats is not None:
            stats["invalid_data"] += 1
        return []

    best_signal, best_rank = None, None
    best_geometry, best_geometry_rank = None, None
    windows = WEEKLY_WINDOWS if weekly else DAILY_WINDOWS
    min_span = WEEKLY_MIN_SPAN if weekly else DAILY_MIN_SPAN
    focus_span = WEEKLY_FOCUS_SPAN if weekly else DAILY_FOCUS_SPAN

    # Include the longest available partial window for young listings.
    windows = sorted(set(windows) | {min(n-1, max(windows))})
    # The signal bar never participates in fitting, peak detection, or ATR.
    for length in windows:
        if length < min_span:
            continue
        if n <= length:
            continue
        base = n - length - 1
        hh, ll, closes = h[base:-1], l[base:-1], c[base:-1]
        x = np.arange(length)
        # Deduplicate repeated pivot sets and line pairs within this window.
        used_pivots, used_pairs = set(), set()
        for distance in triangle_distances(length):
            p_all = find_peaks(hh, distance=distance)[0]
            t_all = find_peaks(-ll, distance=distance)[0]
            pivot_key = (tuple(p_all), tuple(t_all))
            if pivot_key in used_pivots or len(p_all) < 2 or len(t_all) < 2:
                continue
            used_pivots.add(pivot_key)
            uppers = line_candidates(p_all, hh, closes, atr, True, min_span)
            lowers = line_candidates(t_all, ll, closes, atr, False, min_span)

            for u in uppers:
                sh, ih, p = u["slope"], u["intercept"], u["points"]
                for dline in lowers:
                    sl, il, t = dline["slope"], dline["intercept"], dline["points"]
                    if sl <= sh or (u["flat"] and dline["flat"]):
                        continue
                    key = (round(sh, 10), round(ih, 8), round(sl, 10), round(il, 8),
                           tuple(p), tuple(t))
                    if key in used_pairs:
                        continue
                    used_pairs.add(key)

                    start = min(u["start"], dline["start"])
                    span = length - start
                    # Real geometric length (not the selected lookback window).
                    if span + 1 < min_span:
                        continue
                    # Both boundaries must belong to the same meaningful
                    # structure, rather than a long line plus a tiny inner line.
                    if (abs(u["start"] - dline["start"]) > 0.45 * span
                            or min(u["end"] - u["start"],
                                   dline["end"] - dline["start"]) < 0.35 * span
                            or length - max(u["end"], dline["end"]) > 0.40 * span
                            or length - min(u["end"], dline["end"]) > 0.65 * span):
                        continue

                    if u["flat"]:
                        name, direction = "上升三角形", 1
                    elif dline["flat"]:
                        name, direction = "下降三角形", -1
                    else:
                        name, direction = "对称三角形", 0

                    apex = (ih-il)/(sl-sh)
                    height = (sh-sl)*start+ih-il
                    upper, lower = sh*length+ih, sl*length+il
                    if height <= 2*atr or upper <= lower or apex <= length:
                        continue
                    # Validate both sides from the common shape start.
                    if (np.any(closes[start:] > sh*x[start:]+ih+0.5*atr)
                            or np.any(closes[start:] < sl*x[start:]+il-0.5*atr)):
                        continue
                    alt = alternating_count(p, t)
                    if alt < 4:
                        continue
                    full = len(p) >= 3 and len(t) >= 3 and alt >= 6
                    progress = span/(apex-start)

                    geometry = dict(base=base, start=start, apex=float(apex),
                                    sh=sh, ih=ih, sl=sl, il=il,
                                    peaks=p.tolist(), troughs=t.tolist(), length=length,
                                    upper=float(upper), lower=float(lower),
                                    distance=distance, alternations=alt,
                                    full_three_wave=bool(full), progress=float(progress))
                    # Larger actual span wins; complete three-wave shape and
                    # alternating touches break ties. Do not favor a short
                    # inner six-touch structure over a valid larger triangle.
                    rank = (span, int(full), alt, -(u["error"]+dline["error"])/atr,
                            -length, -distance)

                    if best_geometry_rank is None or rank > best_geometry_rank:
                        best_geometry_rank = rank
                        best_geometry = geometry

                    signal = None
                    # Retain V2.6.1's exact alert progress/time, volume, trend,
                    # and theoretical reward/risk thresholds.
                    early = lower <= entry <= upper and progress >= 0.8 and 0 < apex-length <= 3
                    if early:
                        signal = dict(pattern=name, direction=direction, entry=round(entry,2),
                                      stop=None, target=None, rr=None, volume=round(vr,2),
                                      stage="提前预警")
                    else:
                        up = direction >= 0 and entry > upper and c[-2] <= sh*(length-1)+ih
                        dn = direction <= 0 and entry < lower and c[-2] >= sl*(length-1)+il
                        if (up or dn) and vr >= VOL_RATIO:
                            d = 1 if up else -1
                            if direction == 0 or d == trend:
                                stop = upper-atr if up else lower+atr
                                target = upper+height if up else lower-height
                                signal = make_signal(name+("向上突破" if up else "向下突破"),
                                                     d, entry, stop, target, vr)
                    if signal is not None and (best_rank is None or rank > best_rank):
                        signal.update(geometry=geometry, anchor=str(df.index[base+start].date()))
                        best_signal, best_rank = signal, rank

    if stats is not None and best_geometry is not None:
        stats["geometry"] += 1
        actual = best_geometry["length"] - best_geometry["start"] + 1
        if actual >= focus_span:
            stats["large"] += 1
        if best_signal is None:
            stats["waiting"] += 1
        else:
            stage = best_signal.get("stage", "突破确认")
            stats["early" if stage == "提前预警" else "breakout"] += 1
            selected = best_signal["geometry"]["length"] - best_signal["geometry"]["start"] + 1
            if selected >= focus_span:
                stats["large_alert"] += 1
        if symbol:
            stats["examples"].append((actual, symbol, best_geometry["progress"],
                                      best_geometry["apex"]-best_geometry["length"],
                                      best_signal is not None and best_signal['geometry'] is best_geometry))

    # Preserve VCP as the secondary pattern; its algorithm stays unchanged.
    return ([best_signal] if best_signal is not None else []) + (detect_vcp(df, trend) if include_vcp else [])


# =====================================
# 报警格式
# =====================================

STATE = Path("scanner_state.json")
try:
    seen = json.loads(STATE.read_text()) if STATE.exists() else {}
except (ValueError, OSError) as exc:
    raise RuntimeError("scanner_state.json 无法读取，停止以免覆盖历史") from exc

# =====================================
# 15/21 trading-session directional outcome tracking (not a trading backtest).
# Uses existing persisted scanner_state.json so the workflow need not change.
# =====================================
DIRECTION_STATE_KEY = "__direction_tracking_v1__"
HORIZONS = (15, 21)


def direction_records():
    records = seen.setdefault(DIRECTION_STATE_KEY, {})
    if not isinstance(records, dict):
        raise ValueError("方向跟踪记录格式不正确")
    return records


def save_state():
    tmp = STATE.with_name(STATE.name + ".tmp")
    tmp.write_text(json.dumps(seen, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(STATE)


def direction_family(signal):
    pattern = signal["pattern"]
    return pattern.replace("向上突破", "").replace("向下突破", "")


def record_direction(symbol, period, signal, df):
    # Scheduled notifications only; manual replay does not pollute statistics.
    if MANUAL_TEST or not WEBHOOK:
        return
    stage = signal.get("stage", "突破确认")
    day = NOW.date().isoformat()  # actual completed session, even on holiday-shortened weeks
    bias = int(signal["direction"])
    close = float(df["Close"].iloc[-1])
    if not np.isfinite(close) or close <= 0:
        return
    family = direction_family(signal)
    key = "|".join((symbol, period, family, stage, str(bias), day))
    direction_records().setdefault(key, dict(
        symbol=symbol, period=period, family=family, stage=stage,
        direction=bias, signal_date=day, signal_close=close, outcomes={}))


def refresh_direction(history, calendar):
    records = direction_records()
    pending = [r for r in records.values() if r["direction"] in (-1, 1)
               and any(str(h) not in r["outcomes"] for h in HORIZONS)]
    if not pending:
        return
    # Even if the original symbol drops out of the current top 800, continue
    # observing the original cohort. Never substitute another trading day's close.
    missing = sorted({r["symbol"] for r in pending if r["symbol"] not in history})
    extra = download_data(missing, "max") if missing else {}
    start = min(pd.Timestamp(r["signal_date"]) for r in pending)
    sessions = pd.DatetimeIndex(calendar.schedule(start_date=start.date(),
                          end_date=NOW.date()).index).tz_localize(None).normalize()
    dates = {}
    for r in pending:
        day = pd.Timestamp(r["signal_date"])
        if day not in dates:
            dates[day] = sessions[sessions > day]
        future = dates[day]
        df = history.get(r["symbol"], extra.get(r["symbol"]))
        if df is None or df.empty:
            continue
        for h in HORIZONS:
            k = str(h)
            if k in r["outcomes"] or len(future) < h:
                continue
            maturity = future[h-1]
            if maturity not in df.index:
                continue   # missing price is not a loss and remains unscored
            price = float(df.loc[maturity, "Close"])
            # Yahoo can restate historical prices following a split. Compare
            # both dates on the same current historical price scale; retain
            # the original alert price separately for audit.
            if day not in df.index:
                continue
            baseline = float(df.loc[day, "Close"])
            if not np.isfinite(price) or price <= 0 or not np.isfinite(baseline) or baseline <= 0:
                continue
            change = (price/baseline-1)*100
            signed = change*r["direction"]
            result = "win" if signed>1e-9 else ("loss" if signed< -1e-9 else "flat")
            r["outcomes"][k] = {"date":maturity.date().isoformat(), "close":price,
                               "comparable_signal_close":baseline,
                               "signed_return_pct":round(signed,6), "result":result}
    if not MANUAL_TEST:
        save_state()


def direction_report():
    records = list(direction_records().values())
    directed = [r for r in records if r["direction"] in (-1,1)]
    neutral = len(records)-len(directed)
    lines = ["📈 **V3.0 方向胜率跟踪**",
             "按信号收盘价至第15/21个美股交易日收盘价比较；周线也用交易日。",
             f"累计方向样本：{len(directed)}条 | 无方向预警：{neutral}条（不计胜率）",
             "上涨方向看涨、下跌方向看跌；持平不算赢；未到期或缺数据不计分母。"]
    def summarize(rows, h):
        done = [r["outcomes"][str(h)] for r in rows if str(h) in r["outcomes"]]
        wins = sum(x["result"]=="win" for x in done)
        flat = sum(x["result"]=="flat" for x in done)
        pct = f"{wins/len(done):.1%}" if done else "暂无成熟样本"
        return f"{pct}（{wins}/{len(done)}，观察中/缺数据{len(rows)-len(done)}，持平{flat}）"
    for period in ("日线","周线"):
        subset = [r for r in directed if r["period"]==period]
        lines.append(f"【{period}】")
        for stage in ("提前预警","突破确认","形态预警","跌破确认"):
            rows = [r for r in subset if r["stage"]==stage]
            if not rows:
                continue
            lines.append(f"{stage}合计 | 15日：{summarize(rows,15)} | 约1月：{summarize(rows,21)}")
            for family, bias in sorted({(r["family"],r["direction"]) for r in rows}):
                group = [r for r in rows if r["family"]==family and r["direction"]==bias]
                lines.append(f"{family} | {stage} | {'看涨' if bias==1 else '看跌'}")
                lines.append("15日："+summarize(group,15)+"\n约1月(21日)："+summarize(group,21))
        if not subset:
            lines.append("暂无正式方向信号")
    lines.append("仅为标的方向命中率，不含交易成本、止损、期权价格或收益；不同阶段分开统计。自新版正式报警起积累。")
    return "\n".join(lines)


def notify_direction_report():
    message = direction_report()
    # Reuse the original channel unless a separate tracking webhook was already configured.
    global WEBHOOK
    original = WEBHOOK
    try:
        WEBHOOK = os.getenv("DISCORD_TRACK_WEBHOOK", "") or original
        notify(message)
    finally:
        WEBHOOK = original


def chart_png(symbol, period, df, signal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    g = signal["geometry"]
    base, start, length = g["base"], g["start"], g["length"]
    left = max(0, base + start - 8)
    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="#101827")
    try:
        ax.set_facecolor("#101827")
        if g.get("kind") == "box":
            # Draw every candle, even for multi-year boxes, in two collections.
            from matplotlib.collections import PolyCollection
            bars = df.iloc[left:]
            xs = np.arange(left, len(df))
            oo,hh,ll,cc = (bars[k].to_numpy(dtype=float) for k in ("Open","High","Low","Close"))
            colors = np.where(cc>=oo,"#26b69a","#ef5350")
            bottom=np.minimum(oo,cc)
            top=bottom+np.maximum(np.abs(cc-oo),1e-8)
            verts=np.stack([np.column_stack((xs-.3,bottom)),
                            np.column_stack((xs+.3,bottom)),
                            np.column_stack((xs+.3,top)),
                            np.column_stack((xs-.3,top))],axis=1)
            ax.vlines(xs,ll,hh,colors=colors,linewidth=.7)
            ax.add_collection(PolyCollection(verts,facecolors=colors,edgecolors="none"))
            ax.autoscale_view()
        else:
            for i in range(left, len(df)):
                o,h,l,c = df.iloc[i][["Open","High","Low","Close"]]
                color = "#26b69a" if c >= o else "#ef5350"
                ax.vlines(i, l, h, color=color, linewidth=1)
                ax.add_patch(Rectangle((i-.3,min(o,c)),.6,max(abs(c-o),1e-8),color=color))
        if g.get("kind") == "vcp":
            end = length
            ax.hlines(g["pivot"], base+start, base+length, color="#559bff", lw=2, label="Pivot")
            for j,(p,t) in enumerate(zip(g["peaks"],g["troughs"])):
                px,tx=base+p,base+t
                ph,tl=df["High"].iloc[px],df["Low"].iloc[tx]
                ax.plot([px,tx],[ph,tl],color="#559bff",lw=2)
                ax.scatter([px,tx],[ph,tl],facecolors="none",edgecolors="#78c6ff",s=65,zorder=5)
                ax.annotate(f"{g['depths'][j]:.1%}",(tx,tl),color="#eab54b",xytext=(0,-12),textcoords="offset points")
            ax.axvline(base+length,color="#eab54b",ls="--",label="Alert bar")
        elif g.get("kind") == "shooting_star":
            end=length
            pts=g["points"]
            ys=[df["Low"].iloc[pts[0]],df["High"].iloc[pts[1]],df["Low"].iloc[pts[2]],df["High"].iloc[pts[3]]]
            ax.plot(pts,ys,color="#559bff",lw=2,label="Two advances")
            ax.axvline(g["star"],color="#eab54b",ls="--",label="Shooting star")
            ax.axhline(signal["entry"],color="#ef5350",ls=":",label="Trigger low")
        elif g.get("kind") == "box":
            end=length
            for level,label in [(g["upper"],"Resistance"),(g["lower"],"Support")]:
                ax.hlines(level,base,base+length,color="#559bff",lw=2,label=label)
            ax.axvline(base+length,color="#eab54b",ls="--",label="Breakout bar")
        else:
            end = min(g["apex"], length+8)
            x = np.array([start,length])
            for slope, intercept, points, column in [(g["sh"],g["ih"],g["peaks"],"High"),(g["sl"],g["il"],g["troughs"],"Low")]:
                ax.plot(base+x,slope*x+intercept,color="#559bff",lw=2)
                ext=np.array([length,end]); ax.plot(base+ext,slope*ext+intercept,color="#559bff",ls="--")
                ix=np.array(points)+base
                ax.scatter(ix,df[column].iloc[ix],facecolors="none",edgecolors="#78c6ff",s=65,zorder=5)
            ax.axvline(base+length,color="#eab54b",ls="--",label="Alert bar")
            if g["apex"] <= length+8:
                ax.scatter(base+g["apex"],g["sh"]*g["apex"]+g["ih"],color="#eab54b",label="Theoretical apex")
        ticks=np.unique(np.linspace(left,len(df)-1,7,dtype=int))
        ax.set_xticks(ticks, [df.index[i].strftime("%Y-%m-%d") for i in ticks],rotation=20)
        ax.set_xlim(left-1,base+end+1)
        ax.tick_params(colors="#cbd5e1"); ax.grid(alpha=.15)
        ax.set_title(f"{symbol} | {'Daily' if period == '日线' else 'Weekly'} | {df.index[-1]:%Y-%m-%d}",color="white")
        ax.legend(loc="best",facecolor="#e2e8f0")
        fig.tight_layout(); buf=io.BytesIO(); fig.savefig(buf,format="png",dpi=140,facecolor=fig.get_facecolor()); return buf.getvalue()
    finally:
        plt.close(fig)


def notify_chart(message, png):
    if MANUAL_TEST:
        message = f"🧪 【手动测试】行情截至 {NOW.date():%Y-%m-%d}\n" + message
    print(message, flush=True)
    if not WEBHOOK:
        return
    payload={"content":message,"flags":4,"allowed_mentions":{"parse":[]}}
    for attempt in range(3):
        r=requests.post(WEBHOOK,data={"payload_json":json.dumps(payload)},files={"files[0]":("pattern.png",png,"image/png")},timeout=60)
        if r.status_code == 429:
            time.sleep(float(r.json().get("retry_after",3))); continue
        r.raise_for_status(); time.sleep(1); return
    raise RuntimeError("Discord chart upload rate limited")


def send_signal(symbol, period, signal, df):
    stage = signal.get("stage", "突破确认")
    key = "|".join([symbol,period,signal["pattern"],stage])
    today = NOW.date().isoformat()
    previous = seen.get(key, {})
    # A cooldown also handles small shifts in fitted shape anchors.
    days = 21 if period == "周线" else 7
    is_new_pattern = signal["geometry"].get("kind") in ("box", "shooting_star")
    if is_new_pattern:
        key += "|" + (signal.get("anchor", df.index[-1].date().isoformat()) if signal["geometry"].get("kind") == "shooting_star" else df.index[-1].date().isoformat())
        previous = seen.get(key, {})
        if not MANUAL_TEST and previous:
            return False
    if not MANUAL_TEST and previous and (NOW.date()-datetime.fromisoformat(previous["date"]).date()).days < days:
        return False

    direction = {1:"看涨（向上）", -1:"看跌（向下）", 0:"方向待确认（双向观察）"}[signal["direction"]]
    if stage == "提前预警" and signal["direction"] != 0:
        direction += " · 形态倾向，尚未确认突破"

    if signal["geometry"].get("kind") == "box":
        direction = {1:"向上突破",-1:"向下突破",0:"方向未确认"}[signal["direction"]]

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

    g = signal["geometry"]
    if g.get("kind") == "box":
        message = (f"{emoji} **{symbol} | {period}**\n"
                   f"形态：{signal['pattern']}\n方向：{direction}\n"
                   f"收盘价：${signal['entry']}\n"
                   f"成交量：{str(signal['volume'])+'倍' if signal['volume'] is not None else '数据不足'}\n"
                   f"图表：https://www.tradingview.com/chart/?symbol={symbol}\n仅为形态筛选信号")
    message += f"\n信号K线日期：{df.index[-1]:%Y-%m-%d}"
    if g.get("kind") == "shooting_star":
        message = (f"🔴 **{symbol} | {period} | 二次上涨射击之星**\n"
                   f"阶段：{stage} | 射击之星日期：{df.index[g['star']]:%Y-%m-%d}\n"
                   f"参考触发价（星线最低）：${signal['entry']:.4g}\n"
                   f"参考失效位（两次高点较高者）：${signal['stop']:.4g}\n"
                   f"图表：https://www.tradingview.com/chart/?symbol={symbol}\n仅为形态筛选，非成交记录")
    elif g.get("kind") == "vcp":
        message += ("\n三次回调幅度：" + " → ".join(f"{d:.1%}" for d in g["depths"])
                    + f"\n压力位：${g['pivot']:.2f} | 最后收缩低点：${g['lower']:.2f}"
                    + f"\n形态长度：{g['length']-g['start']+1}根K线")
    elif g.get("kind") == "box":
        message += (f"\n横盘长度：{g['length']}根K线（不含突破K线）"
                    f"\n箱体上沿：${g['upper']:.2f} | 下沿：${g['lower']:.2f}"
                    f"\n箱体宽度：{g['width_pct']:.2%}"
                    f" | 价格高度：${g['upper']-g['lower']:.2f}"
                    f"\n箱体日期：{df.index[g['base']]:%Y-%m-%d} 至 {df.index[-2]:%Y-%m-%d}")
    else:
        remaining = g["apex"]-g["length"]
        message += (f"\n形态长度：{g['length']-g['start']+1}根K线"
                    f"\n形态日期：{df.index[g['base']+g['start']]:%Y-%m-%d} 至 {df.index[-1]:%Y-%m-%d}"
                    f"\n识别窗口：{g['length']}根 | 波段间隔：{g['distance']}根"
                    f"\n高点{len(g['peaks'])}个 / 低点{len(g['troughs'])}个 | 交替{g['alternations']}次"
                    f"\n完整三浪：{'是' if g['full_three_wave'] else '否'} | 收敛进度：{g['progress']:.1%}"
                    f"\n当前上轨：${g['upper']:.2f} | 下轨：${g['lower']:.2f}"
                    f"\n距理论交点：{remaining:.2f}根K线")
        import pandas_market_calendars as mcal
        steps = int(np.ceil(remaining))
        if 0 < steps <= 260:
            if period == "周线":
                date = df.index[-1] + pd.Timedelta(weeks=steps)
                message += f"\n预计收口周：{date:%Y-%m-%d}（周五标签）"
            else:
                cal = mcal.get_calendar("NYSE")
                sessions = cal.schedule(start_date=df.index[-1]+pd.Timedelta(days=1), end_date=df.index[-1]+pd.Timedelta(days=steps*3+14))
                if len(sessions)>=steps:
                    message += f"\n预计收口交易日：{sessions.index[steps-1]:%Y-%m-%d}"
    message += ("\n方向跟踪：15个交易日 / 21个交易日（约1个月）"
                if signal["direction"] in (-1, 1) else "\n方向跟踪：未确认方向，暂不计入胜率")
    notify_chart(message, chart_png(symbol, period, df, signal))
    if not MANUAL_TEST:
        record_direction(symbol, period, signal, df)
        seen[key] = {"date": today, "anchor": signal.get("anchor", today)}
        save_state()
    return True


# =====================================
# 主程序
# =====================================

def select_scan_clock(calendar, now, manual):
    """Select the latest fully completed NYSE session for manual replay.
    Scheduled runs retain the existing same-day closing guard."""
    wall = pd.Timestamp(now)
    if manual:
        schedule = calendar.schedule(start_date=now.date()-timedelta(days=14),
                                     end_date=now.date())
        closed = schedule[schedule["market_close"] + pd.Timedelta(minutes=20) <= wall]
        if closed.empty:
            return None, "过去14天没有已结束交易日"
        d = closed.index[-1].date()
        # Normalize to 16:20 ET for existing date-based helpers, even on half days.
        return datetime(d.year, d.month, d.day, 16, 20, tzinfo=NY), ""
    schedule = calendar.schedule(start_date=now.date(), end_date=now.date())
    if schedule.empty:
        return None, "今日休市"
    if wall < schedule.iloc[0]["market_close"] + pd.Timedelta(minutes=20):
        return None, "尚未完成收盘等待"
    return now, ""


def new_stats():
    return dict(checked=0, short_history=0, invalid_data=0, geometry=0, large=0,
                waiting=0, early=0, breakout=0, large_alert=0, examples=[])


def format_stats(period, stats, focus_span):
    unit = "周" if period == "周线" else "日K"
    longest = sorted(stats["examples"], key=lambda a: (-a[0], a[1]))[:5]
    samples = "、".join(f"{s}({span}{unit}, {progress:.0%}, "
                      f"{'达报警' if alert else '未达报警'})"
                      for span, s, progress, remaining, alert in longest)
    return (f"【{period}】检查 {stats['checked']}只 | 历史不足 {stats['short_history']}只"
            f" | 无效波动率/成交量 {stats['invalid_data']}只\n"
            f"有效三角形标的 {stats['geometry']}只（其中≥{focus_span}{unit} {stats['large']}只）\n"
            f"未达报警 {stats['waiting']}只 | 提前预警 {stats['early']}只"
            f" | 突破确认 {stats['breakout']}只（长形态信号 {stats['large_alert']}只）\n"
            f"最长形态示例：{samples or '无'}")


def main():
    global NOW
    import pandas_market_calendars as mcal

    calendar = mcal.get_calendar("NYSE")
    wall_now = NOW
    scan_clock, reason = select_scan_clock(calendar, wall_now, MANUAL_TEST)
    if scan_clock is None:
        print(reason, flush=True)
        if MANUAL_TEST:
            raise RuntimeError(reason)
        return
    NOW = scan_clock
    print(f"模式：{'手动测试' if MANUAL_TEST else '正常扫描'} | 美东运行时间：{wall_now.isoformat()} | 行情截至：{NOW.date()}", flush=True)
    notify("📊 V3.0 开始美股成交额前800扫描" +
           ("（日线及最近已收盘周线；不写入预警去重记录）" if MANUAL_TEST else ""))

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
        top_symbols, BOX_HISTORY_PERIOD
    )

    if len(history) < TOP_N:
        raise RuntimeError(
            f"仅获取{len(history)}只历史行情，"
            "未完成800只扫描"
        )

    # Re-evaluate old notifications before scanning today.
    refresh_direction(history, calendar)

    # Determine the last fully completed NYSE week, including holiday weeks.
    completed_label, completed_last_session = completed_week_info(calendar, NOW.date())
    week_finished = completed_last_session == NOW.date()
    weekly_scan = week_finished or MANUAL_TEST
    print(f"周线扫描：{'启用' if weekly_scan else '本周尚未收盘，正常模式跳过'}"
          f" | 最近已收盘周K：{completed_label} | 最后交易日：{completed_last_session}", flush=True)

    count = 0
    skipped = []
    weekly_skipped = []
    pending_triangle = []
    pending_vcp = []
    pending_new = []
    pending_star = []
    new_counts = {"日线上破":0,"日线下破":0,"周线上破":0,"周线下破":0}
    daily_stats, weekly_stats = new_stats(), new_stats()

    for index, symbol in enumerate(top_symbols, 1):
        full_df = history[symbol]
        # 保留长周期三角形/VCP及趋势过滤的两年历史口径。
        df = full_df.loc[full_df.index >= pd.Timestamp(NOW.date())-pd.DateOffset(years=2)]
        if df.empty:
            skipped.append(symbol)
            if weekly_scan:
                weekly_skipped.append(symbol)
            continue
        trend = weekly_trend(df, completed_label)

        # Daily and weekly eligibility are independent. An out-of-date daily
        # bar must not suppress an otherwise complete previous weekly bar.
        if df.index[-1].date() != NOW.date():
            skipped.append(symbol)
        else:
            triangle_df = full_df.tail(max(DAILY_WINDOWS)+1)
            if TRIANGLE_ENABLED:
                for signal in detect_patterns(triangle_df, trend, stats=daily_stats, symbol=symbol, include_vcp=False):
                    pending_triangle.append((symbol, "日线", signal, triangle_df))
            for signal in detect_vcp(df, trend):
                pending_vcp.append((symbol, "日线", signal, df))

            for signal in detect_second_shooting_star(full_df.tail(100)):
                pending_star.append((symbol,"日线",signal,full_df.tail(100)))
            for signal in detect_box_breakout(full_df):
                new_counts["日线上破" if signal["direction"]==1 else "日线下破"] += 1
                pending_new.append((symbol,"日线",signal,full_df))
        if weekly_scan:
            w = weekly_data(df, completed_label)
            if (completed_last_session is None or not len(w)
                    or w.index[-1].date() != completed_label
                    or completed_last_session not in df.index.date):
                weekly_skipped.append(symbol)
            else:
                wt = 0
                if len(w) >= 22:
                    ema = w["Close"].ewm(span=20, adjust=False).mean()
                    if w["Close"].iloc[-2] > ema.iloc[-2] > ema.iloc[-3]:
                        wt = 1
                    elif w["Close"].iloc[-2] < ema.iloc[-2] < ema.iloc[-3]:
                        wt = -1
                full_w = weekly_data(full_df, completed_label)
                triangle_w = full_w.tail(max(WEEKLY_WINDOWS)+1)
                if TRIANGLE_ENABLED:
                    for signal in detect_patterns(triangle_w, wt, weekly=True, stats=weekly_stats, symbol=symbol, include_vcp=False):
                        pending_triangle.append((symbol, "周线", signal, triangle_w))
                for signal in detect_vcp(w, wt):
                    pending_vcp.append((symbol, "周线", signal, w))
                for signal in detect_second_shooting_star(full_w.tail(100)):
                    pending_star.append((symbol,"周线",signal,full_w.tail(100)))
                for signal in detect_box_breakout(full_w):
                    new_counts["周线上破" if signal["direction"]==1 else "周线下破"] += 1
                    pending_new.append((symbol,"周线",signal,full_w))

        if index % 50 == 0 or index == len(top_symbols):
            print(f"形态扫描进度：{index}/{len(top_symbols)}", flush=True)

    # Prioritize actual triangle duration, comparable across daily and weekly.
    pending_triangle.sort(key=lambda args: (
        -(args[3].index[-1] - args[3].index[args[2]["geometry"]["base"]+args[2]["geometry"]["start"]]).days,
        -(args[2]["geometry"]["length"]-args[2]["geometry"]["start"]), args[0], args[1]))
    for args in pending_triangle:
        count += int(send_signal(*args))

    for args in pending_vcp:
        count += int(send_signal(*args))

    # 日线与周线统一按真实持续日历天数排序，最长箱体优先。
    pending_new.sort(key=lambda args: (
        -(args[3].index[-2] - args[3].index[args[2]["geometry"]["base"]]).days,
        -args[2]["geometry"]["length"], args[0], args[1]))
    for args in pending_new:
        count += int(send_signal(*args))

    for args in pending_star:
        count += int(send_signal(*args))

    notify(
        f"📊 V3.0 扫描结束\n"
        f"排名行情覆盖率：{coverage:.1%}\n"
        f"日线数据过期：{len(skipped)}只\n"
        + (format_stats("日线", daily_stats, DAILY_FOCUS_SPAN) if TRIANGLE_ENABLED else "【日线】三角形暂停") + "\n"
        + (f"周线截至：{completed_label}（周五标签）\n"
           f"周线数据缺失：{len(weekly_skipped)}只\n"
           + (format_stats("周线", weekly_stats, WEEKLY_FOCUS_SPAN) if TRIANGLE_ENABLED else "【周线】三角形暂停") + "\n"
           if weekly_scan else "周线：本周尚未收盘，正常模式跳过；手动模式可检查上周。\n")
        + f"VCP符合条件：{len(pending_vcp)}个\n"
        + f"二次上涨射击之星：{len(pending_star)}个（日线/周线，预警及跌破确认）\n"
        + f"日线横盘：向上突破 {new_counts['日线上破']} | 向下突破 {new_counts['日线下破']}\n"
        + (f"周线横盘：向上突破 {new_counts['周线上破']} | 向下突破 {new_counts['周线下破']}\n" if weekly_scan else "")
        + f"实际推送：{count}个（全部形态，去重后）"
    )
    notify_direction_report()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        notify(
            f"⚠️ 扫描失败："
            f"{type(e).__name__}"
        )
        raise
