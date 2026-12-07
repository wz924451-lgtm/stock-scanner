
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
# V2.8 美股成交额前800 日线周线·原三角形/VCP + 长横盘突破 + 跳空十字星监控
# =====================================

TOP_N = 800
RANK_DAYS = 20
VOL_RATIO = 1.5
MIN_RR = 2.0
BATCH_SIZE = 80
MIN_COVERAGE = 0.90
DAILY_WINDOWS = (20, 30, 40, 50, 60, 80, 100, 120, 150)
WEEKLY_WINDOWS = (12, 15, 20, 30, 40, 50)
DAILY_MIN_SPAN = 20
WEEKLY_MIN_SPAN = 10
DAILY_FOCUS_SPAN = 40
WEEKLY_FOCUS_SPAN = 15

# 新增形态：用户指定最少30根已完成的横盘K线，不计突破K线。
BOX_MIN_BARS = 30
BOX_MAX_WIDTH = 0.15  # 箱体高低差 / 箱底，最多15%
BOX_TOUCH_BAND = 0.15  # 接近上下沿的区间宽度比例
BOX_MAX_DRIFT = 0.25  # 前后各1/3收盘中位数的差不超过箱体高度25%
GAP_MIN = 0.08       # 高开相对前收严格大于8%
GAP_MIN_AGE = 4
GAP_MAX_AGE = 20
DOJI_MAX_BODY = 0.10  # 实体 <= 当日高低差的10%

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


def detect_box_breakout(df):
    """横盘区间只用信号日之前的数据，缩短窗口不能低于30根。
    取最长合格箱体，收盘首次越过完整高低沿才纳入统计。
    不额外限制趋势、放量或盈亏比；成交量仅显示。
    """
    n = len(df)
    if n <= BOX_MIN_BARS:
        return []
    h,l,c,v = (df[k].to_numpy(dtype=float) for k in ("High","Low","Close","Volume"))
    avg = np.mean(v[-21:-1])
    vr = round(float(v[-1]/avg),2) if np.isfinite(avg) and avg>0 else None
    # Every integer span is checked, rather than just a few selected lengths.
    for length in range(n-1, BOX_MIN_BARS-1,-1):
        base=n-length-1
        hh,ll,cc=h[base:-1],l[base:-1],c[base:-1]
        if not np.isfinite(np.concatenate([hh,ll,cc,c[-1:]])).all():
            continue
        upper,lower=float(hh.max()),float(ll.min())
        width=upper-lower
        if lower<=0 or width<=0 or width/lower>BOX_MAX_WIDTH:
            continue
        direction = 1 if c[-1]>upper and c[-2]<=upper else (-1 if c[-1]<lower and c[-2]>=lower else 0)
        if not direction:
            continue
        # Upper and lower edges each touched at least twice, >=5 bars apart.
        near_high=np.flatnonzero(hh>=upper-width*BOX_TOUCH_BAND)
        near_low=np.flatnonzero(ll<=lower+width*BOX_TOUCH_BAND)
        if (len(near_high)<2 or len(near_low)<2 or
                near_high[-1]-near_high[0]<5 or near_low[-1]-near_low[0]<5):
            continue
        # Avoid classifying one steady directional trend as a horizontal box.
        third=length//3
        if abs(np.median(cc[:third])-np.median(cc[-third:]))>BOX_MAX_DRIFT*width:
            continue
        # Both edges must be represented in both halves, not just one outlier.
        mid=length//2
        if not (near_high[0]<mid<=near_high[-1] and near_low[0]<mid<=near_low[-1]):
            continue
        return [dict(pattern="横盘向上突破" if direction==1 else "横盘向下突破",
                     direction=direction,entry=round(float(c[-1]),2),stop=None,target=None,rr=None,
                     volume=vr,stage="突破确认",
                     anchor=str(df.index[base].date()),
                     geometry=dict(kind="box",base=base,start=0,length=length,
                                   upper=upper,lower=lower,width_pct=width/lower))]
    return []


def detect_gap_doji(df, session_index=None):
    """Current completed daily candle only. Gap day is 4–20 trading sessions ago.
    Opening gain >8% vs previous close AND up gap remains at the gap day's low.
    Later gap filling is not a filter. Doji is neutral, not a direction signal.
    """
    if len(df)<GAP_MIN_AGE+2:
        return []
    o,h,l,c,v=(df[k].to_numpy(dtype=float) for k in ("Open","High","Low","Close","Volume"))
    span=h[-1]-l[-1]
    if not np.isfinite([o[-1],h[-1],l[-1],c[-1]]).all() or span<=0:
        return []
    body=abs(c[-1]-o[-1])/span
    if body>DOJI_MAX_BODY:
        return []
    avg=np.mean(v[-21:-1])
    vr=round(float(v[-1]/avg),2) if np.isfinite(avg) and avg>0 else None
    # Actual exchange sessions when supplied: don't count missing ticker bars as days.
    sessions=None if session_index is None else {pd.Timestamp(d).date():i for i,d in enumerate(session_index)}
    current=len(df)-1
    today=df.index[-1].date()
    if sessions is not None and today not in sessions:
        return []
    # For each candidate ensure prior candle really is the preceding session.
    for j in range(current-1,0,-1):
        d=df.index[j].date()
        if sessions is None:
            age=current-j
        else:
            if d not in sessions: continue
            age=sessions[today]-sessions[d]
        if age>GAP_MAX_AGE: break
        if age<GAP_MIN_AGE: continue
        if sessions is not None and sessions.get(df.index[j-1].date())!=sessions[d]-1:
            continue
        if not np.isfinite([o[j],l[j],h[j-1],c[j-1]]).all() or c[j-1]<=0:
            continue
        gain=o[j]/c[j-1]-1
        if gain<=GAP_MIN+1e-12 or l[j]<=h[j-1]:
            continue
        return [dict(pattern="跳空高开后十字星",direction=0,entry=round(float(c[-1]),2),
                     stop=None,target=None,rr=None,volume=vr,stage="十字星观察",
                     anchor=str(df.index[j].date()),
                     geometry=dict(kind="gap_doji",base=j-1,start=0,length=current-j+1,
                                   gap_index=j,gap_date=str(d),age=age,gap_pct=gain,
                                   upper=float(l[j]),lower=float(h[j-1]),body_pct=body))]
    return []


def triangle_distances(length):
    # Multi-scale search: finer pivots plus coarser, major swing pivots.
    return tuple(sorted({4, max(4, length // 12), max(4, length // 8),
                         max(4, length // 6)}))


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


def detect_patterns(df, trend, weekly=False, stats=None, symbol=None):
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

    # The signal bar never participates in fitting, peak detection, or ATR.
    for length in windows:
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
    return ([best_signal] if best_signal is not None else []) + detect_vcp(df, trend)


# =====================================
# 报警格式
# =====================================

STATE = Path("scanner_state.json")
try:
    seen = json.loads(STATE.read_text()) if STATE.exists() else {}
except (ValueError, OSError):
    seen = {}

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
        elif g.get("kind") == "box":
            end=length
            for level,label in [(g["upper"],"Resistance"),(g["lower"],"Support")]:
                ax.hlines(level,base,base+length,color="#559bff",lw=2,label=label)
            ax.axvline(base+length,color="#eab54b",ls="--",label="Breakout bar")
        elif g.get("kind") == "gap_doji":
            end=length
            ax.add_patch(Rectangle((g["gap_index"]-.5,g["lower"]),.9,g["upper"]-g["lower"],
                                   color="#eab54b",alpha=.35,label="Gap"))
            ax.axvline(g["gap_index"],color="#eab54b",ls="--",label="Gap day")
            ax.scatter(len(df)-1,df["Close"].iloc[-1],s=110,facecolors="none",
                       edgecolors="#78c6ff",linewidths=2,label="Doji")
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
    is_new_pattern = signal["geometry"].get("kind") in ("box","gap_doji")
    if is_new_pattern:
        key += "|" + df.index[-1].date().isoformat()
        previous = seen.get(key, {})
        if not MANUAL_TEST and previous:
            return False
    if not MANUAL_TEST and previous and (NOW.date()-datetime.fromisoformat(previous["date"]).date()).days < days:
        return False

    direction = (
        "做多"
        if signal["direction"] == 1
        else ("做空" if signal["direction"] == -1 else "待突破")
    )

    if signal["geometry"].get("kind") in ("box","gap_doji"):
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
    if g.get("kind") in ("box","gap_doji"):
        message = (f"{emoji} **{symbol} | {period}**\n"
                   f"形态：{signal['pattern']}\n方向：{direction}\n"
                   f"收盘价：${signal['entry']}\n"
                   f"成交量：{str(signal['volume'])+'倍' if signal['volume'] is not None else '数据不足'}\n"
                   f"图表：https://www.tradingview.com/chart/?symbol={symbol}\n仅为形态筛选信号")
    message += f"\n信号K线日期：{df.index[-1]:%Y-%m-%d}"
    if g.get("kind") == "vcp":
        message += ("\n三次回调幅度：" + " → ".join(f"{d:.1%}" for d in g["depths"])
                    + f"\n压力位：${g['pivot']:.2f} | 最后收缩低点：${g['lower']:.2f}"
                    + f"\n形态长度：{g['length']-g['start']+1}根K线")
    elif g.get("kind") == "box":
        message += (f"\n横盘长度：{g['length']}根K线（不含突破K线）"
                    f"\n箱体上沿：${g['upper']:.2f} | 下沿：${g['lower']:.2f}"
                    f"\n箱体宽度：{g['width_pct']:.2%}")
    elif g.get("kind") == "gap_doji":
        message += (f"\n跳空日期：{g['gap_date']} | 距今 {g['age']}个交易日"
                    f"\n高开涨幅：{g['gap_pct']:.2%}（相对前收）"
                    f"\n跳空缺口：${g['lower']:.2f} – ${g['upper']:.2f}"
                    f"\n十字星实体/振幅：{g['body_pct']:.2%}")
    else:
        remaining = g["apex"]-g["length"]
        message += (f"\n形态长度：{g['length']-g['start']+1}根K线"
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
    notify_chart(message, chart_png(symbol, period, df, signal))
    if not MANUAL_TEST:
        seen[key] = {"date": today, "anchor": signal.get("anchor", today)}
        STATE.write_text(json.dumps(seen, ensure_ascii=False))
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
    notify("📊 V2.8 开始美股成交额前800扫描" +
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
        top_symbols, "2y"
    )

    if len(history) < TOP_N:
        raise RuntimeError(
            f"仅获取{len(history)}只历史行情，"
            "未完成800只扫描"
        )

    # Determine the last fully completed NYSE week, including holiday weeks.
    completed_label, completed_last_session = completed_week_info(calendar, NOW.date())
    week_finished = completed_last_session == NOW.date()
    weekly_scan = week_finished or MANUAL_TEST
    print(f"周线扫描：{'启用' if weekly_scan else '本周尚未收盘，正常模式跳过'}"
          f" | 最近已收盘周K：{completed_label} | 最后交易日：{completed_last_session}", flush=True)

    count = 0
    skipped = []
    weekly_skipped = []
    pending_vcp = []
    pending_new = []
    # Shared NYSE trading-session index for the 4–20-day gap age.
    session_index = calendar.schedule(start_date=NOW.date()-timedelta(days=400),
                                      end_date=NOW.date()).index
    new_counts = {"日线上破":0,"日线下破":0,"周线上破":0,"周线下破":0,"跳空十字星":0}
    daily_stats, weekly_stats = new_stats(), new_stats()

    for index, symbol in enumerate(top_symbols, 1):
        df = history[symbol]
        trend = weekly_trend(df, completed_label)

        # Daily and weekly eligibility are independent. An out-of-date daily
        # bar must not suppress an otherwise complete previous weekly bar.
        if df.index[-1].date() != NOW.date():
            skipped.append(symbol)
        else:
            for signal in detect_patterns(df, trend, stats=daily_stats, symbol=symbol):
                if signal["geometry"].get("kind") == "vcp":
                    pending_vcp.append((symbol, "日线", signal, df))
                else:
                    count += int(send_signal(symbol, "日线", signal, df))

            for signal in detect_box_breakout(df):
                new_counts["日线上破" if signal["direction"]==1 else "日线下破"] += 1
                pending_new.append((symbol,"日线",signal,df))
            for signal in detect_gap_doji(df, session_index):
                new_counts["跳空十字星"] += 1
                pending_new.append((symbol,"日线",signal,df))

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
                for signal in detect_patterns(w, wt, weekly=True, stats=weekly_stats, symbol=symbol):
                    if signal["geometry"].get("kind") == "vcp":
                        pending_vcp.append((symbol, "周线", signal, w))
                    else:
                        count += int(send_signal(symbol, "周线", signal, w))

                for signal in detect_box_breakout(w):
                    new_counts["周线上破" if signal["direction"]==1 else "周线下破"] += 1
                    pending_new.append((symbol,"周线",signal,w))

        if index % 50 == 0 or index == len(top_symbols):
            print(f"形态扫描进度：{index}/{len(top_symbols)}", flush=True)

    for args in pending_vcp:
        count += int(send_signal(*args))

    for args in pending_new:
        count += int(send_signal(*args))

    notify(
        f"📊 V2.8 扫描结束\n"
        f"排名行情覆盖率：{coverage:.1%}\n"
        f"日线数据过期：{len(skipped)}只\n"
        + format_stats("日线", daily_stats, DAILY_FOCUS_SPAN) + "\n"
        + (f"周线截至：{completed_label}（周五标签）\n"
           f"周线数据缺失：{len(weekly_skipped)}只\n"
           + format_stats("周线", weekly_stats, WEEKLY_FOCUS_SPAN) + "\n"
           if weekly_scan else "周线：本周尚未收盘，正常模式跳过；手动模式可检查上周。\n")
        + f"VCP符合条件：{len(pending_vcp)}个\n"
        + f"日线横盘：向上突破 {new_counts['日线上破']} | 向下突破 {new_counts['日线下破']}\n"
        + (f"周线横盘：向上突破 {new_counts['周线上破']} | 向下突破 {new_counts['周线下破']}\n" if weekly_scan else "")
        + f"跳空高开后十字星：{new_counts['跳空十字星']}个\n"
        + f"实际推送：{count}个（全部形态，去重后）"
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
