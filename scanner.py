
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
# V2.8 美股成交额前800 日线周线·形态扫描及自动跟踪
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
        mode = "手动正式记录" if TRACK_LIVE else "手动测试（不保存）"
        message = f"🧪 【{mode}】行情截至 {NOW.date():%Y-%m-%d}\n" + message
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

# =====================================
# V2.8 前瞻跟踪：只跟踪真实生产报警，不重新拟合原形态
# =====================================
import hashlib
import math

TRACK_FILE = Path("tracking_signals.json")
TRACK_CSV = Path("tracking_signals.csv")
TRACK_SCHEMA = 1
TRACK_LIVE = not MANUAL_TEST or os.getenv("SCANNER_RECORD_MANUAL", "") == "1"
TRACK_POINTS = {"日线": (1, 3, 5, 10, 15), "周线": (1, 2, 4, 8)}
TRACK_THRESHOLDS = (3, 5, 8, 10)
TRACK_ROWS = []


def atomic_json(path, obj):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def load_tracking():
    global TRACK_ROWS
    if not TRACK_FILE.exists():
        TRACK_ROWS = []
        return
    # Fail closed. Never silently replace a corrupt history with an empty one.
    obj = json.loads(TRACK_FILE.read_text(encoding="utf-8"))
    if obj.get("schema") != TRACK_SCHEMA or not isinstance(obj.get("records"), list):
        raise ValueError("跟踪记录格式无效，请检查 tracking_signals.json")
    TRACK_ROWS = obj["records"]


def save_tracking():
    if TRACK_LIVE:
        atomic_json(TRACK_FILE, {"schema": TRACK_SCHEMA, "records": TRACK_ROWS})


def pattern_family(signal):
    return signal["pattern"].replace("向上突破", "").replace("向下突破", "")


def track_id(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:20]


def record_tracking(symbol, period, signal, df):
    if not TRACK_LIVE:
        return None
    stage = signal.get("stage", "突破确认")
    g = signal["geometry"]
    family = pattern_family(signal)
    day = df.index[-1].date().isoformat()
    anchor = str(signal.get("anchor", day))
    ident = track_id(symbol, period, family, stage, day)
    for row in TRACK_ROWS:
        if row["id"] == ident:
            return row["id"]
    # Approximate linkage: same ticker/timeframe/family, similar start date,
    # close alert dates and similar projected boundary prices. No combined
    # win rate is calculated across early and confirmed cohorts.
    tolerance = 28 if period == "周线" else 10
    max_interval = 56 if period == "周线" else 21
    related = []
    for old in reversed(TRACK_ROWS):
        if (old["symbol"], old["period"], old["family"]) != (symbol, period, family):
            continue
        delta = (pd.Timestamp(day)-pd.Timestamp(old["signal_date"])).days
        anchor_delta = abs((pd.Timestamp(anchor)-pd.Timestamp(old["anchor"])).days)
        if not (0 <= delta <= max_interval and anchor_delta <= tolerance):
            continue
        og = old["geometry"]
        # Match on comparable price area as well as dates (heuristic only).
        if abs((og["upper"]+og["lower"])/2 - (g["upper"]+g["lower"])/2) > max(
                .03 * float(signal["entry"]), og["upper"]-og["lower"], g["upper"]-g["lower"]):
            continue
        related.append(old)
    if related:
        group = related[0]["structure_id"]
        for old in TRACK_ROWS:
            if old["structure_id"] == group and old["stage"] == stage:
                return old["id"]  # Repeated alarm of the same inferred structure.
    else:
        group = track_id(symbol, period, family, anchor, day)
    geometry = {
        "kind": "vcp" if g.get("kind") == "vcp" else "triangle",
        "upper": float(g["upper"]), "lower": float(g["lower"]),
        "upper_slope": float(g.get("sh", 0)), "lower_slope": float(g.get("sl", 0)),
        "bars_to_apex": None if g.get("kind") == "vcp" else float(g["apex"]-g["length"]),
        "span": int(g["length"]-g["start"]+1),
    }
    row = {
        "id": ident, "structure_id": group, "symbol": symbol, "period": period,
        "family": family, "stage": stage, "signal_date": day, "anchor": anchor,
        "recorded_on": NOW.date().isoformat(),
        "bias": int(signal["direction"]),
        "signal_close": float(df["Close"].iloc[-1]),
        "reference_entry": float(signal["entry"]),
        "stop": signal["stop"], "target": signal["target"],
        "volume_ratio": float(signal["volume"]), "geometry": geometry,
        "observation": {}, "trade": {}, "breakout": {},
        "complete": False, "data_issue": "",
    }
    TRACK_ROWS.append(row)
    save_tracking()
    return ident


def period_label(day):
    day = pd.Timestamp(day)
    return day.normalize() + pd.Timedelta(days=4-day.weekday())


def tracking_schedule(calendar, row):
    start = pd.Timestamp(row["signal_date"])
    horizon = TRACK_POINTS[row["period"]][-1]
    # Get full expected trading dates, including shortened holiday weeks.
    end = start + pd.Timedelta(days=horizon * (7 if row["period"] == "周线" else 4) + 14)
    sched = calendar.schedule(start_date=(start+pd.Timedelta(days=1)).date(), end_date=end.date())
    all_days = pd.DatetimeIndex(sched.index).tz_localize(None).normalize()
    if row["period"] == "日线":
        return all_days[:horizon]
    labels = pd.DatetimeIndex([period_label(d) for d in all_days])
    unique = labels.unique()[:horizon]
    return all_days[labels.isin(unique)]


def track_pct(value):
    return round(float(value)*100, 6)


def simulate_trade(row, bars, finished):
    """Next session open, actual gap fills, conservative ambiguous-day policy."""
    if bars.empty:
        return {"result": "pending"}
    d = row["bias"]
    entry = float(bars["Open"].iloc[0])
    stop, target = row["stop"], row["target"]
    result = {"result": "pending", "entry": round(entry, 6),
              "entry_date": str(bars.index[0].date())}
    if d not in (-1, 1) or stop is None or target is None or entry <= 0:
        return {**result, "result": "gap_invalid"}
    risk = d*(entry-stop)
    if risk <= 0 or d*(target-entry) <= 0:
        return {**result, "result": "gap_invalid"}
    if not math.isfinite(risk):
        return {**result, "result": "gap_invalid"}
    def exit_trade(kind, date, price):
        pnl = d*(price-entry)
        return {**result, "result":kind, "exit_date":str(date.date()),
                "exit":round(float(price),6), "return_pct":track_pct(pnl/entry),
                "r_multiple":round(float(pnl/risk),6)}
    for date, bar in bars.iterrows():
        o,h,l = map(float, (bar["Open"],bar["High"],bar["Low"]))
        # The open occurs before intraday high/low. Recognize gap through
        # an exit level rather than assume a fill at the theoretical level.
        if d*(o-stop) <= 0:
            return exit_trade("stop", date, o)
        if d*(o-target) >= 0:
            return exit_trade("target", date, o)
        stop_hit = l <= stop if d == 1 else h >= stop
        target_hit = h >= target if d == 1 else l <= target
        if stop_hit and target_hit:
            return {**result, "result":"ambiguous", "exit_date":str(date.date())}
        if stop_hit:
            return exit_trade("stop", date, stop)
        if target_hit:
            return exit_trade("target", date, target)
    if finished:
        return exit_trade("timeout", bars.index[-1], float(bars["Close"].iloc[-1]))
    result["unrealized_pct"] = track_pct(d*(float(bars["Close"].iloc[-1])-entry)/entry)
    return result


def observe_breakout(row, future, all_periods, finished):
    """First close outside the FROZEN triangle; no lookahead/re-fitting.
    This is a price breakout, NOT automatically a scanner-confirmed signal.
    """
    g = row["geometry"]
    result = {"status":"waiting"}
    for k, (date, bar) in enumerate(future.iterrows(), 1):
        # After the apex, do not extrapolate crossing trendlines.
        # Use the last valid integer-bar boundaries and label any late
        # direction as post-apex, not a timely triangle breakout.
        step = k
        timely = True
        if g["kind"] == "triangle" and k > g["bars_to_apex"] + 1e-9:
            step = max(0, math.ceil(g["bars_to_apex"])-1)
            timely = False
        upper = g["upper"] + g["upper_slope"]*step
        lower = g["lower"] + g["lower_slope"]*step
        if upper < lower:
            if upper-lower < -1e-6:
                break
            upper = lower = (upper+lower)/2
        close = float(bar["Close"])
        d = 1 if close > upper else (-1 if close < lower else 0)
        if not d:
            continue
        # A VCP downside violation is an invalidation; it is not a short setup.
        previous = all_periods[all_periods.index < date]["Volume"].tail(20)
        avg = float(previous.mean()) if len(previous) == 20 else 0
        vol = float(bar["Volume"]/avg) if avg > 0 else None
        level = upper if d == 1 else lower
        follow = future.iloc[k:k+3]
        back = (d*(follow["Close"]-level) <= 0).any()
        result = {"status":"up" if d == 1 else "down", "direction":d,
                  "date":str(date.date()), "bars_to_breakout":k,
                  "timely":timely,
                  "close":round(close,6), "boundary":round(level,6),
                  "volume_ratio": None if vol is None else round(vol,4),
                  "volume_confirmed": None if vol is None else vol >= VOL_RATIO,
                  "bias_correct": None if row["bias"] == 0 else d == row["bias"],
                  "failed_within_3": bool(back) if back or len(follow)==3 else None}
        return result
    if finished:
        result["status"] = "no_breakout"
    return result


def update_tracking_row(row, df, calendar):
    """Recompute from original alert and contiguous completed bars only."""
    row["data_issue"] = ""
    if df is None or df.empty:
        row["data_issue"] = "暂无行情"
        return
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if row["period"] == "周线":
        label, _ = completed_week_info(calendar, NOW.date())
        all_periods = weekly_data(df, label)
    else:
        all_periods = df[df.index.date <= NOW.date()]
    signal_date = pd.Timestamp(row["signal_date"])
    if signal_date not in all_periods.index:
        row["data_issue"] = "缺少原始信号K线"
        return
    original_close = row["signal_close"]
    source_close = float(all_periods.loc[signal_date,"Close"])
    # Yahoo historical price revisions/splits can invalidate fixed price levels.
    # Do not silently count those as wins/losses.
    if abs(source_close-original_close) > max(.02, .005*original_close):
        row["data_issue"] = "历史价格已变化（可能拆股/复权修订），待核对"
        return
    expected = tracking_schedule(calendar, row)
    if len(expected) == 0:
        row["data_issue"] = "无有效交易日"
        return
    due = expected[expected.date <= NOW.date()]
    contiguous = []
    cols = ["Open","High","Low","Close","Volume"]
    for date in due:
        if date not in df.index:
            row["data_issue"] = f"缺少交易日 {date:%Y-%m-%d}"
            break
        o,h,l,c,v = map(float, df.loc[date,cols])
        if (not all(math.isfinite(x) for x in (o,h,l,c,v)) or min(o,h,l,c) <= 0
                or h < max(o,c,l) or l > min(o,c,h) or v < 0):
            row["data_issue"] = f"异常行情 {date:%Y-%m-%d}"
            break
        contiguous.append(date)
    bars = df.loc[contiguous,cols]
    finished = len(contiguous) == len(expected)
    if row["period"] == "周线":
        labels = pd.DatetimeIndex([period_label(d) for d in expected])
        completed = set()
        available = set(contiguous)
        for label in labels.unique():
            if set(expected[labels==label]).issubset(available):
                completed.add(label)
        future = all_periods.loc[all_periods.index.isin(completed)]
    else:
        future = bars
    k = len(future)
    observation = {"bars":k,"horizon":TRACK_POINTS[row["period"]][-1],
                   "as_of":str(bars.index[-1].date()) if len(bars) else row["signal_date"],
                   "checkpoints":{}}
    if len(bars):
        entry = float(bars["Open"].iloc[0])
        observation.update(entry=round(entry,6), entry_date=str(bars.index[0].date()),
                           latest_pct=track_pct(float(bars["Close"].iloc[-1])/entry-1),
                           max_up_pct=max(0,track_pct(float(bars["High"].max())/entry-1)),
                           max_down_pct=max(0,track_pct(1-float(bars["Low"].min())/entry)))
        for n in TRACK_POINTS[row["period"]]:
            if k >= n:
                part = future.iloc[:n]
                observation["checkpoints"][str(n)] = {
                    "close_pct":track_pct(float(part["Close"].iloc[-1])/entry-1),
                    "max_up_pct":max(0,track_pct(float(part["High"].max())/entry-1)),
                    "max_down_pct":max(0,track_pct(1-float(part["Low"].min())/entry))}
    row["observation"] = observation
    if row["stage"] == "提前预警":
        row["breakout"] = observe_breakout(row, future, all_periods, finished)
    else:
        row["trade"] = simulate_trade(row, bars, finished)
    row["complete"] = finished and not row["data_issue"]


def export_tracking_csv():
    # One row per deduplicated stage, with horizon-specific observations.
    columns = ["id","structure_id","symbol","period","family","stage","signal_date","anchor",
               "recorded_on","bias","signal_close","reference_entry","stop","target","volume_ratio",
               "upper","lower","upper_slope","lower_slope","bars_to_apex","span","complete","data_issue",
               "bars","horizon","as_of","entry_date","entry","latest_pct","max_up_pct","max_down_pct",
               "breakout_status","breakout_date","breakout_direction","bars_to_breakout","breakout_volume_ratio",
               "breakout_volume_confirmed","breakout_timely","bias_correct","failed_within_3",
               "trade_result","trade_entry_date","trade_entry","trade_exit_date","trade_exit",
               "trade_return_pct","trade_r_multiple"]
    for n in sorted(set(TRACK_POINTS["日线"]+TRACK_POINTS["周线"])):
        columns += [f"{n}bar_{metric}" for metric in ("close_pct","max_up_pct","max_down_pct")]
    rows = []
    for r in TRACK_ROWS:
        flat = {key:r.get(key) for key in columns}
        flat.update({key:r["geometry"].get(key) for key in
                     ("upper","lower","upper_slope","lower_slope","bars_to_apex","span")})
        flat.update({key:r["observation"].get(key) for key in
                     ("bars","horizon","as_of","entry_date","entry","latest_pct","max_up_pct","max_down_pct")})
        b = r["breakout"]
        flat.update({"breakout_status":b.get("status","waiting") if r["stage"]=="提前预警" else None,
                     "breakout_date":b.get("date"),"breakout_direction":b.get("direction"),
                     "bars_to_breakout":b.get("bars_to_breakout"),"breakout_volume_ratio":b.get("volume_ratio"),
                     "breakout_volume_confirmed":b.get("volume_confirmed"),"breakout_timely":b.get("timely"),"bias_correct":b.get("bias_correct"),
                     "failed_within_3":b.get("failed_within_3")})
        t = r["trade"]
        for key in ("result","entry_date","entry","exit_date","exit","return_pct","r_multiple"):
            flat["trade_"+key] = t.get(key)
        for n, values in r["observation"].get("checkpoints",{}).items():
            for key,value in values.items():
                flat[f"{n}bar_{key}"] = value
        rows.append(flat)
    if TRACK_LIVE:
        tmp = TRACK_CSV.with_suffix(".csv.tmp")
        pd.DataFrame(rows,columns=columns).to_csv(tmp,index=False,encoding="utf-8-sig")
        tmp.replace(TRACK_CSV)


def refresh_tracking(calendar):
    active = [r for r in TRACK_ROWS if not r["complete"]]
    symbols = sorted({r["symbol"] for r in active})
    if symbols:
        print(f"跟踪更新：{len(active)}条 / {len(symbols)}只（包含已跌出前800的标的）",flush=True)
        history = download_data(symbols,"2y")
        for row in active:
            update_tracking_row(row, history.get(row["symbol"]), calendar)
    save_tracking()
    export_tracking_csv()


def ratio(a,b):
    return f"{a}/{b} ({a/b:.1%})" if b else "暂无"


def tracking_report():
    lines = ["📈 **V2.8 形态跟踪统计**",f"截至美东 {NOW.date()}｜累计 {len(TRACK_ROWS)} 条去重阶段样本",
             "模拟统计：下一交易日开盘为基准；未扣成本；非真实交易。"]
    for period in ("日线","周线"):
        horizon = TRACK_POINTS[period][-1]
        for kind,label in (("triangle","三角形"),("vcp","VCP")):
            rows = [r for r in TRACK_ROWS if r["period"]==period and r["geometry"]["kind"]==kind]
            if not rows:
                continue
            early = [r for r in rows if r["stage"]=="提前预警"]
            valid_early = [r for r in early if not r["data_issue"]]
            breaks = [r["breakout"] for r in valid_early if r["breakout"].get("status") in ("up","down")]
            no_break = sum(r["breakout"].get("status")=="no_breakout" for r in valid_early)
            mature = [r for r in valid_early if str(horizon) in r["observation"].get("checkpoints",{})]
            qualified = [b for b in breaks if b["volume_confirmed"] is not None]
            bias = [b for b in breaks if b["bias_correct"] is not None]
            follow = [b for b in breaks if b["failed_within_3"] is not None]
            conf = [r for r in rows if r["stage"]!="提前预警"]
            trades = [r["trade"] for r in conf if not r["data_issue"]]
            settled = [t for t in trades if t.get("result") in ("target","stop","timeout")]
            targets = sum(t["result"]=="target" for t in settled)
            stops = sum(t["result"]=="stop" for t in settled)
            timeouts = sum(t["result"]=="timeout" for t in settled)
            wins = sum(t["return_pct"]>0 for t in settled)
            zero = sum(t["return_pct"]==0 for t in settled)
            lines.append(f"**{period}·{label}（{horizon}根K线）**")
            lines.append(f"提前预警 {len(early)}｜首次出方向：上 {sum(b['direction']==1 for b in breaks)} / 下 {sum(b['direction']==-1 for b in breaks)}｜到期未突破 {no_break}｜等待 {len(valid_early)-len(breaks)-no_break}")
            if kind == "triangle":
                lines.append(f"收口前出方向 {sum(b.get('timely',True) for b in breaks)}｜收口后越过最后有效边界 {sum(not b.get('timely',True) for b in breaks)}（仅观察，不算确认突破）")
            lines.append(f"出方向率 {ratio(len(breaks),len(breaks)+no_break)}｜方向偏向命中 {ratio(sum(b['bias_correct'] for b in bias),len(bias))}｜放量≥{VOL_RATIO}倍 {ratio(sum(b['volume_confirmed'] for b in qualified),len(qualified))}｜3根内反穿 {ratio(sum(b['failed_within_3'] for b in follow),len(follow))}")
            if early:
                lines.append(f"原始偏向：多 {sum(r['bias']==1 for r in early)} / 空 {sum(r['bias']==-1 for r in early)} / 无方向 {sum(r['bias']==0 for r in early)}")
            if mature:
                checkpoints = [r["observation"]["checkpoints"][str(horizon)] for r in mature]
                for side,name in (("max_up_pct","向上"),("max_down_pct","向下")):
                    lines.append(name+"最大波幅命中："+" / ".join(f"{p}% {ratio(sum(c[side]>=p for c in checkpoints),len(checkpoints))}" for p in TRACK_THRESHOLDS))
            else:
                lines.append(f"{horizon}根K线完整观察样本：0，暂不计算波幅命中率")
            lines.append(f"突破确认 {len(conf)}｜完成 {len(settled)}｜目标 {targets} / 止损 {stops} / 到期 {timeouts}｜同日不明 {sum(t.get('result')=='ambiguous' for t in trades)}｜开盘越界未入场 {sum(t.get('result')=='gap_invalid' for t in trades)}")
            lines.append(f"盈利率 {ratio(wins,len(settled))}｜目标命中率 {ratio(targets,len(settled))}｜持平 {zero}｜数据待核对 {sum(bool(r['data_issue']) for r in rows)}" +
                         (f"｜平均模拟收益 {np.mean([t['return_pct'] for t in settled]):+.2f}%" if settled else ""))
            if conf:
                for d, name in ((1,"向上突破"),(-1,"向下突破")):
                    side = [r for r in conf if r["bias"]==d]
                    done = [r["trade"] for r in side if not r["data_issue"] and r["trade"].get("result") in ("target","stop","timeout")]
                    if side:
                        lines.append(f"{name} {len(side)}｜盈利率 {ratio(sum(t['return_pct']>0 for t in done),len(done))}｜目标命中率 {ratio(sum(t['result']=='target' for t in done),len(done))}")
    recent = sorted(TRACK_ROWS,key=lambda r:(r["recorded_on"],r["signal_date"]),reverse=True)[:12]
    if recent:
        lines.append("**最近12个阶段样本**")
        names = {"up":"向上","down":"向下","waiting":"等方向","no_breakout":"到期未突破",
                 "target":"到目标","stop":"止损","timeout":"到期","ambiguous":"顺序不明",
                 "gap_invalid":"开盘越界","pending":"跟踪中"}
        for r in recent:
            o,b,t = r["observation"],r["breakout"],r["trade"]
            status = b.get("status","waiting") if r["stage"]=="提前预警" else t.get("result","pending")
            if r["data_issue"]:
                status_text = "数据待核对"
            else:
                status_text = names.get(status,status)
            move = f"｜较次日开盘 {o['latest_pct']:+.2f}%" if "latest_pct" in o else ""
            if t.get("return_pct") is not None:
                move += f"｜模拟结算 {t['return_pct']:+.2f}%"
            lines.append(f"{r['symbol']} {r['period']} {r['stage']} {r['signal_date']}｜{status_text}{move}")
    else:
        lines.append("尚无生产报警记录；从升级后的首次正式报警开始积累。")
    lines.append("日线15交易日、周线8完整周；提前预警不直接算交易胜率。小样本仅供观察。")
    return "\n".join(lines)


def notify_tracking():
    # Optional separate channel; default remains the existing alert channel.
    global WEBHOOK
    old = WEBHOOK
    alternate = os.getenv("DISCORD_TRACK_WEBHOOK","")
    try:
        if alternate:
            WEBHOOK = alternate
        notify(tracking_report())
    finally:
        WEBHOOK = old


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
        mode = "手动正式记录" if TRACK_LIVE else "手动测试（不保存）"
        message = f"🧪 【{mode}】行情截至 {NOW.date():%Y-%m-%d}\n" + message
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
    if TRACK_LIVE and previous and (NOW.date()-datetime.fromisoformat(previous["date"]).date()).days < days:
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
        f"方向：{('尚未突破（偏向'+direction+'）' if stage == '提前预警' and signal['direction'] != 0 else direction)}\n"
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
    message += f"\n信号K线日期：{df.index[-1]:%Y-%m-%d}"
    if g.get("kind") == "vcp":
        message += ("\n三次回调幅度：" + " → ".join(f"{d:.1%}" for d in g["depths"])
                    + f"\n压力位：${g['pivot']:.2f} | 最后收缩低点：${g['lower']:.2f}"
                    + f"\n形态长度：{g['length']-g['start']+1}根K线")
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
    if TRACK_LIVE and WEBHOOK:
        record_tracking(symbol, period, signal, df)
        seen[key] = {"date": today, "anchor": signal.get("anchor", today)}
        atomic_json(STATE, seen)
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
    if MANUAL_TEST and TRACK_LIVE:
        upcoming = calendar.schedule(start_date=NOW.date()+timedelta(days=1),
                                     end_date=NOW.date()+timedelta(days=14))
        if upcoming.empty or pd.Timestamp(wall_now)+pd.Timedelta(minutes=90) >= upcoming.iloc[0]["market_open"]:
            raise RuntimeError("正式手动记录须在信号收盘后、下一交易日开盘至少90分钟前启动；请勿回填已发生行情")
    print(f"模式：{('手动正式记录' if TRACK_LIVE else '手动测试') if MANUAL_TEST else '正常扫描'} | 美东运行时间：{wall_now.isoformat()} | 行情截至：{NOW.date()}", flush=True)
    load_tracking()
    refresh_tracking(calendar)
    notify("📊 V2.8 开始美股成交额前800扫描" +
           ("（日线及最近已收盘周线；默认不保存，正式记录手动模式除外）" if MANUAL_TEST else ""))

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
    weekly_scan = week_finished or (MANUAL_TEST and not TRACK_LIVE)
    print(f"周线扫描：{'启用' if weekly_scan else '本周尚未收盘，正式模式跳过'}"
          f" | 最近已收盘周K：{completed_label} | 最后交易日：{completed_last_session}", flush=True)

    count = 0
    skipped = []
    weekly_skipped = []
    pending_vcp = []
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

        if index % 50 == 0 or index == len(top_symbols):
            print(f"形态扫描进度：{index}/{len(top_symbols)}", flush=True)

    for args in pending_vcp:
        count += int(send_signal(*args))

    save_tracking()
    export_tracking_csv()

    notify(
        f"📊 V2.8 扫描结束\n"
        f"排名行情覆盖率：{coverage:.1%}\n"
        f"日线数据过期：{len(skipped)}只\n"
        + format_stats("日线", daily_stats, DAILY_FOCUS_SPAN) + "\n"
        + (f"周线截至：{completed_label}（周五标签）\n"
           f"周线数据缺失：{len(weekly_skipped)}只\n"
           + format_stats("周线", weekly_stats, WEEKLY_FOCUS_SPAN) + "\n"
           if weekly_scan else "周线：本周尚未收盘，正常模式跳过；手动模式可检查上周。\n")
        + f"VCP符合条件：{len(pending_vcp)}个；实际推送：{count}个（含VCP，去重后）"
    )

    notify_tracking()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        try:
            if TRACK_ROWS:
                export_tracking_csv()
                notify_tracking()
        except Exception:
            pass
        notify(
            f"⚠️ 扫描失败："
            f"{type(e).__name__}"
        )
        raise
