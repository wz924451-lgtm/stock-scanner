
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
# V2.6.1 美股成交额前800 日线周线大三角形及VCP监控
# =====================================

TOP_N = 800
RANK_DAYS = 20
VOL_RATIO = 1.5
MIN_RR = 2.0
BATCH_SIZE = 80
MIN_COVERAGE = 0.90
DAILY_WINDOWS = (20, 30, 40, 50, 60, 80, 100, 120, 150)
WEEKLY_WINDOWS = (20, 30, 40, 50)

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
    """Small structures keep the original 4-bar spacing.
    Long structures additionally test a coarser pivot spacing."""
    first = 4 if length <= 50 else length // 10
    second = max(first, length // 6)
    return (first,) if first == second else (first, second)


def alternating_count(peaks, troughs):
    """Count high/low alternations. A bar that is both is ambiguous."""
    p, t = set(map(int, peaks)), set(map(int, troughs))
    last, count = 0, 0
    for x in sorted(p ^ t):
        side = 1 if x in p else -1
        if side != last:
            count += 1
            last = side
    return count


def detect_patterns(df, trend, weekly=False):
    if len(df) < 65:
        return []

    h, l, c, v = (df[k].to_numpy(dtype=float) for k in ("High", "Low", "Close", "Volume"))
    n = len(df)
    entry = c[-1]
    atr = atr_value(df)
    avg_volume = np.mean(v[-21:-1])
    if not np.isfinite(atr) or atr <= 0 or not np.isfinite(avg_volume) or avg_volume <= 0:
        return []
    vr = v[-1] / avg_volume
    if not np.isfinite(vr):
        return []

    best_signal, best_rank = None, None
    windows = WEEKLY_WINDOWS if weekly else DAILY_WINDOWS

    # The signal bar does not participate in fitting. Examine all eligible
    # windows, prioritizing six alternating touches, then actual span.
    for length in windows:
        if n <= length:
            continue
        base = n - length - 1
        hh, ll = h[base:-1], l[base:-1]
        for distance in triangle_distances(length):
            p = find_peaks(hh, distance=distance)[0][-3:]
            t = find_peaks(-ll, distance=distance)[0][-3:]
            if len(p) < 2 or len(t) < 2:
                continue
            sh, ih = np.polyfit(p, hh[p], 1)
            sl, il = np.polyfit(t, ll[t], 1)
            flat_h = np.ptp(hh[p]) <= 0.015*np.mean(hh[p])
            flat_l = np.ptp(ll[t]) <= 0.015*np.mean(ll[t])
            if flat_h and sl > 0 and not flat_l:
                sh, ih, name, direction = 0., np.mean(hh[p]), "上升三角形", 1
            elif flat_l and sh < 0 and not flat_h:
                sl, il, name, direction = 0., np.mean(ll[t]), "下降三角形", -1
            elif sh < 0 and sl > 0 and not flat_h and not flat_l:
                name, direction = "对称三角形", 0
            else:
                continue
            if sl <= sh:
                continue
            start = int(min(p[0], t[0]))
            apex = (ih-il)/(sl-sh)
            height = (sh-sl)*start+ih-il
            upper, lower = sh*length+ih, sl*length+il
            if height <= 2*atr or upper <= lower or apex <= length:
                continue
            x = np.arange(start, length)
            closes = c[base+start:n-1]
            if np.any(closes > sh*x+ih+0.5*atr) or np.any(closes < sl*x+il-0.5*atr):
                continue

            alt = alternating_count(p, t)
            full = len(p) == 3 and len(t) == 3 and alt == 6
            span = length - start
            progress = span/(apex-start)
            signal = None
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
            if signal is None:
                continue

            # Prioritize completed 3-high/3-low geometries. A smaller valid
            # 2-touch structure is still eligible when no larger full structure alerts.
            # Tie order mirrors the Pine indicator exactly.
            rank = (int(full), span, alt, int(early), -length, -distance)
            if best_rank is None or rank > best_rank:
                geometry = dict(base=base, start=start, apex=float(apex),
                                sh=float(sh), ih=float(ih), sl=float(sl), il=float(il),
                                peaks=p.tolist(), troughs=t.tolist(), length=length,
                                upper=float(upper), lower=float(lower),
                                distance=distance, alternations=alt,
                                full_three_wave=bool(full), progress=float(progress))
                signal.update(geometry=geometry, anchor=str(df.index[base+start].date()))
                best_signal, best_rank = signal, rank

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
    if not MANUAL_TEST and previous and (NOW.date()-datetime.fromisoformat(previous["date"]).date()).days < days:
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
    notify("📊 V2.6.1 开始美股成交额前800扫描" +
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
    pending_vcp = []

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
            if signal["geometry"].get("kind") == "vcp":
                pending_vcp.append((symbol, "日线", signal, df))
            else:
                count += int(send_signal(symbol, "日线", signal, df))

        # 正常模式周线仅在本周最后交易日扫描。手动测试同时检查最近已收盘周K。
        if week_finished or MANUAL_TEST:
            w = df.resample(
                "W-FRI"
            ).agg({
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum"
            }).dropna()

            if MANUAL_TEST and not week_finished and len(w):
                # Omit this unfinished week even when Yahoo returns partial data.
                w = w.iloc[:-1]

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
                    w, wt, weekly=True
                ):
                    if signal["geometry"].get("kind") == "vcp":
                        pending_vcp.append((symbol, "周线", signal, w))
                    else:
                        count += int(send_signal(symbol, "周线", signal, w))

    for args in pending_vcp:
        count += int(send_signal(*args))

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
