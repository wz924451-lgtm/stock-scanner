"""Research only. Five-year daily/weekly shooting-star event backtest."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import scanner as sc

HORIZONS = (5, 10, 15, 20)
COST = .002  # illustrative round-trip execution cost; excludes borrow and dividends
OUT = Path("backtest_results")

def ordinary_star(row):
    o,h,l,c = (float(row[k]) for k in ("Open","High","Low","Close"))
    span = h-l
    body = abs(c-o)
    return bool(span > 0 and body <= .35*span and h-max(o,c) >= max(2*body,.60*span)
                and min(o,c)-l <= .15*span)

def candidates(df, bars, period, start, last_session_by_week):
    for j in range(24,len(bars)-1):
        star = bars.iloc[j]
        if not ordinary_star(star):
            continue
        window = bars.iloc[max(0,j-98):j+1]
        hits = sc.detect_second_shooting_star(window)
        hit = next((x for x in hits if x["stage"]=="形态预警"),None)
        confirm = bars.iloc[j+1]
        if not (confirm.Low < star.Low and confirm.High < star.High):
            continue
        confirmation_date = bars.index[j+1]
        if period=="weekly":
            confirmation_date = last_session_by_week.get(confirmation_date)
            if confirmation_date is None:
                continue
        if confirmation_date < start:
            continue
        # Confirmation is known only at bar close; execution at next available daily open.
        k = df.index.searchsorted(confirmation_date,side="right")
        if k >= len(df):
            continue
        yield k,confirmation_date, "second_advance_star" if hit else "ordinary_star_only",float(hit["stop"] if hit else star.High)

def evaluate(df,k,stop,horizon,use_stop):
    if k+horizon > len(df):
        return None
    entry = float(df.Open.iloc[k])
    if not np.isfinite(entry) or entry<=0:
        return None
    if use_stop and entry>=stop:
        return None
    w = df.iloc[k:k+horizon]
    exit_price=float(w.Close.iloc[-1])
    reason="time"
    if use_stop:
        for row in w.itertuples():
            if row.High>=stop:
                exit_price=max(stop,float(row.Open))
                reason="stop"
                break
    return (entry-exit_price)/entry-COST,reason

def self_test():
    date=pd.date_range("2020-01-01",periods=5)
    df=pd.DataFrame({"Open":[100,100,108,95,95],"High":[102,103,110,96,96],"Low":[97,98,102,94,94],"Close":[99,102,105,95,95]},index=date)
    assert abs(evaluate(df,0,105,5,True)[0]+.082)<1e-10
    assert evaluate(df,0,105,5,True)[1]=="stop"
    assert abs(evaluate(df,0,105,5,False)[0]-.048)<1e-10
    assert evaluate(df,0,105,6,True) is None
    assert ordinary_star({"Open":100,"High":110,"Low":99,"Close":100})
    assert not ordinary_star({"Open":100,"High":110,"Low":99,"Close":109})
    print("self-test passed",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--limit",type=int,default=800)
    args=ap.parse_args()
    self_test()
    if args.self_test:return
    cal=mcal.get_calendar("NYSE")
    now=sc.NOW
    schedule=cal.schedule(start_date=now.date()-pd.Timedelta(days=15),end_date=now.date())
    completed=schedule[schedule.market_close<=pd.Timestamp(now)]
    if completed.empty:raise RuntimeError("No completed session")
    end=completed.index[-1]
    sc.NOW=now.replace(year=end.year,month=end.month,day=end.day)
    start=end-pd.DateOffset(years=5)
    sc.TOP_N=args.limit
    symbols=sc.get_symbols()
    rank_data=sc.download_data(symbols,"3mo")
    if len(rank_data)<.9*len(symbols):raise RuntimeError("Ranking coverage below 90%")
    ranks=sc.rank_symbols(rank_data)
    del rank_data
    if len(ranks)<args.limit:raise RuntimeError("Insufficient ranking coverage")
    universe=ranks.symbol.tolist()
    OUT.mkdir(exist_ok=True)
    ranks.to_csv(OUT/"universe.csv",index=False)
    history=sc.download_data(universe,"7y")
    # Need up to 60 prior weekly bars before first evaluated signal.
    schedule=cal.schedule(start_date=start-pd.DateOffset(years=2),end_date=end+pd.Timedelta(days=7))
    sessions=schedule.index
    week_labels=sessions.to_period("W-FRI").end_time.normalize()
    last_week=pd.Series(sessions,index=week_labels).groupby(level=0).max()
    last_week=last_week[last_week<=end].to_dict()
    rows=[]
    coverage=[]
    for i,symbol in enumerate(universe,1):
        df=history.get(symbol)
        if df is None or df.empty:
            coverage.append({"symbol":symbol,"status":"missing"})
            continue
        df=df.loc[~df.index.duplicated()].sort_index()
        df=df.loc[df.index<=end]
        coverage.append({"symbol":symbol,"status":"ok","first":df.index[0],"last":df.index[-1]})
        w=sc.weekly_data(df,max(last_week).date())
        w=w[w.index.isin(last_week)]
        for period,bars in (("daily",df),("weekly",w)):
            for k,confirmed,group,stop in candidates(df,bars,period,start,last_week):
                for h in HORIZONS:
                    for stop_mode in (False,True):
                        result=evaluate(df,k,stop,h,stop_mode)
                        if result is None:continue
                        ret,reason=result
                        rows.append(dict(symbol=symbol,period=period,group=group,confirmation=str(confirmed.date()),entry=str(df.index[k].date()),horizon=h,stop_mode="prior_high" if stop_mode else "none",return_pct=100*ret,reason=reason))
        if i%25==0:print(f"Scanned {i}/{len(universe)}",flush=True)
    pd.DataFrame(coverage).to_csv(OUT/"coverage.csv",index=False)
    trades=pd.DataFrame(rows,columns=["symbol","period","group","confirmation","entry","horizon","stop_mode","return_pct","reason"])
    trades.to_csv(OUT/"trades.csv",index=False)
    summary=[]
    for keys,g in trades.groupby(["period","group","horizon","stop_mode"]):
        r=g.return_pct
        losses=-r[r<0].sum()
        summary.append(dict(zip(["period","group","horizon","stop_mode"],keys),samples=len(g),symbols=g.symbol.nunique(),win_rate_pct=100*(r>0).mean(),mean_return_pct=r.mean(),median_return_pct=r.median(),profit_factor=r[r>0].sum()/losses if losses>0 else None,stop_count=(g.reason=="stop").sum()))
    report=pd.DataFrame(summary)
    report.to_csv(OUT/"summary.csv",index=False)
    notes=f"""Five-year research: {start.date()} to {end.date()}
Universe: latest top {args.limit} by 20-day dollar volume, not historical membership.
Downloaded: {len(history)}/{len(universe)}. Survivorship / selection bias applies.
Signals: next completed bar breaks star low without touching star high; entry next daily open.
Weekly confirmation waits until next completed week; horizons are trading days, not weeks.
Independent overlapping events, not portfolio returns. No account exposure or drawdown inferred.
Round-trip cost {COST:.2%}; excludes borrow fees, availability, dividends and option premium.
Missing data / corporate actions may affect results. No parameter optimization; not out-of-sample.
"""
    (OUT/"notes.txt").write_text(notes,encoding="utf-8")
    print(notes,report.to_string(index=False),flush=True)
    if len(history)<.9*len(universe):raise RuntimeError("Historical coverage below 90%; results incomplete")

if __name__=="__main__":main()
