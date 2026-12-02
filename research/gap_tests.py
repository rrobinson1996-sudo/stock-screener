"""
Gap tests (Dec 2026): is the system leaving reliable returns on the table?
Research only. Nothing here changes the live rules.

All rules and pass rules below were written BEFORE any result was seen.
Periods are split by signal date: P1 = Aug 2021 - Dec 2023 (incl. the 2022 bear),
P2 = Jan 2024 - 2026. A rule passes only if it passes in BOTH periods.
No variants beyond the ones listed here get run.

TEST 1 - Are the live exits costing money?
  The backtest (+4.6 pts per trade vs QQQ) exits only at the fixed 5xATR stop or
  at the close of day 60. The live positions check (positions.py) also sells when
  health is Broken (Trend gate fails, e.g. a close under the 50-day, or the RS P&F
  chart flips to SELL), sells before earnings when the gain is smaller than the stop
  distance, and after day 60 keeps holding while health is Strong. None of that was
  in the backtest. Exit versions, applied to the same BUY new entries:
    A  Tested:        stop, or close of day 60
    B  Live ladder:   stop; Broken -> sell next open; earnings within 7 days with
                      gain < stop distance -> sell next open; from day 60 hold while
                      Strong, sell next open once not Strong (cap 250 days)
    C  A + the Broken exit only (60-day cap)
    D  A + the day-60 extension only (hold while Strong, cap 250 days)
  The red-flag rule can't be replayed (no headline history), so it is left out.
  Metric: average excess return vs QQQ per trade, each trade measured against QQQ
  over its own holding window.
  PASS RULE: a live exit rule (B, C or D) earns its place only if its average excess
  beats A's by at least 0.5 points in BOTH periods. Otherwise the simpler, tested
  exit (A) is the better rule. A loss of 0.5+ points in both periods means the live
  rule is actively costing money.

TEST 2 - Idle satellite cash.
  With 1% risk and a 5xATR stop each position is only about 4-8% of the satellite,
  and nothing is bought in CAUTION markets, so much of the satellite waits in a
  money-market fund. Portfolio simulation, $10,000 start, each period run fresh,
  exits = version A, BUY new entries from the weekly backtest (the live screener runs
  daily, so this undercounts entries), 1% of equity risked per trade, no ticker held
  twice, no costs:
    X  idle money in T-bills (BIL)    - the current plan
    Y  idle money in QQQ, sold as needed to fund each BUY
  PASS RULE: Y is worth adopting only if, in BOTH periods, its CAGR beats X's by at
  least 2 points a year AND its max drawdown is no deeper than QQQ buy-and-hold's.
  Also reported, not a pass rule: X and Y vs simply holding QQQ.

TEST 3 - Stocks rising while the market falls (Rob's example).
  CAUTION-market rows only (regime gate off). Counted once when a stock enters the group.
    G1 every other gate passes and score >= 60 (the system's own leaders)
    G2 looser: Trend gate passes, momentum rank top 20%, RS P&F on a BUY
  PASS RULE: a CAUTION-market buy rule is considered only if, in BOTH periods, the
  group has N >= 30, average 60-day excess vs QQQ >= +2 points and a median excess
  above 0. Otherwise the regime gate stays as it is.

Caveats: current NASDAQ-100 members only (survivorship bias flatters stock returns,
less so the A-vs-B comparisons); overlapping trades; no costs or taxes.
"""

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import wyckoff_pnf_screener as W  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
CFG = W.CONFIG
SPLIT = "2024-01-01"
STRONG_OK_FAILS = {"Regime", "NotExtended", "NoEarnings", "RoomToTarget"}   # as positions.py
HOLD, CAP = 60, 250


def log(*a):
    print(*a, flush=True)


def health(chk):
    """Same logic as positions.health_of."""
    if chk is None:
        return "Unknown"
    failed = {f for f in str(chk.get("Failed") or "").split(",") if f}
    rs_sig = str(chk.get("RS") or "-/-").split("/")[-1]
    if "Trend" in failed or rs_sig == "SELL":
        return "Broken"
    if failed <= STRONG_OK_FAILS and float(chk.get("Score") or 0) >= 60:
        return "Strong"
    return "Fading"


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tickers = W.load_nasdaq100()
    data = W.download_data(list(tickers) + ["BIL"], CFG, CFG["bt_history"])
    earnings = W.fetch_earnings(tickers)
    bt = W.run_backtest(CFG, tickers, data, earnings)
    bench, prepared, mom_pct = W.prepare(tickers, data, CFG)
    log(f"backtest done in {time.time() - t0:.0f}s")

    # ------------------------------------------------------------ TEST 1
    cache = {}

    def chk_at(t, j):
        key = (t, j)
        if key not in cache:
            df, rs = prepared[t]
            d = df.index[j]
            try:
                bpos = bench.index.get_loc(d)
                ro = bool(bench["risk_on"].iloc[bpos])
                cache[key] = W.evaluate(t, df, rs, d, mom_pct.at[d, t], ro, earnings.get(t), CFG)
            except Exception:
                cache[key] = None
        return cache[key]

    bo, bc = bench["Open"], bench["Close"]

    def sim(t, d, stop, v):
        """Returns (exit bar, exit price, 'open'|'close'|'stop', censored)."""
        df, _ = prepared[t]
        o, lo, c = (df[k].to_numpy() for k in ("Open", "Low", "Close"))
        pos = df.index.get_loc(pd.Timestamp(d))
        if pos + 1 >= len(df):
            return None
        entry = o[pos + 1]
        risk = (entry - stop) / entry
        ed = earnings.get(t)
        cap = HOLD if v in ("A", "C") else CAP
        pending = False
        for k in range(1, cap + 1):
            j = pos + k
            if j >= len(df):
                return (len(df) - 1, c[-1], "close", True)
            if pending:
                return (j, o[j], "open", False)
            if lo[j] <= stop:
                return (j, stop if k == 1 else min(o[j], stop), "stop", False)
            if v in ("A", "C") and k == HOLD:
                return (j, c[j], "close", False)
            days = k - 1                       # bars after the entry date, as positions.py
            if v in ("B", "C") or (v == "D" and days >= HOLD):
                h = health(chk_at(t, j))
                if v in ("B", "C") and h == "Broken":
                    pending = True
                    continue
                if v == "B" and ed is not None:
                    ne = W.next_earnings(ed, df.index[j])
                    if ne is not None and 0 <= (pd.Timestamp(ne) - df.index[j]).days <= 7 \
                            and c[j] / entry - 1 < risk:
                        pending = True
                        continue
                if v in ("B", "D") and days >= HOLD and h in ("Fading", "Broken"):
                    pending = True
                    continue
        return (pos + cap, c[pos + cap], "close", False)

    ent = bt[bt["NewEntry"]].copy()
    log(f"{len(ent)} BUY new entries; simulating exits A-D...")
    recs = []
    for n, r in enumerate(ent.itertuples(index=False)):
        t, d, stop = r.Ticker, r.Date, r.Stop
        df, _ = prepared[t]
        pos = df.index.get_loc(pd.Timestamp(d))
        if pos + 1 >= len(df):
            continue
        entry = df["Open"].iloc[pos + 1]
        ed_date = df.index[pos + 1]
        rec = dict(Ticker=t, Date=d, Score=r.Score, entry=entry, stop=stop, entry_date=ed_date)
        for v in "ABCD":
            if entry <= stop:
                rec[f"ret_{v}"], rec[f"ex_{v}"], rec[f"days_{v}"], rec[f"cens_{v}"] = 0.0, 0.0, 1, False
                rec[f"xbar_{v}"], rec[f"xpx_{v}"], rec[f"xkind_{v}"] = pos + 1, entry, "open"
                continue
            j, px, kind, cens = sim(t, d, stop, v)
            xd = df.index[j]
            q0 = bo.get(ed_date, np.nan)
            q1 = bo.get(xd, np.nan) if kind == "open" else bc.get(xd, np.nan)
            ret = px / entry - 1
            rec.update({f"ret_{v}": ret, f"ex_{v}": ret - (q1 / q0 - 1), f"days_{v}": j - pos,
                        f"cens_{v}": cens, f"xbar_{v}": j, f"xpx_{v}": px, f"xkind_{v}": kind})
        recs.append(rec)
        if (n + 1) % 50 == 0:
            log(f"  {n + 1}/{len(ent)} trades, {time.time() - t0:.0f}s")
    tr = pd.DataFrame(recs)
    tr.to_csv(os.path.join(OUT, "test1_trades.csv"), index=False)

    lines = ["TEST 1 - exits (BUY new entries). ex = avg excess vs QQQ per trade, points.", ""]
    per = (("P1 2021-23", tr["Date"] < SPLIT), ("P2 2024-26", tr["Date"] >= SPLIT), ("All", tr["Date"] > ""))
    rows = []
    for pn, m in per:
        g = tr[m]
        for v in "ABCD":
            rows.append(dict(Period=pn, Exit=v, N=len(g),
                             Avg_excess=round(g[f"ex_{v}"].mean() * 100, 2),
                             Med_excess=round(g[f"ex_{v}"].median() * 100, 2),
                             Avg_return=round(g[f"ret_{v}"].mean() * 100, 2),
                             Win_pct=round((g[f"ret_{v}"] > 0).mean() * 100, 1),
                             Worst=round(g[f"ret_{v}"].min() * 100, 1),
                             Avg_days=round(g[f"days_{v}"].mean(), 1),
                             Censored=int(g[f"cens_{v}"].sum())))
    t1 = pd.DataFrame(rows)
    lines.append(t1.to_string(index=False))
    lines.append("")
    verdict = []
    for v in "BCD":
        diffs = []
        for pn, _ in per[:2]:
            a = t1[(t1.Period == pn) & (t1.Exit == "A")].Avg_excess.iloc[0]
            b = t1[(t1.Period == pn) & (t1.Exit == v)].Avg_excess.iloc[0]
            diffs.append(round(b - a, 2))
        status = ("PASS (earns its place)" if all(x >= 0.5 for x in diffs)
                  else "COSTS MONEY in both periods" if all(x <= -0.5 for x in diffs)
                  else "FAIL (no clear value; tested exit A is the better rule)")
        verdict.append(f"  {v} minus A: P1 {diffs[0]:+.2f}, P2 {diffs[1]:+.2f} -> {status}")
    lines += ["Pass rule: beat A by >= 0.5 pts in BOTH periods."] + verdict
    # how often does each live rule fire?
    lines.append("")
    lines.append(f"Share of trades where B exited before day 60 for a non-stop reason: "
                 f"{((tr['days_B'] < HOLD) & (tr['xkind_B'] == 'open')).mean() * 100:.1f}%")
    lines.append(f"Share of trades extended past day 61 under D: {(tr['days_D'] > HOLD + 1).mean() * 100:.1f}%")
    txt1 = "\n".join(lines)
    log(txt1)

    # ------------------------------------------------------------ TEST 2
    bil = data["BIL"]

    def portfolio(start, end, sleeve_sym):
        dates = bench.index[(bench.index >= start) & (bench.index <= end)]
        sl = bil if sleeve_sym == "BIL" else data["QQQ"]
        slo, slc = sl["Open"].reindex(dates).ffill(), sl["Close"].reindex(dates).ffill()
        units = 10_000 / slo.iloc[0]
        held = {}          # ticker -> dict(shares, xbar_date, xpx, xkind)
        trades = tr[(tr["entry_date"] >= dates[0]) & (tr["entry_date"] <= dates[-1])]
        by_day = {d: g.sort_values("Score", ascending=False) for d, g in trades.groupby("entry_date")}
        eq_prev = 10_000.0
        eq, expo = [], []
        for d in dates:
            # exits at the open or at the stop (released before new buys)
            for t in list(held):
                h = held[t]
                if h["xd"] <= d and h["kind"] in ("open", "stop"):
                    units += h["sh"] * h["px"] / slo[d]
                    del held[t]
            for r in by_day.get(d, pd.DataFrame()).itertuples(index=False):
                if r.Ticker in held:
                    continue
                per_sh = r.entry - r.stop
                if per_sh <= 0:
                    continue
                cost = min(0.01 * eq_prev / per_sh * r.entry, units * slo[d])
                if cost < 50:
                    continue
                units -= cost / slo[d]
                df = prepared[r.Ticker][0]
                held[r.Ticker] = dict(sh=cost / r.entry, xd=df.index[int(r.xbar_A)],
                                      px=r.xpx_A, kind=r.xkind_A)
            for t in list(held):
                h = held[t]
                if h["xd"] <= d and h["kind"] == "close":
                    units += h["sh"] * h["px"] / slc[d]
                    del held[t]
            stock_val = 0.0
            for t, h in held.items():
                cl = prepared[t][0]["Close"]
                stock_val += h["sh"] * float(cl.asof(d))
            e = units * slc[d] + stock_val
            eq.append(e)
            expo.append(stock_val / e)
            eq_prev = e
        s = pd.Series(eq, index=dates)
        return s, float(np.mean(expo))

    def stats(s):
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
        dd = (s / s.cummax() - 1).min()
        return cagr * 100, dd * 100

    lines = ["TEST 2 - idle satellite cash. $10,000 start, each period run fresh.", ""]
    first = pd.Timestamp(tr["entry_date"].min())
    spans = (("P1 2021-23", first, pd.Timestamp("2023-12-29")),
             ("P2 2024-26", pd.Timestamp("2024-01-02"), bench.index[-1]))
    res2 = []
    for pn, s0, s1 in spans:
        x, ex_x = portfolio(s0, s1, "BIL")
        y, ex_y = portfolio(s0, s1, "QQQ")
        q = data["QQQ"]["Close"].loc[s0:s1]
        b = bil["Close"].loc[s0:s1]
        for name, ser, ex in (("X idle in T-bills", x, ex_x), ("Y idle in QQQ", y, ex_y),
                              ("QQQ buy-and-hold", q, 1.0), ("T-bills only", b, 0.0)):
            c, dd = stats(ser)
            res2.append(dict(Period=pn, Version=name, CAGR=round(c, 2), MaxDD=round(dd, 1),
                             Avg_in_stocks_pct=round(ex * 100, 1) if "idle" in name else None,
                             End_value=round(float(ser.iloc[-1] / ser.iloc[0] * 10_000))))
    t2 = pd.DataFrame(res2)
    lines.append(t2.to_string(index=False))
    ok = []
    for pn, _, _ in spans:
        g = t2[t2.Period == pn].set_index("Version")
        gain = g.at["Y idle in QQQ", "CAGR"] - g.at["X idle in T-bills", "CAGR"]
        dd_ok = g.at["Y idle in QQQ", "MaxDD"] >= g.at["QQQ buy-and-hold", "MaxDD"]
        ok.append(gain >= 2 and dd_ok)
        lines.append(f"  {pn}: Y - X CAGR {gain:+.2f} pts/yr; Y drawdown no deeper than QQQ: {dd_ok}")
    lines.append("Pass rule: Y beats X by >= 2 pts/yr AND drawdown no deeper than QQQ, BOTH periods -> "
                 + ("PASS" if all(ok) else "FAIL"))
    txt2 = "\n".join(lines)
    log(txt2)

    # ------------------------------------------------------------ TEST 3
    b3 = bt.copy()
    failed = b3["Failed"].fillna("").astype(str)
    caution = ~b3["RiskOn"].astype(bool)
    g1 = caution & (failed == "Regime") & (b3["Score"] >= CFG["buy_score"])
    trend_ok = ~failed.str.contains("Trend")
    g2 = caution & trend_ok & (b3["MomPct"] >= 80) & b3["RS"].astype(str).str.endswith("/BUY")

    def entries(mask):
        m = mask.astype(bool)
        prev = m.groupby(b3["Ticker"]).shift(1, fill_value=False).astype(bool)
        return m & ~prev

    lines = ["TEST 3 - buying leaders in CAUTION markets (counted once on entering the group).", ""]
    res3 = []
    for gname, gm in (("G1 system leaders, CAUTION", g1), ("G2 rising vs falling market", g2)):
        em = entries(gm)
        for pn, pm in (("P1 2021-23", b3["Date"] < SPLIT), ("P2 2024-26", b3["Date"] >= SPLIT)):
            g = b3[em & pm]
            res3.append(dict(Group=gname, Period=pn, N=len(g),
                             Avg_excess60=round(g["ex60"].mean() * 100, 2) if len(g) else None,
                             Med_excess60=round(g["ex60"].median() * 100, 2) if len(g) else None,
                             Avg_return60=round(g["ret60"].mean() * 100, 2) if len(g) else None,
                             Beat_QQQ_pct=round((g["ex60"] > 0).mean() * 100, 1) if len(g) else None,
                             StopTrade_avg=round(g["trade"].mean() * 100, 2) if len(g) else None))
    t3 = pd.DataFrame(res3)
    lines.append(t3.to_string(index=False))
    for gname in t3.Group.unique():
        g = t3[t3.Group == gname]
        p = all((g.N >= 30) & (g.Avg_excess60 >= 2) & (g.Med_excess60 > 0))
        lines.append(f"  {gname}: {'PASS' if p else 'FAIL'}")
    cd = bench.index[~bench["risk_on"]]
    cd = cd[cd >= pd.Timestamp(b3["Date"].min())]
    lines.append(f"CAUTION trading days in the test window: {len(cd)} "
                 f"(P1 {int((cd < SPLIT).sum())}, P2 {int((cd >= SPLIT).sum())})")
    txt3 = "\n".join(lines)
    log(txt3)

    with open(os.path.join(OUT, "results.txt"), "w") as f:
        f.write(f"Run {pd.Timestamp.now(tz='America/New_York'):%Y-%m-%d %H:%M} ET, "
                f"{len(prepared)} tickers, data to {bench.index[-1].date()}\n\n")
        f.write(txt1 + "\n\n" + txt2 + "\n\n" + txt3 + "\n")
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
