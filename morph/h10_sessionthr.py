#!/usr/bin/env python3
"""h=10 分时段因果阈值实验（独立文件，**不改 h10_signal.py**）。

唯一改动 vs 现役 h10_signal.py
-------------------------------
阈值从「全天一个 |p-.5| 分位」改为「亚/欧/美三个 UTC 时段各自一个分位」，
两段都严格只用 thr 段（早于 test）定阈值，test 月整月固定不变 → 无前视。
动机：notebook 的 session_sym 让工作日非高峰时段也能出单；这里把该机制
搬进我们自己的 49 列 h10 特征 + 1460 天窗 + es/thr 三段因果框架，
看能否在「工作日也有单」的同时把胜率守住。

以下全部与现役逐行对齐（直接 import 复用，不复制）：
  - 特征：kline_long.build + h10_signal.add_flow（49 列，与 63.32% 基线同源）
  - 数据切分：1460 天窗 / es=5% / thr=10% / STRIDE 只抽 train
  - 模型：two_legs.fit，5 seeds，ROUNDS=2000，LGB_REG 档位
  - 评估：day_id 分母为全部测试天、roll_worst、逐月/按小时诊断

env: SESSION_MODE=0|1（0=基线同口径对照，1=分时段阈值）；
     HORIZON=10 WIN_DAYS=1460 SEEDS=42,43,44,45,46 ROUNDS=2000
     START_MONTH=2026-01 END_MONTH=2026-11 TPD_LIST=2,5,8,15 PRIMARY_TPD=8
     PAYOUTS=0.80,0.828；SESSION_DEF=asia0_eu1_us2（UTC 22-08 / 08-14 / 14-22）
"""
from __future__ import annotations

import datetime as dt
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from morph import h10_signal as hs      # noqa: E402  只 import 工具，不改源文件
from morph import kline_long as kl      # noqa: E402
from morph import h3_gate_eval as ge    # noqa: E402
from morph.two_legs import add_target, fit, matrix  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

log = hs.log
HORIZON = int(os.environ.get("HORIZON", "10"))
# 标的：kl.load_raw() 用 kl.SYMBOL（import 时从 env 固定），此处按 env 覆盖
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
# BAR>1：1m → bar 分钟真 K 线重采样（复用现役 h10_signal.to_bar/build_bar，不碰源文件）
BAR = int(os.environ.get("BAR", "1"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44,45,46").split(",") if s.strip()]
ROUNDS = int(os.environ.get("ROUNDS", "2000"))
WIN_DAYS = int(os.environ.get("WIN_DAYS", "1460"))
ES_FRAC = float(os.environ.get("ES_FRAC", "0.05"))
THR_FRAC = float(os.environ.get("THR_FRAC", "0.10"))
START_MONTH = os.environ.get("START_MONTH", "2026-01")
END_MONTH = os.environ.get("END_MONTH", "2026-11")
TPD_LIST = [float(x) for x in os.environ.get("TPD_LIST", "2,5,8,15").split(",") if x.strip()]
PRIMARY_TPD = float(os.environ.get("PRIMARY_TPD", "8"))
PAYOUTS = [float(x) for x in os.environ.get("PAYOUTS", "0.80,0.828").split(",") if x.strip()]
BARS_PER_DAY = int(os.environ.get("BARS_PER_DAY", str(1440 // BAR)))
STRIDE = int(os.environ.get("STRIDE", "1"))
SESSION_MODE = os.environ.get("SESSION_MODE", "1") == "1"
# 2026-11-29 用户核心目标：工作日也能稳定出单。WORKDAY_ONLY=1 时训练/测试
# 都只保留 UTC 周一~周五（与 notebook dow<=5 同口径），看分时段阈值能否守住胜率。
WORKDAY_ONLY = os.environ.get("WORKDAY_ONLY", "0") == "1"
# 周末专线：只保留 UTC 周六/周日（用于核实 h30 周末是否真的没 edge）
WEEKEND_ONLY = os.environ.get("WEEKEND_ONLY", "0") == "1"
if WORKDAY_ONLY and WEEKEND_ONLY:
    raise SystemExit("WORKDAY_ONLY 和 WEEKEND_ONLY 不能同时为 1")
ASYM = os.environ.get("ASYM", "0") == "1"
LGB_REG = os.environ.get("LGB_REG", "base").strip().lower()
if LGB_REG not in hs.LGB_PRESETS:
    raise SystemExit(f"LGB_REG={LGB_REG} 不在 {sorted(hs.LGB_PRESETS)}")

T = time.time()


def session_ids(ct_ms: np.ndarray) -> np.ndarray:
    """UTC 时段：0=亚盘 22-08，1=欧盘 08-14，2=美盘 14-22（与 notebook get_session_ids 一致）。"""
    h = ((ct_ms // 3_600_000) % 24).astype(np.int8)
    s = np.zeros(len(h), dtype=np.int8)
    s[(h >= 8) & (h < 14)] = 1
    s[(h >= 14) & (h < 22)] = 2
    return s


def session_thresholds(pth: np.ndarray, ct_th: np.ndarray, tpd: float, q_all: float) -> np.ndarray:
    """三个时段各自在 thr 段算 |p-.5| 分位；样本不足则回退全天分位。

    分位 q = 1 - tpd/BARS_PER_DAY 对全天和各时段相同——含义是「每个时段按自己
    的分数分布挑同样比例」，从而让工作日非高峰时段也有单，而不是被全局高分时段吃掉。
    """
    if not SESSION_MODE:
        # 修复：基线分支要返回「分位对应的 |p-.5| 值」，不是分位本身
        return np.array([np.quantile(np.abs(pth - .5), q_all)])
    s_th = session_ids(ct_th)
    out = np.full(3, np.quantile(np.abs(pth - .5), q_all), dtype=np.float64)
    for sid in (0, 1, 2):
        mk = s_th == sid
        if mk.sum() >= 3000:  # thr 段该时段至少 ~2 天半的量，否则不单独定阈值
            out[sid] = np.quantile(np.abs(pth[mk] - .5), q_all)
    return out


def hit_from_scores(s: np.ndarray, ct_te: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """对称口径的 test 触发：分时段模式按各时段阈值，否则全天一个阈值。"""
    a = np.abs(s)
    if not SESSION_MODE:
        return a >= thr[0]
    s_te = session_ids(ct_te)
    return a >= thr[s_te]


def main() -> None:
    kl.SYMBOL = SYMBOL  # 覆盖模块级变量，使 kl.load_raw() 拉对应标的
    raw = kl.load_raw()
    if BAR > 1:
        raw = hs.to_bar(raw, BAR)
        df, feats = hs.build_bar(raw, BAR)
        log(f"bar={BAR}m 真 K 线重采样 | 特征 {len(feats)} 列 | HORIZON={HORIZON}m "
            f"= {HORIZON / BAR:g} 步 | BARS_PER_DAY={BARS_PER_DAY}")
    else:
        df, feats = kl.build(raw)
    df, feats = hs.add_flow(df, feats)
    df = add_target(df, HORIZON).filter(
        pl.col("target").is_not_null() & pl.col("close").is_not_null()).sort("close_time")
    if WORKDAY_ONLY or WEEKEND_ONLY:
        # 严格因果：dow 由 bar 自身时间戳决定，无前视；训练/验证/test 同步过滤
        wd = pl.col("close_time").cast(pl.Datetime("ms")).dt.weekday()
        df = df.filter(wd <= 5) if WORKDAY_ONLY else df.filter(wd >= 6)
    df = df.with_columns(
        pl.col("close_time").cast(pl.Datetime("ms")).dt.strftime("%Y-%m").alias("ym"))
    log(f"SESSION_MODE={SESSION_MODE} WORKDAY_ONLY={WORKDAY_ONLY} WEEKEND_ONLY={WEEKEND_ONLY} | 特征 {len(feats)} 列 | "
        f"{df.height:,} 行 | {df['ym'].min()}~{df['ym'].max()} | CODE_REV={hs.CODE_REV}")

    months = [m for m in sorted(df["ym"].unique().to_list()) if START_MONTH <= m <= END_MONTH]
    per_tpd: dict[float, dict[str, list]] = {
        t: dict(s=[], y=[], d=[], h=[], mon=[], ct=[]) for t in TPD_LIST}
    rows = []
    for m in months:
        m_start = int(dt.datetime.strptime(m + "-01", "%Y-%m-%d")
                      .replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
        lo = m_start - WIN_DAYS * 86_400_000
        tr_all = df.filter((pl.col("close_time") < m_start) & (pl.col("close_time") >= lo))
        te = df.filter(pl.col("ym") == m)
        if tr_all.height < 100_000 or te.height < 1000:
            log(f"[{m}] 样本不足，跳过")
            continue
        c1 = int(tr_all.height * (1 - ES_FRAC - THR_FRAC))
        c2 = int(tr_all.height * (1 - THR_FRAC))
        tr, es, th = tr_all[:c1], tr_all[c1:c2], tr_all[c2:]
        if STRIDE > 1:
            tr = tr.gather_every(STRIDE)
        Xtr, ytr = matrix(tr, feats), tr["target"].to_numpy().astype(int)
        Xes, yes = matrix(es, feats), es["target"].to_numpy().astype(int)
        Xth, Xte = matrix(th, feats), matrix(te, feats)
        pth = np.zeros(th.height)
        pte = np.zeros(te.height)
        its = []
        params_eff = dict(hs.LGB_PARAMS)
        for seed in SEEDS:
            mdl = fit(Xtr, ytr, feats, Xes, yes, seed=seed, params_override=params_eff)
            its.append(int(mdl.best_iteration))
            pth += mdl.predict(Xth, num_iteration=mdl.best_iteration) / len(SEEDS)
            pte += mdl.predict(Xte, num_iteration=mdl.best_iteration) / len(SEEDS)
        del Xtr, Xes, Xth, Xte
        y = te["target"].to_numpy().astype(np.int8)
        ct_ms = te["close_time"].to_numpy()
        days = ge.day_id(ct_ms)
        hours = ((ct_ms // 3_600_000) % 24).astype(np.int8)
        nd = len(np.unique(days))
        s = pte - .5
        ct_th = th["close_time"].to_numpy()
        line = f"[{m}] n_th={th.height:,} test={te.height:,}({nd}天) iter={int(np.mean(its))}"

        for tpd in TPD_LIST:
            q_all = 1 - tpd / BARS_PER_DAY
            if ASYM:
                if not SESSION_MODE:
                    q = 1 - (tpd / 2) / BARS_PER_DAY
                    thr_up = float(np.quantile(np.abs(pth[pth > .5] - .5), q)) if (pth > .5).sum() >= 30 else np.inf
                    thr_dn = float(np.quantile(np.abs(pth[pth < .5] - .5), q)) if (pth < .5).sum() >= 30 else np.inf
                    hit = ((s > 0) & (s >= thr_up)) | ((s < 0) & (-s >= thr_dn))
                else:
                    # 分时段 + 非对称：每个时段多空各定阈值（目标 tpd/6 每侧）
                    q = 1 - (tpd / 2) / BARS_PER_DAY
                    s_th = session_ids(ct_th)
                    s_te = session_ids(ct_ms)
                    hit = np.zeros(len(s), dtype=bool)
                    for sid in (0, 1, 2):
                        mk = s_th == sid
                        if mk.sum() < 3000:
                            continue
                        pu = pth[mk & (pth > .5)]
                        pd_ = pth[mk & (pth < .5)]
                        tu = float(np.quantile(np.abs(pu - .5), q)) if len(pu) >= 30 else np.inf
                        td = float(np.quantile(np.abs(pd_ - .5), q)) if len(pd_) >= 30 else np.inf
                        mte = s_te == sid
                        hit |= mte & (((s > 0) & (s >= tu)) | ((s < 0) & (-s >= td)))
            else:
                thr = session_thresholds(pth, ct_th, tpd, q_all)
                hit = hit_from_scores(s, ct_ms, thr)
            nb = int(hit.sum())
            if nb < 30:
                line += f" | tpd{tpd:g}:单量太少"
                continue
            w = ((s[hit] > 0).astype(int) == y[hit]).astype(np.int8)
            win = float(w.mean())
            per_tpd[tpd]["s"].append(s[hit])
            per_tpd[tpd]["y"].append(y[hit])
            per_tpd[tpd]["d"].append(days[hit])
            per_tpd[tpd]["h"].append(hours[hit])
            per_tpd[tpd]["ct"].append(ct_ms[hit])
            per_tpd[tpd]["mon"].append(win)
            if tpd == PRIMARY_TPD:
                line += f" | {nb / nd:.1f}单/天 胜率={win * 100:.2f}%"
        rows.append(dict(ym=m, nd=nd))
        log(line)

    if not rows:
        raise SystemExit("无窗口完成")
    nd_all = sum(r["nd"] for r in rows)
    ev_hdr = "".join(f"{'EV@' + format(p, 'g'):>10}" for p in PAYOUTS)
    print(f"\n{'名义tpd':>8}{'实际单/天':>10}{'n':>7}{'胜率':>9}{'SE*':>7}{ev_hdr}"
          f"{'月min':>8}{'月std':>7}{'破50%月':>8}{'滚动100min':>11}{'破50%窗':>9}")
    for tpd in TPD_LIST:
        p = per_tpd[tpd]
        if not p["y"]:
            continue
        yv = np.concatenate(p["y"])
        sv = np.concatenate(p["s"])
        w = ((sv > 0).astype(int) == yv).astype(np.int8)
        win = float(w.mean())
        se = float(np.sqrt(win * (1 - win) / max(len(w) / HORIZON, 2)))
        rmin, rbad = hs.roll_worst(w)
        mon = np.array(p["mon"])
        evs = "".join(f"{pay * win - (1 - win):>+10.3f}" for pay in PAYOUTS)
        print(f"{tpd:>8.1f}{len(w) / nd_all:>10.1f}{len(w):>7d}{win * 100:>8.2f}%{se * 100:>6.2f}%"
              f"{evs}{mon.min() * 100:>7.2f}%{mon.std() * 100:>6.2f}pp"
              f"{int((mon < .5).sum()):>5}/{len(mon)}{rmin * 100:>10.1f}%{rbad * 100:>8.1f}%")
    # 逐单落盘（供多周期组合离线精确对撞；只存时间戳/方向/胜负，体积极小）
    work = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
    tag_pref = os.environ.get("OUT_PREFIX", "sessh")
    for tpd in TPD_LIST:
        p = per_tpd[tpd]
        if not p["ct"]:
            continue
        pl.DataFrame({
            "close_time": np.concatenate(p["ct"]),
            "dir": (np.concatenate(p["s"]) > 0).astype(np.int8),
            "win": ((np.concatenate(p["s"]) > 0).astype(int) == np.concatenate(p["y"])).astype(np.int8),
        }).write_parquet(str(work / f"{tag_pref}_h{HORIZON}_tpd{tpd:g}.parquet"))
        log(f"逐单落盘 {tag_pref}_h{HORIZON}_tpd{tpd:g}.parquet: {len(p['ct'])} 单")

    p = per_tpd[PRIMARY_TPD]
    if p["mon"]:
        print(f"\n[主操作点 tpd={PRIMARY_TPD:g}] 逐月胜率：")
        print("  " + "  ".join(f"{r['ym'][2:]}:{m * 100:.1f}%"
                              for r, m in zip(rows, p["mon"])))
    log("DONE")


if __name__ == "__main__":
    main()
