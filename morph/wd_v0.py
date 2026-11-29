#!/usr/bin/env python3
"""工作日 H30/H60 v0 复核：在 Kaggle 上执行外部 notebook 的核心 cell，加严格诊断。

设计要点
--------
- notebook（事件合约test.ipynb）的 cell 1/3/4/5 原样 exec，避免手工移植 300 行特征工程出错；
  唯一替换：cell 2 的 ensure_parquet → 项目 morph.ob_kline.fetch（同一 release、带重试续传）。
- 该 notebook 的 `valid_df = df.filter(dow <= 5)` 全程只保留 UTC 周一到周五，
  所以 n_days / 日均都是**工作日**口径，不是自然日。
- 新增诊断（本项目判据，notebook 汇总表看不到）：
  1) 逐月 win/n/EV，看 2026-11 单月（项目 §45.2.1 的样本外教训）；
  2) H30+H60 组合按天单量分布（回答"每天加起来的几单"是否稳定）；
  3) 与项目现役 h10 工作日专模（§46.3/§46.5）的日收益对照。

env: SMOKE=1 只跑 H30 BTC 最近 3 个月验证代码；SYMBOLS=BTC,ETH；
     SEEDS=42,101,202；START_H30=2025-07；START_H60=2024-01；
     END_MONTH=2026-11；PAYOUT=0.85；STRIDE=1（训练抽样，只抽 train 不动 es/val/test）。
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

ROOT = Path(__file__).resolve().parent.parent
T0 = time.time()

SMOKE = os.environ.get("SMOKE", "0") == "1"
SYMBOLS = [s.strip() for s in os.environ.get("SYMBOLS", "BTC,ETH").split(",") if s.strip()]
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,101,202").split(",") if s.strip()]
START_H30 = os.environ.get("START_H30", "2025-07")
START_H60 = os.environ.get("START_H60", "2024-01")
END_MONTH = os.environ.get("END_MONTH", "2026-11")
PAYOUT = float(os.environ.get("PAYOUT", "0.85"))
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/working"))


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def _install_catboost() -> None:
    try:
        import catboost  # noqa: F401
    except ImportError:
        log("catboost 未预装，安装中 ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "catboost"], check=True)


def _load_core():
    """把 notebook 的 cell 1/3/4/5 原样 exec 到独立 namespace。"""
    nb_path = ROOT / "事件合约test.ipynb"
    if not nb_path.exists():
        raise SystemExit(f"找不到 notebook: {nb_path}（确认已 git add/commit/push）")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    chunks = []
    for idx in (1, 3, 4, 5):
        src = "".join(nb["cells"][idx]["source"])
        # 去掉 Colab 的 !pip 行（依赖已由 bootstrap 处理，catboost 单独装）
        src = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith("!"))
        chunks.append(src)
        log(f"载入 notebook cell {idx}: {len(src)} 字符")
    ns: dict = {"__name__": "wd_v0_core", "__file__": str(nb_path)}
    exec("\n\n".join(chunks), ns)
    log(f"核心载入完成：build_v0_dataset / run_v0_backtest / summarize_df")
    return ns


def _make_ensure_parquet(ns):
    """用项目 ob_kline.fetch 替换 notebook 的下载函数（同一 vision-base release）。"""
    from morph import ob_kline as ok

    def ensure_parquet(token: str, force_rebuild: bool = False):
        cache = Path(os.environ.get("CACHE_DIR", "/tmp/bn_hisdata_cache"))
        cache.mkdir(parents=True, exist_ok=True)
        out = cache / f"{token}.parquet"
        if out.exists() and not force_rebuild:
            log(f"复用已合并 {out.name}")
            return str(out)
        assets = ok._assets(ok.KLINE_TAG)
        # 与 notebook 原逻辑一致：资产名含 token 且为 parquet（实际形如 BTCUSDT_1m_klines_2024.parquet）
        have = sorted(n for n in assets if token in n and n.endswith(".parquet"))
        if not have:
            raise SystemExit(f"{ok.KLINE_TAG} 里没有 {token} 的 1m K 线（资产={list(assets)}）")
        frames = []
        for n in have:
            p = ok.fetch(ok.KLINE_TAG, n)
            frames.append(pl.read_parquet(p))
            log(f"下载 {n}: {frames[-1].height:,} 行")
        df = pl.concat(frames, how="vertical_relaxed")
        cols_needed = {
            "close_time", "open", "high", "low", "close",
            "um_buy_vol", "um_sell_vol", "um_count",
            "spot_close", "spot_buy_vol", "spot_sell_vol", "spot_count",
        }
        missing = cols_needed - set(df.columns)
        if missing:
            raise SystemExit(f"{token} 源数据缺列: {sorted(missing)}（实际列={df.columns}）")
        df = df.unique(subset=["close_time"], keep="last").sort("close_time")
        df.select(sorted(cols_needed)).write_parquet(str(out))
        log(f"合并完成 {out.name}: {df.height:,} 行")
        return str(out)

    ns["ensure_parquet"] = ensure_parquet


def _monthly_rows(sdf: pl.DataFrame, n_days: int, cd: int, version: str, token: str,
                  payout: float) -> list[dict]:
    """逐月 win/n/EV；注意 sdf 的 dt 是 datetime，ym 是 'YYYY-MM'。"""
    if sdf.height == 0:
        return []
    sub = sdf[ns_cooldown(sdf["dt"].to_numpy(), cd)]
    rows = []
    for key, g in sub.group_by("ym", maintain_order=True):
        # Polars group_by 迭代返回 (key_tuple, df)，需解包成标量否则 CSV 报 nested data
        ym = key[0] if isinstance(key, tuple) else key
        w = float(g["win"].mean())
        ev = w * payout - (1.0 - w)
        rows.append(dict(version=version, token=token, ym=ym, n=g.height,
                         wr=round(w * 100, 2), ev=round(ev, 4)))
    return rows


# 由 _load_core 注入的冷却函数（避免重复实现）
ns_cooldown = None


def _daily_distribution(sdf: pl.DataFrame, cd: int) -> dict:
    """按天统计单量，回答"每天加起来有几单"是否稳定。"""
    if sdf.height == 0:
        return dict(days=0)
    sub = sdf[ns_cooldown(sdf["dt"].to_numpy(), cd)]
    daily = sub.group_by(pl.col("dt").dt.date().alias("day")).agg(pl.len().alias("n"))
    n = daily["n"].to_numpy()
    return dict(
        days=len(n), total=int(n.sum()), mean=round(float(n.mean()), 2),
        median=float(np.median(n)), p10=float(np.percentile(n, 10)),
        p90=float(np.percentile(n, 90)), zero_days=int((n == 0).sum()),
        max=int(n.max()),
    )


def main() -> None:
    global ns_cooldown
    _install_catboost()
    ns = _load_core()
    _make_ensure_parquet(ns)
    ns_cooldown = ns["apply_time_cooldown"]
    run_v0 = ns["run_v0_backtest"]
    summarize = ns["summarize_df"]

    paths = {t: ns["ensure_parquet"](t) for t in SYMBOLS}
    if SMOKE:
        start_h30, start_h60 = "2026-09", "2026-09"
        log("SMOKE 模式：只跑 2026-09~ 的 H30/H60")
    else:
        start_h30, start_h60 = START_H30, START_H60

    # 关键：notebook 内部 PAYOUT 是硬编码 0.85；这里覆盖成 env（用户明确 h30/h60 >=0.85）
    ns["PAYOUT"] = PAYOUT
    ns["BREAKEVEN_WR"] = 1.0 / (1.0 + PAYOUT)

    results = {}
    for ver, start in (("H30_v0", start_h30), ("H60_v0", start_h60)):
        for token in SYMBOLS:
            sdf, n_days = run_v0(ver, token, paths[token], test_start=start)
            results[(ver, token)] = (sdf, n_days)
            sdf.write_parquet(str(WORK / f"wd_v0_{ver}_{token}.parquet"))
            log(f"落盘逐笔 wd_v0_{ver}_{token}.parquet: {sdf.height} 单")
            gc.collect()

    # ---- 1. 汇总表（notebook 原口径）----
    rows = []
    cd_map = {"H30_v0": (3, 30), "H60_v0": (30, 60)}
    for ver, cds in cd_map.items():
        for cd in cds:
            for token in SYMBOLS:
                sdf, n_days = results[(ver, token)]
                r = summarize(f"{ver} ({start_h30}~)" if ver == "H30_v0" else f"{ver} ({start_h60}~)",
                              token, sdf, n_days, cd)
                rows.append(r)
    summary = pl.DataFrame(rows)
    log("=" * 90)
    log("NOTEBOK 原口径汇总（工作日）")
    with pl.Config(tbl_rows=30, tbl_cols=15, tbl_width_chars=240):
        print(summary)

    # ---- 2. 逐月明细（本项目判据）----
    monthly = []
    for (ver, token), (sdf, n_days) in results.items():
        cd = 30 if ver == "H30_v0" else 60
        monthly.extend(_monthly_rows(sdf, n_days, cd, ver, token, PAYOUT))
    mdf = pl.DataFrame(monthly)
    mdf.write_csv(str(WORK / "wd_v0_monthly.csv"))
    log("=" * 90)
    log("逐月明细：胜率 / 单量 / EV（看 2026-11 单月）")
    with pl.Config(tbl_rows=80, tbl_cols=10, tbl_width_chars=200):
        print(mdf)

    # ---- 3. 2026-11 单月 ----
    oos = mdf.filter(pl.col("ym") == END_MONTH)
    log("=" * 90)
    log(f"样本外单月 {END_MONTH}")
    print(oos if oos.height else "(无数据)")

    # ---- 4. H30+H60 组合日单量分布 ----
    log("=" * 90)
    log("H30+H60 组合按天单量分布（BTC / ETH / 合并）")
    for token in SYMBOLS:
        h30, _ = results[("H30_v0", token)]
        h60, _ = results[("H60_v0", token)]
        # H60 从 2024 开始，H30 从 2025-07 开始；对齐到 H30 的月份再做组合
        cutoff = np.datetime64(start_h30 + "-01")
        h30_recent = h30.filter(pl.col("dt") >= cutoff)
        h60_recent = h60.filter((pl.col("ym") >= start_h30) & (pl.col("dt") >= cutoff))
        combo = pl.concat([h30_recent, h60_recent])
        d = _daily_distribution(combo, 30)
        log(f"  {token} H30(cd30)+H60(cd30): {d}")

    log(f"完成，耗时 {time.time() - T0:.0f}s；逐月明细 → {WORK / 'wd_v0_monthly.csv'}")


if __name__ == "__main__":
    main()
