#!/usr/bin/env python3
"""判定「标签口径」对 h=3 AUC 的影响（发布版 184 列 + 分钟网格，无重算特征）。

同一份 ob-dataset-vol8 + vision-base K 线，同一时序切分，只换标签：
  A close→close：现役口径，锚/结算均 1m K 线 close（预期 AUC≈0.54）
  B mid→mid   ：10s 实验口径，锚/结算均 ob_mid
  C mid→close ：锚 ob_mid、结算 K 线 close（平台实际按指数结算时的近似）
  D close→mid ：锚 K 线 close、结算 ob_mid
若 B/C/D 全部 ≈0.50 而 A≈0.54，说明「mid 做锚/结算」本身无信号，10s 补特征也救不回；
若 B/C/D 也有 ≈0.54，说明标签口径不是瓶颈，10s 弱结果来自特征不全（缺 spot/cross/L2）。

env: MONTH=2026-09  SEEDS=...  ROUNDS=600  SPLIT=temporal|random_block
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from morph import ob_kline as ok
from morph.two_legs import fit, matrix, report

MONTH = os.environ.get("MONTH", "2026-09")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44,45,46").split(",") if s.strip()]
ROUNDS = int(os.environ.get("ROUNDS", "600"))
TARGET_TPD = int(os.environ.get("TARGET_TPD", "15"))
SPLIT = os.environ.get("SPLIT", "temporal")
H = 3
T = time.time()


def log(msg: str) -> None:
    print(f"[{time.time()-T:7.1f}s] {msg}", flush=True)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    from datetime import datetime, timezone
    y, m = (int(x) for x in MONTH.split("-"))
    ms0 = int(datetime(y, m, 1, tzinfo=timezone.utc).timestamp() * 1000)
    ms1 = int(datetime(y + (m == 12), m % 12 + 1, 1,
                       tzinfo=timezone.utc).timestamp() * 1000)
    log(f"标签口径实验 {MONTH} split={SPLIT} seeds={SEEDS}")

    ob = ok.load_ob(months=[MONTH])
    kl = ok.load_kline_klines(2026) if hasattr(ok, "load_kline_klines") else None
    if kl is None:
        # 回退：直接用 release 的 1m K 线 parquet
        import requests
        url = f"https://github.com/bailiang0369/bn_hisdata/releases/download/vision-base/BTCUSDT_1m_klines_2026.parquet"
        p = Path("/tmp/kl_2026.parquet")
        if not p.exists():
            log(f"下载 K 线 {url}")
            r = requests.get(url, timeout=300)
            r.raise_for_status()
            p.write_bytes(r.content)
        kl = pl.read_parquet(p)
    log(f"ob={ob.height:,}x{ob.width} kl={kl.height:,}x{kl.width}")

    # K 线 close_time / close 列（vision-base 原始 K 线 open_time + interval）
    log(f"K线列: {kl.columns[:12]}")
    if "close_time" not in kl.columns:
        ot = "open_time" if "open_time" in kl.columns else "open_ms"
        if ot not in kl.columns:
            raise SystemExit(f"K线缺时间列: {kl.columns}")
        kl = kl.with_columns((pl.col(ot) + 60_000).cast(pl.Int64).alias("close_time"))
    kl = kl.select("close_time", pl.col("close").alias("k_close")).unique(
        subset=["close_time"], keep="last")

    d = (ob.filter((pl.col("close_time") >= ms0) & (pl.col("close_time") < ms1))
         .join(kl, on="close_time", how="left")
         .filter(pl.col("k_close").is_not_null() & pl.col("ob_f_mid").is_not_null())
         .sort("close_time"))
    cols = [c for c in d.columns if c.startswith("ob_")]   # 全部 184 列（含 ob_f_mid）
    log(f"样本 {d.height:,} 行 × {len(cols)} 列")

    # 未来 H 分钟的 ob_mid / k_close（key 减 H*60000 后 join 到 t 行）
    for nm, src in (("f_mid", "ob_f_mid"), ("f_close", "k_close")):
        fut = d.select((pl.col("close_time") - H * 60_000).alias("close_time"),
                       pl.col(src).alias(nm))
        d = d.join(fut, on="close_time", how="left")
    d = d.filter(pl.col("f_mid").is_not_null() & pl.col("f_close").is_not_null())

    # 标签口径
    d = d.with_columns([
        (pl.col("f_close") > pl.col("k_close")).cast(pl.Int8).alias("y_close_close"),
        (pl.col("f_mid") > pl.col("ob_f_mid")).cast(pl.Int8).alias("y_mid_mid"),
        (pl.col("f_close") > pl.col("ob_f_mid")).cast(pl.Int8).alias("y_mid_close"),
        (pl.col("f_mid") > pl.col("k_close")).cast(pl.Int8).alias("y_close_mid"),
    ])
    log("标签正类率: " + ", ".join(
        f"{c}={d[c].mean():.4f}" for c in
        ("y_close_close", "y_mid_mid", "y_mid_close", "y_close_mid")))

    # 时序切分（3m block，block 顺序）
    blk = (d["close_time"].to_numpy() // (H * 60_000)).astype(np.int64)
    ublk = np.unique(blk)
    if SPLIT == "random_block":
        np.random.default_rng(42).shuffle(ublk)
    ntr, nva = int(len(ublk) * .64), int(len(ublk) * .16)
    btr, bva = set(ublk[:ntr]), set(ublk[ntr:ntr + nva])
    m_tr, m_va = np.isin(blk, list(btr)), np.isin(blk, list(bva))
    m_te = ~m_tr & ~m_va
    tr, va, te = d.filter(pl.Series(m_tr)), d.filter(pl.Series(m_va)), d.filter(pl.Series(m_te))
    Xtr, Xva, Xte = matrix(tr, cols), matrix(va, cols), matrix(te, cols)
    dva, dte = (va["close_time"].to_numpy() // 86_400_000,
                te["close_time"].to_numpy() // 86_400_000)
    log(f"切分 train={tr.height:,} val={va.height:,} test={te.height:,}")

    for ycol in ("y_close_close", "y_mid_mid", "y_mid_close", "y_close_mid"):
        ytr, yva, yte = (tr[ycol].to_numpy().astype(int),
                         va[ycol].to_numpy().astype(int),
                         te[ycol].to_numpy().astype(int))
        pva = np.zeros(len(va))
        pte = np.zeros(len(te))
        for seed in SEEDS:
            m = fit(Xtr, ytr, cols, Xva, yva, seed=seed)
            pva += m.predict(Xva) / len(SEEDS)
            pte += m.predict(Xte) / len(SEEDS)
        auc_va, auc_te = roc_auc_score(yva, pva), roc_auc_score(yte, pte)
        w_va = report(ycol + " val", pva - .5, yva, dva)
        w_te = report(ycol + " test", pte - .5, yte, dte)
        log(f"SUMMARY {ycol}: AUC val={auc_va:.4f} test={auc_te:.4f} "
            f"@日均{TARGET_TPD} val={w_va*100:.2f}% test={w_te*100:.2f}%")
    log("DONE")


if __name__ == "__main__":
    main()
