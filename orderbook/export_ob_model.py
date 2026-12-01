#!/usr/bin/env python3
"""订单簿 h3ob 模型导出（Kaggle kernel，实盘部署产物）。

口径（与 orderbook/weight_eval.py 评估底座逐位对齐）：
  数据   ob_BTCUSDT.parquet（bn_hisdata Release ob-dataset-vol8，全窗口 185 列）
         × vision-base K 线 close（按 close_time join），特征 = ob 184 列（null 交给 LGB）
  标签   target = close[t+3min] > close[t]（连接键 close_time − H·60s，与 add_target 同口径）
  模型   LightGBM BASE（znorm_eval）/ 5 seeds / early_stopping(50) on es
  切分   时序三段：train / es 5% / thr 10%（尾部），段间留 H 行隔离防标签越段
  阈值   thr 段 |p-0.5| 的 (1-TPD/1440) 分位（与 h3_signal.calibrate 同口径），TPD=15
  产物   /kaggle/working/h3ob/{meta.json, models/m0~4.txt}

环境变量：TPD / ROUNDS / SEEDS / ES_FRAC / THR_FRAC / END / PAYOUT / MONTH
全部参数有默认值，无 env 也能跑。参考：live_sim/export_model.py（K 线版导出器）。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import requests

try:
    import lightgbm as lgb
except ImportError:
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"], check=True)
    import lightgbm as lgb


def log(m):
    print(m, flush=True)


# ---------------- 参数（env 可覆盖） ----------------
H = 3
SYMBOL = "BTCUSDT"
CFG = "h3ob"
MONTH = os.environ.get("MONTH", "2026-12")
END = os.environ.get("END", "2026-11-30")            # 训练数据截止日（含）
TPD = float(os.environ.get("TPD", "15"))
ROUNDS = int(os.environ.get("ROUNDS", "2000"))
ES_FRAC = float(os.environ.get("ES_FRAC", "0.05"))
THR_FRAC = float(os.environ.get("THR_FRAC", "0.10"))
PAYOUT = float(os.environ.get("PAYOUT", "0.8"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44,45,46").split(",") if s.strip()]
BARS_PER_DAY = 1440
BAR_MS = 60_000

BASE = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=63,
            feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
            min_child_samples=100, verbose=-1)

GH_REPO = "bailiang0369/bn_hisdata"
OB_URL = f"https://github.com/{GH_REPO}/releases/download/ob-dataset-vol8/ob_BTCUSDT.parquet"
KL_URLS = [f"https://github.com/{GH_REPO}/releases/download/vision-base/"
           f"BTCUSDT_1m_klines_{y}.parquet" for y in (2025, 2026)]
CACHE = Path("/tmp/data")
OUT = Path("/kaggle/working") / CFG


def _stream(url: str, name: str) -> Path:
    """Range 续传下载（与 weight_eval._stream 同逻辑）。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    dst = CACHE / name
    part = dst.with_name(dst.name + ".part")
    for att in range(1, 9):
        if dst.exists():
            return dst
        have = part.stat().st_size if part.exists() else 0
        hh = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=hh, stream=True, timeout=900,
                              allow_redirects=True) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
            part.replace(dst)
            return dst
        except Exception as e:
            got = part.stat().st_size if part.exists() else 0
            log(f"[dl] {name} 第{att}次中断: {e}（已 {got / 1e6:.0f}MB）")
            time.sleep(min(30, 3 * att))
    raise SystemExit(f"下载 {name} 未完成")


def main() -> int:
    t0 = time.time()
    # ---------------- 1) 数据 ----------------
    ob = pl.read_parquet(_stream(OB_URL, "ob_BTCUSDT.parquet")).sort("close_time")
    kl = pl.concat([pl.read_parquet(_stream(u, f"kl_{y}.parquet"))
                    for y, u in zip((2025, 2026), KL_URLS)], how="vertical_relaxed")
    kl = kl.select(["close_time", "close"]).sort("close_time")
    df = ob.join(kl, on="close_time", how="left")
    log(f"[data] ob {ob.height:,} x {ob.width} | kline {kl.height:,} | join {df.height:,}")

    # 截到 END（含当日）
    end_ms = int(dt.datetime.fromisoformat(END + "T23:59:59+00:00").timestamp() * 1000)
    df = df.filter(pl.col("close_time") <= end_ms)

    # target：t+H 的 close（连接键 close_time − H·60s，与 weight_eval.add_target 同口径）
    fut = df.select((pl.col("close_time") - H * BAR_MS).alias("close_time"),
                    pl.col("close").alias("_fut_close"))
    df = (df.join(fut, on="close_time", how="left")
            .with_columns((pl.col("_fut_close") > pl.col("close")).cast(pl.Int8).alias("target"))
            .drop("_fut_close")
            .filter(pl.col("target").is_not_null() & pl.col("close").is_not_null())
            .sort("close_time"))
    L = df.height
    ct = df["close_time"].to_numpy()
    y = df["target"].to_numpy().astype(np.int8)
    cols = [c for c in df.columns if c not in ("target", "close_time", "close")]
    X = df.select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy()
    del df, ob, kl
    log(f"[data] rows={L:,} feats={len(cols)} 正类={y.mean():.4f} "
        f"{dt.datetime.utcfromtimestamp(ct[0] / 1000):%Y-%m-%d} ~ "
        f"{dt.datetime.utcfromtimestamp(ct[-1] / 1000):%Y-%m-%d}")

    # ---------------- 2) 三段切分（train / es / thr，段间留 H 行隔离） ----------------
    c1 = int(L * (1 - ES_FRAC - THR_FRAC))
    c2 = int(L * (1 - THR_FRAC))
    tr, es, th = slice(0, c1 - H), slice(c1, c2 - H), slice(c2, L)
    log(f"[split] train[0:{c1 - H}] es[{c1}:{c2 - H}] thr[{c2}:{L}] "
        f"正类 {y[tr].mean():.3f}/{y[es].mean():.3f}/{y[th].mean():.3f}")

    # ---------------- 3) 5 seeds 训练 ----------------
    models, ps = [], []
    for i, sd in enumerate(SEEDS):
        q = dict(BASE, seed=sd, bagging_seed=sd + 1, feature_fraction_seed=sd + 2)
        ds_tr = lgb.Dataset(X[tr], y[tr], feature_name=cols)
        ds_va = lgb.Dataset(X[es], y[es], reference=ds_tr)
        m = lgb.train(q, ds_tr, num_boost_round=ROUNDS, valid_sets=[ds_va],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        models.append(m)
        ps.append(m.predict(X, num_iteration=m.best_iteration))
        log(f"[model] m{i} seed={sd} best_iter={m.best_iteration}")
    p_all = np.vstack(ps).mean(0)

    # ---------------- 4) 阈值（thr 段分位，之后固定） ----------------
    thr = float(np.quantile(np.abs(p_all[th] - 0.5), 1 - TPD / BARS_PER_DAY))
    hit = np.abs(p_all[th] - 0.5) >= thr
    yth = y[th]
    th_win = float(((p_all[th][hit] - .5 > 0).astype(np.int8) == yth[hit]).mean()) if hit.any() else float("nan")
    log(f"[thr] TPD={TPD:g} → THR={thr:.5f} | thr 段触发 {int(hit.sum())} 单 / "
        f"胜率 {th_win * 100:.2f}%（段内参考，盈亏平衡 {1 / (1 + PAYOUT) * 100:.2f}%）")

    # 触发单集体的 test 前瞻参考（thr 段就是最新一段，等价于 K 线导出器的段内参考口径）

    # ---------------- 5) 产物 ----------------
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(models):
        m.save_model(str(OUT / "models" / f"m{i}.txt"), num_iteration=m.best_iteration)
    y, mo = map(int, MONTH.split("-"))
    valid_until = dt.datetime((y + 1, 1)[mo == 12], (1, mo + 1)[mo < 12], 1,
                              tzinfo=dt.timezone.utc)
    month_start = dt.datetime(y, mo, 1, tzinfo=dt.timezone.utc)
    meta = dict(
        cfg=CFG, month=MONTH, month_start_ms=int(month_start.timestamp() * 1000),
        valid_until_ms=int(valid_until.timestamp() * 1000),
        thr=thr, feats=cols, seeds=SEEDS, rounds=ROUNDS,
        horizon=H, tpd=TPD, bars_per_day=BARS_PER_DAY, payout=PAYOUT,
        thr_mode="global", days_mode="all", symbol=SYMBOL,
        es_frac=ES_FRAC, thr_frac=THR_FRAC,
        trained_until_ms=int(ct[-1]),
        thr_window_hit_n=int(hit.sum()), thr_window_win=th_win,
        data_end=END, n_rows=int(L),
    )
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    log(f"[done] meta.json / {len(SEEDS)} 个模型 → {OUT}（{time.time() - t0:.0f}s）")
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
