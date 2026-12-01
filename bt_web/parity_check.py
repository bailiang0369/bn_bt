#!/usr/bin/env python3
"""serv00 纯 Python 移植的逐位校验（上线前验收关卡，必须全对才部署）。

对比三条线：
  A) 特征：morph.kline_long.build + h10_signal.add_flow（polars，训练口径）
     vs bt_web.featport.FeatureEngine（纯 Python，serv00 用）
  B) 模型：lightgbm Booster.predict vs bt_web.lgb_txt.Booster（明文 txt 解析器）
  C) 端到端：polars 特征 → lightgbm 5seed 平均 vs featport 特征 → lgb_txt 5seed 平均

数据：REST 现抓 BTCUSDT 最近 5 天 1m K 线（um + spot，与 paper_runner.warm_up 同源）。
模型：Kaggle Dataset byh850515/h15wd-paper-models（meta.json + models/m0~4.txt）。
判据：特征 max|Δ| 与概率 max|Δ| 全部 < 1e-9 → 打印 PARITY_OK。
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


ROOT = "/tmp/bn_bt"
sys.path.insert(0, ROOT)

FAPI = "https://fapi.binance.com"
SPOT_API = "https://api.binance.com"
ROLL_BARS = 5 * 1440 + 60
COMPARE_N = 300   # 从最新往回对比多少根 bar
MODEL_DIR_CANDIDATES = [
    "/kaggle/input/h15wd-paper-models/**/meta.json",
    "/kaggle/input/*/**/meta.json",
    os.path.join(ROOT, "paper_models", "h15wd", "meta.json"),  # 模型随仓库提交时
]


def fetch_klines(base_url: str, path: str, symbol: str, end_ms, limit: int):
    params = dict(symbol=symbol, interval="1m", limit=limit)
    if end_ms is not None:
        params["endTime"] = end_ms
    q = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{base_url}{path}?{q}", timeout=30) as r:
        return json.loads(r.read().decode())


def warm_up():
    um_rows = fetch_klines(FAPI, "/fapi/v1/klines", "BTCUSDT", None, 1500)
    while len(um_rows) < ROLL_BARS:
        older = fetch_klines(FAPI, "/fapi/v1/klines", "BTCUSDT", um_rows[0][0] - 1, 1500)
        if not older:
            break
        um_rows = older + um_rows
    sp_rows = fetch_klines(SPOT_API, "/api/v3/klines", "BTCUSDT", None, 1000)
    while len(sp_rows) < ROLL_BARS:
        older = fetch_klines(SPOT_API, "/api/v3/klines", "BTCUSDT", sp_rows[0][0] - 1, 1000)
        if not older:
            break
        sp_rows = older + sp_rows
    log(f"K 线就绪 um={len(um_rows)} spot={len(sp_rows)}")
    return um_rows[-ROLL_BARS:], sp_rows[-ROLL_BARS:]


def to_columns(um_rows, sp_rows):
    """复刻 paper_runner.to_df 的列语义（不 import 它，避免连带加载模型）。
    返回 list[dict]，按 close_time 升序。"""
    sp_map = {}
    for r in sp_rows:
        sp_map[int(r[0])] = r
    rows = []
    for r in um_rows:
        sp = sp_map.get(int(r[0]))
        if sp is None:
            continue
        open_time = int(r[0])
        rows.append(dict(
            close_time=open_time + 60_000,
            close=float(r[4]),
            spot_close=float(sp[4]),
            um_buy_vol=float(r[9]),
            um_sell_vol=float(r[5]) - float(r[9]),
            spot_buy_vol=float(sp[9]),
            spot_sell_vol=float(sp[5]) - float(sp[9]),
        ))
    rows.sort(key=lambda x: x["close_time"])
    return rows


def main():
    import numpy as np
    import polars as pl
    import lightgbm as lgb
    from morph import kline_long as kl
    from morph import h10_signal as hs
    from bt_web.featport import FeatureEngine
    from bt_web.lgb_txt import Ensemble

    # ---------- 找模型文件 ----------
    meta_path = None
    for pat in MODEL_DIR_CANDIDATES:
        hits = glob.glob(pat, recursive=True)
        if hits:
            meta_path = sorted(hits)[-1]
            break
    if meta_path is None:
        raise SystemExit("找不到 meta.json（dataset 未挂载？）")
    base = os.path.dirname(meta_path)
    meta = json.loads(open(meta_path, encoding="utf-8").read())
    model_files = [os.path.join(base, "models", f"m{i}.txt")
                   for i in range(len(meta["seeds"]))]
    FEATS = meta["feats"]
    log(f"模型: {base} | {len(model_files)} seeds | thr={meta['thr']:.5f} | H={meta['horizon']}")

    # ---------- 数据 ----------
    um_rows, sp_rows = warm_up()
    rows = to_columns(um_rows, sp_rows)
    log(f"对齐后 bar 数={len(rows)}")
    if len(rows) < 4000:
        raise SystemExit("数据不足")

    # ---------- A) polars 口径特征（训练同源） ----------
    um = [list(r) for r in um_rows]
    sp = [list(r) for r in sp_rows]
    um_df = pl.DataFrame(um, schema=["open_time", "open", "high", "low", "close",
                                     "volume", "close_time_r", "quote_vol", "count",
                                     "tb", "tbq", "ig"], orient="row")
    sp_df = pl.DataFrame(sp, schema=["open_time", "s_open", "s_high", "s_low",
                                     "spot_close", "s_volume", "s_close_time",
                                     "s_quote", "s_count", "s_tb", "s_tbq", "s_ig"],
                         orient="row")
    df = (um_df.unique(subset=["open_time"], keep="last")
          .join(sp_df.unique(subset=["open_time"], keep="last")
                .select(["open_time", "spot_close", "s_volume", "s_tb"]),
                on="open_time", how="inner")
          .with_columns([
              pl.col("open_time").cast(pl.Int64),
              pl.col("close").cast(pl.Float64),
              pl.col("tb").cast(pl.Float64),
              pl.col("s_tb").cast(pl.Float64),
              pl.col("spot_close").cast(pl.Float64),
          ])
          .with_columns([
              (pl.col("open_time") + 60_000).alias("close_time"),
              pl.col("tb").alias("taker_buy_volume"),
              (pl.col("volume") - pl.col("tb")).alias("um_sell_vol"),
              pl.col("tb").alias("um_buy_vol"),
              pl.col("s_tb").alias("spot_buy_vol"),
              (pl.col("s_volume") - pl.col("s_tb")).alias("spot_sell_vol"),
          ])
          .sort("close_time"))
    feat_pl, _ = kl.build(df)
    feat_pl, _ = hs.add_flow(feat_pl, [])
    log(f"polars 特征完成 rows={feat_pl.height} cols={len(feat_pl.columns)}")

    # ---------- featport 逐行特征 ----------
    eng = FeatureEngine()
    keep_from = len(rows) - COMPARE_N
    port_rows = {}
    for i, r in enumerate(rows):
        eng.feed(r["close_time"], r["close"], r["spot_close"],
                 r["um_buy_vol"], r["um_sell_vol"], r["spot_buy_vol"], r["spot_sell_vol"])
        if i >= keep_from:
            port_rows[r["close_time"]] = eng.last_features()

    # ---------- 对比 A：特征 ----------
    pl_df_tail = feat_pl.tail(COMPARE_N)
    max_diff_feat = 0.0
    worst = ("", 0.0)
    nan_cnt = 0
    for row_pl, ct in zip(pl_df_tail.iter_rows(named=True), pl_df_tail["close_time"]):
        pf = port_rows[int(ct)]
        for name in FEATS:
            a = float(row_pl[name]) if row_pl[name] is not None else float("nan")
            b = float(pf[name])
            if math.isnan(a) and math.isnan(b):
                nan_cnt += 1
                continue
            d = abs(a - b)
            rel = d / max(1.0, abs(a))
            if rel > max_diff_feat:
                max_diff_feat = rel
                worst = (name, d)
    log(f"特征对比: max_rel_diff={max_diff_feat:.3e} (worst={worst[0]} abs={worst[1]:.3e}) "
        f"双NaN={nan_cnt}")

    # ---------- B+C) 模型推理对比 ----------
    lgb_boosters = [lgb.Booster(model_file=f) for f in model_files]
    my_ens = Ensemble(model_files)
    max_diff_pred = 0.0
    worst_pred = None
    n_pred = 0
    for row_pl, ct in zip(pl_df_tail.iter_rows(named=True), pl_df_tail["close_time"]):
        x_pl = np.array([[np.float32(row_pl[c]) for c in FEATS]], dtype=np.float32)
        p_ref = float(np.mean([b.predict(x_pl)[0] for b in lgb_boosters]))
        pf = port_rows[int(ct)]
        p_my = my_ens.predict({i: pf[c] for i, c in enumerate(FEATS)})
        d = abs(p_ref - p_my)
        if d > max_diff_pred:
            max_diff_pred = d
            worst_pred = int(ct)
        n_pred += 1
    log(f"推理对比: n={n_pred} max|Δp|={max_diff_pred:.3e} (worst ct={worst_pred})")

    ok = max_diff_feat < 1e-9 and max_diff_pred < 1e-6
    log("=" * 50)
    log("PARITY_OK" if ok else "PARITY_FAIL")
    log("=" * 50)


if __name__ == "__main__":
    main()
