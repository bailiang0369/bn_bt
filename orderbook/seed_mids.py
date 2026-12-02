#!/usr/bin/env python3
"""从 ob_BTCUSDT.parquet（vol9 全窗口）提取最近 8 天的 mid 序列 CSV。

产物 mids.csv（close_time,f_mid,s_mid）scp 到 serv00，作为 h3ob 实时特征引擎的
滚动热身（vol_med_7d/60m、sigma、ret_1m 的历史基准）。
"""
import datetime as dt

import polars as pl
import requests

URL = ("https://github.com/bailiang0369/bn_hisdata/releases/download/"
       "ob-dataset-vol8/ob_BTCUSDT.parquet")
OUT = "/kaggle/working/mids.csv"


def log(m):
    print(m, flush=True)


dst = "/tmp/ob_BTCUSDT.parquet"
for att in range(1, 9):
    try:
        with requests.get(URL, stream=True, timeout=900) as r:
            r.raise_for_status()
            with open(dst, "wb") as f:
                for chunk in r.iter_content(1 << 22):
                    f.write(chunk)
        break
    except Exception as e:
        log(f"dl try{att}: {e}")
else:
    raise SystemExit("download failed")

df = pl.read_parquet(dst)
cut = int(dt.datetime(2026, 11, 23, tzinfo=dt.timezone.utc).timestamp() * 1000)
sub = df.filter(pl.col("close_time") >= cut).select(["close_time", "ob_f_mid", "ob_s_mid"])
sub.write_csv(OUT)
log(f"wrote {OUT}: {sub.height} rows")
print("DONE")
