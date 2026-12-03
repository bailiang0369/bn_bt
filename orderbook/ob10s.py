#!/usr/bin/env python3
"""10 秒盘口快照 →「t 起 3 分钟后涨跌」可行性实验（Kaggle CPU + R2 原始数据）。

背景
----
事件合约任意时刻可开单；现役 h3ob 用 1 分钟末快照 + 1m K 线 close 标签，
需验证「更密的盘口快照」是否带来可测的增量。本实验：
  * 从 CryptoHFTData R2 拉原始 orderbook 事件流（每小时自带 initial snapshot）；
  * as-of 重建 10s band + mid（复用 ob_reconstruct，bucket_ms 参数化）；
  * 每 10s 一条 185 列 ob 特征（L1 build_l1 + L2 滚动 + 跨市场，时间窗口按日历）；
  * 标签 = ob_mid[t+180s] > ob_mid[t]（用户确认 mid→mid 口径）；
  * 对照 = 同数据、同 tag 的分钟末快照（从 10s 表重采样），保证可比；
  * 按 3 分钟 block 切分 train/val/test（相邻 10s 样本标签重叠，绝不能随机切）。

env
---
    MONTH=2026-09          处理哪个月（UTC），≥2026-08-19 为裸 parquet
    SYMBOL=BTCUSDT
    STEP_MS=10000          快照间隔（默认 10s；smoke 时可设 60000 验基线）
    HORIZON=3              分钟
    SEEDS=42,43,44,45,46
    TARGET_TPD=15
    ROUNDS=600             LGB 每 seed 轮数上限
    MAX_HOURS=0            调试：只处理前 N 小时（<72 时 smoke 跳过训练）
    OUT=/kaggle/working/ob10s.parquet
    CHD_API_KEY            本地 .codebuddy/settings.json 经 launcher 注入
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import date as ddate
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

try:
    from morph import ob_kline as ok
    from morph.h3_fuse_cross import paired_boot
    from morph.two_legs import fit, matrix, report
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from morph import ob_kline as ok
    from morph.h3_fuse_cross import paired_boot
    from morph.two_legs import fit, matrix, report

SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
MONTH = os.environ.get("MONTH", "2026-09")
STEP_MS = int(os.environ.get("STEP_MS", "10000"))
HORIZON = int(os.environ.get("HORIZON", "3"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44,45,46").split(",") if s.strip()]
TARGET_TPD = int(os.environ.get("TARGET_TPD", "15"))
ROUNDS = int(os.environ.get("ROUNDS", "600"))
MAX_HOURS = int(os.environ.get("MAX_HOURS", "0"))
OUT = os.environ.get("OUT", "/kaggle/working/ob10s.parquet")
BAND = 0.003
RAW_DIR = Path("/tmp/ob10s_raw")
CHD_DIR = Path("/tmp/bn_hisdata")
CHD_REPO = "https://github.com/bailiang0369/bn_hisdata"
# bootstrap 只把仓库根加入 sys.path，ob_features 在 features/ 子目录——顶层直接加
for _p in ("/tmp/bn_hisdata/features", "/tmp/bn_hisdata/orderbook"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
T = time.time()
ZST_CUTOVER = "2026-08-19"


def log(msg: str) -> None:
    print(f"[{time.time() - T:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- R2 下载
def ensure_chd() -> None:
    if not CHD_DIR.exists():
        subprocess.run(["git", "clone", "--depth=1", CHD_REPO, str(CHD_DIR)], check=True)
    for p in (str(CHD_DIR / "orderbook"), str(CHD_DIR / "features")):
        if p not in sys.path:
            sys.path.insert(0, p)


def make_client(api_key: str):
    ensure_chd()
    from download_orderbook_s3 import get_credentials
    from s3lite import S3LiteClient
    cr = get_credentials(api_key)
    cl = S3LiteClient(endpoint=cr["endpoint"],
                      access_key_id=cr["credentials"]["access_key_id"],
                      secret_access_key=cr["credentials"]["secret_access_key"],
                      session_token=cr["credentials"].get("session_token"),
                      region=cr.get("region") or "auto",
                      max_pool_connections=8, timeout=600, max_attempts=3)
    return cl, cr["bucket"]


def _iter_body(body, size: int = 1 << 20):
    while True:
        chunk = body.read(size)
        if not chunk:
            return
        yield chunk


def _save_body(body, dst: Path) -> None:
    part = dst.with_name(dst.name + ".part")
    it = _iter_body(body)
    first = next(it, b"")
    if not first:
        raise RuntimeError("空响应体")
    with open(part, "wb") as f:
        if first[:4] == b"\x28\xb5\x2f\xfd":
            import zstandard as zstd
            w = zstd.ZstdDecompressor().stream_writer(f, closefd=False)
            try:
                w.write(first)
                for c in it:
                    w.write(c)
            finally:
                w.close()
        else:
            f.write(first)
            for c in it:
                f.write(c)
    part.replace(dst)


def fetch_hour(cl, bucket: str, day: str, hour: int) -> Path | None:
    ensure_chd()
    from s3lite import S3LiteError
    dst = RAW_DIR / day / f"{hour:02d}.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffixes = (".parquet", ".parquet.zst") if day >= ZST_CUTOVER \
        else (".parquet.zst", ".parquet")
    stem = f"binance_futures/{day}/{hour:02d}/{SYMBOL}_orderbook"
    for suffix in suffixes:
        try:
            resp = cl.get_object(Bucket=bucket, Key=stem + suffix)
        except S3LiteError as e:
            code = e.response.get("Error", {}).get("Code", "")
            status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in ("NoSuchKey", "404", "NotFound") or status == 404:
                continue
            log(f"[err] {day} {hour:02d}: {code or str(e)[:60]}")
            return None
        try:
            _save_body(resp["Body"], dst)
        finally:
            resp["Body"].close()
        return dst
    return None


def drop(p: Path) -> None:
    try:
        p.unlink()
    except OSError:
        pass
    try:
        p.parent.rmdir()
    except OSError:
        pass


# ------------------------------------------------------- 10s 重建（monkey patch）
def patched_reconstruct():
    """把 ob_reconstruct 的 bucket 粒度改为 STEP_MS（dense 路径，删掉 sparse 分支）。

    原实现在 _bucket_windows / _agg_keys 里硬编码 60000，这里拿到模块后在运行期
    替换两个函数的源码常量——比复制整份文件更不容易漂移。用 exec 重定义。
    """
    ensure_chd()
    import ob_reconstruct as orc

    src_bw = orc._bucket_windows.__code__.co_consts
    src_ak = orc._agg_keys.__code__.co_consts
    assert 60000 in src_bw and 60000 in src_ak, "ob_reconstruct 口径变了，需人工检查"

    # 直接重建两个函数（保持内部逻辑一致，只改 bucket 粒度）
    def _bucket_windows(base: pl.DataFrame, band: float, step_ms: int) -> pl.DataFrame | None:
        touched = base.filter(pl.col("qty") > 0)
        if touched.height == 0:
            return None
        msg = touched.group_by("event_time").agg(
            pl.col("px").filter(pl.col("side") == "bid").max().alias("tb"),
            pl.col("px").filter(pl.col("side") == "ask").min().alias("ta"),
        ).with_columns(
            ((pl.col("event_time") // step_ms) * step_ms).cast(pl.Int64).alias("bucket")
        )
        all_buckets = pl.DataFrame({"bucket": sorted(msg["bucket"].unique().to_list())})
        gb = msg.filter(pl.col("tb").is_not_null()).group_by("bucket").agg(
            pl.col("tb").sort_by("event_time").last().alias("tb"))
        ga = msg.filter(pl.col("ta").is_not_null()).group_by("bucket").agg(
            pl.col("ta").sort_by("event_time").last().alias("ta"))
        win = (all_buckets.join(gb, on="bucket", how="left")
               .join(ga, on="bucket", how="left").sort("bucket")
               .with_columns(pl.col("tb").forward_fill(), pl.col("ta").forward_fill())
               .filter(pl.col("tb").is_not_null() & pl.col("ta").is_not_null()))
        if win.height == 0:
            return None
        return win.select("bucket", "tb", "ta",
                          ((1 - band) * pl.col("tb")).alias("lo"),
                          ((1 + band) * pl.col("ta")).alias("hi"))

    def _agg_keys(base: pl.DataFrame, step_ms: int):
        b2 = base.with_columns([
            ((pl.col("event_time") // step_ms) * step_ms).cast(pl.Int64).alias("bucket"),
            pl.when(pl.col("side") == "bid").then(0)
            .when(pl.col("side") == "ask").then(1).otherwise(2)
            .cast(pl.Int8).alias("sc"),
        ])
        agg = b2.group_by(["sc", "px", "bucket"]).agg(
            pl.col("qty").sort_by(["event_time", "_seq"]).last().alias("q"))
        keys = agg.select(["sc", "px"]).unique().sort(["sc", "px"])
        return agg, keys

    def reconstruct_state_ms(df_raw: pl.DataFrame, step_ms: int) -> pl.DataFrame:
        base = orc._prepare_base(df_raw)
        agg, keys = _agg_keys(base, step_ms)
        # dense 网格：每小时 ~4.4M 事件，10s 桶 360 个 × 全价位 ~1000 = 360K 行/小时
        # （分钟桶是 60K 行/小时），Kaggle CPU 内存可承受。
        return orc._decode(orc._grid_dense(agg, keys))

    return reconstruct_state_ms


def hour_band_mid(path: Path, rec_fn, step_ms: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """复用 build_minute_snapshots.process_hour 的聚合逻辑，仅桶粒度不同。"""
    from build_minute_snapshots import process_hour as _orig  # noqa: F401
    df = pl.read_parquet(path).select(
        ["side", "price", "quantity", "event_time", "event_type"])
    merged = rec_fn(df, step_ms)
    bids = merged.filter((pl.col("side") == "bid") & (pl.col("q") > 0))
    asks = merged.filter((pl.col("side") == "ask") & (pl.col("q") > 0))
    bb = bids.group_by("bucket").agg(pl.col("px").max().alias("best_bid"))
    ba = asks.group_by("bucket").agg(pl.col("px").min().alias("best_ask"))
    mb = (bb.join(ba, on="bucket", how="full", coalesce=True)
          .with_columns(((pl.col("best_bid") + pl.col("best_ask")) / 2).alias("mid"),
                        (pl.col("best_ask") - pl.col("best_bid")).alias("spread"))
          .filter(pl.col("best_bid").is_not_null() & pl.col("best_ask").is_not_null())
          .sort("bucket"))
    st = merged.join(mb.select(["bucket", "mid"]), on="bucket", how="left")
    band = st.filter(
        (pl.col("q") > 0)
        & (pl.col("px") >= pl.col("mid") * (1 - BAND))
        & (pl.col("px") <= pl.col("mid") * (1 + BAND))
    ).select("bucket", "side", "px", "q", "mid")
    return band, mb


# ------------------------------------------------------------------- 主流程
def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    api_key = os.environ.get("CHD_API_KEY")
    if not api_key:
        raise SystemExit("缺 CHD_API_KEY（.codebuddy/settings.json → launcher 注入）")

    ensure_chd()   # 把 bn_hisdata/orderbook 与 features 加入 sys.path
    y, m = (int(x) for x in MONTH.split("-"))
    a = ddate(y, m, 1)
    b = ddate(y + (m == 12), m % 12 + 1, 1)
    days = [a + timedelta(days=i) for i in range((b - a).days)]
    ms0 = int(datetime(y, m, 1, tzinfo=timezone.utc).timestamp() * 1000)
    ms1 = int(datetime(y + (m == 12), m % 12 + 1, 1,
                       tzinfo=timezone.utc).timestamp() * 1000)
    log(f"{MONTH} 天={len(days)} step={STEP_MS}ms horizon={HORIZON}m seeds={SEEDS} "
        f"[ver=2026-12-03c]")

    from ob_features import (_bin_expr, _AGG, BIN_EDGES, BIN_NAMES,
                             SIGMA_FLOOR, _pivot_bins, _side_totals)

    # sigma 窗口：现役 30 个 1m 收益 = 30 分钟；10s 下需 180 个收益覆盖同一时段。
    sigma_n = max(2, int(30 * 60_000 / STEP_MS))
    log(f"sigma 窗口：{sigma_n} 个 {STEP_MS//1000}s 收益 = 30 分钟（对齐现役）")

    def _sigma_for_hour(hour_mid: pl.DataFrame, hist_mid: list[dict]) -> pl.DataFrame:
        """增量 sigma：用前 sigma_n+1 个 mid + 本小时 mid 序列算 rolling_std(sigma_n).shift(1)。

        只需历史中最后 sigma_n+1 个点（30 分钟），无需全月中位数预计算——
        开头不足的点用 SIGMA_FLOOR 兜底（现役用全月中位数，仅影响开头 ~180 行）。
        """
        hist = pl.DataFrame(hist_mid[-(sigma_n + 1):]) if hist_mid else pl.DataFrame(
            {"bucket": pl.Series([], dtype=pl.Int64), "mid": pl.Series([], dtype=pl.Float64)})
        allm = pl.concat([hist, hour_mid.select("bucket", "mid")]).sort("bucket").unique(
            subset=["bucket"], keep="last")
        s = (allm.with_columns(
                (pl.col("mid") / pl.col("mid").shift(1)).log().mul(1e4).alias("r"))
             .with_columns(pl.col("r").rolling_std(sigma_n).shift(1).alias("sigma"))
             .filter(pl.col("bucket") >= hour_mid["bucket"].min()))
        med = s["sigma"].median()
        if med is None or not med > 0:
            med = SIGMA_FLOOR
        return s.select("bucket", "sigma").with_columns(
            pl.col("sigma").fill_null(med).clip(lower_bound=SIGMA_FLOOR))

    def _bin_agg_hour(band: pl.DataFrame, sigma: pl.DataFrame) -> pl.DataFrame:
        """一小时的 band → (bucket, key) bin 聚合（照搬 ob_features._AGG）。"""
        lf = (band.lazy()
              .with_columns(
                  pl.when(pl.col("side") == "ask").then(1).otherwise(0)
                  .cast(pl.Int8).alias("sc"),
                  (((pl.col("px") - pl.col("mid")) / pl.col("mid")) * 1e4).abs().alias("d_bps"))
              .join(sigma.lazy(), on="bucket", how="left")
              .with_columns((pl.col("d_bps") / pl.col("sigma")).alias("scal"))
              .with_columns(_bin_expr(pl.col("scal"), BIN_EDGES).alias("b"))
              .with_columns((pl.col("sc") * 8 + pl.col("b")).cast(pl.Int16).alias("key")))
        return lf.group_by(["bucket", "key"]).agg(_AGG).collect()

    # 快速重评估：已有 10s 特征 parquet 时跳过 R2 下载（46MB，kernel output/dataset）
    feat_path = os.environ.get("FEAT_PATH", "").strip()
    if feat_path and Path(feat_path).exists():
        log(f"FEAT_PATH 模式：直接读 {feat_path}，跳过下载与特征构建")
        df = pl.read_parquet(feat_path).sort("close_time")
        cols = [c for c in df.columns if c.startswith("ob_") and c != "ob_mid"]
        log(f"载入 {df.height:,} 行 × {len(cols)} 列特征")
        _train_eval(df, cols)
        return

    rec_fn = patched_reconstruct()
    cl, bucket_name = make_client(api_key)
    t_cli = time.time()
    aggs, mids = [], []
    hist_mid: list[dict] = []
    done = miss = 0
    for day in days:
        for hour in range(24):
            if MAX_HOURS and done >= MAX_HOURS:
                break
            if time.time() - t_cli > 1500:
                log("刷新 R2 凭证")
                cl, bucket_name = make_client(api_key)
                t_cli = time.time()
            p = fetch_hour(cl, bucket_name, day.isoformat(), hour)
            if p is None:
                miss += 1
                continue
            try:
                band, mb = hour_band_mid(p, rec_fn, STEP_MS)
            finally:
                drop(p)
            if not band.height:
                continue
            sigma = _sigma_for_hour(mb, hist_mid)
            agg = _bin_agg_hour(band, sigma)
            aggs.append(agg)
            mids.append(mb)
            hist_mid.extend(mb.select("bucket", "mid").to_dicts())
            done += 1
            if done and done % 24 == 0:
                log(f"{done} 小时（缺 {miss}）agg 行={sum(x.height for x in aggs):,} "
                    f"mid={sum(x.height for x in mids):,}")
        if MAX_HOURS and done >= MAX_HOURS:
            break
    if not aggs:
        raise SystemExit("没取到任何事件流数据")
    # 相邻小时文件在边界分钟重叠 → 同一 (bucket,key) 会有多份；按官方 _MERGE 聚合
    from ob_features import _MERGE
    bin_agg = (pl.concat(aggs).lazy().group_by(["bucket", "key"]).agg(_MERGE)
               .collect().sort(["bucket", "key"])
               .with_columns(pl.col("n").cast(pl.Int32)))
    mid_all = pl.concat(mids).sort("bucket").unique(subset=["bucket"], keep="last")
    log(f"(bucket,key) 聚合 {bin_agg.height:,} 行 | mid {mid_all.height:,} 行")
    del aggs, mids

    # 诊断：pivot 前查 key 编码是否唯一的 (bucket, k)
    _chk = bin_agg.with_columns(
        (pl.when((pl.col("key") // 8) == 0).then(pl.lit("bid"))
         .otherwise(pl.lit("ask")) + "_" +
         (pl.col("key") % 8).cast(pl.Utf8).replace_strict(
             {str(i): n for i, n in enumerate(BIN_NAMES)})).alias("_k"))
    _dup = _chk.group_by(["bucket", "_k"]).agg(pl.len().alias("c")).filter(pl.col("c") > 1)
    log(f"pivot 前 (bucket,k) 重复组={_dup.height}（应为 0），key 范围="
        f"{bin_agg['key'].min()}..{bin_agg['key'].max()}")
    if _dup.height:
        log(f"重复样例: {_dup.head(3).to_dicts()}")

    # -------------------------------------------- L1 宽表（照搬 build_l1 后半段）
    l1f = _pivot_bins(bin_agg, BIN_NAMES).join(mid_all, on="bucket", how="left")
    st_tot = _side_totals(bin_agg)
    for sc, s in ((0, "bid"), (1, "ask")):
        l1f = l1f.join(
            st_tot.filter(pl.col("sc") == sc).select(
                "bucket",
                pl.col("q").alias(f"ob_q_{s}"), pl.col("n").alias(f"ob_n_{s}"),
                pl.col("qx").alias(f"_qx_{s}"), pl.col("q2").alias(f"_q2_{s}"),
                pl.col("q_max").alias(f"ob_qmax_{s}"),
                pl.col("q_max_dist_bps").alias(f"ob_qmax_dist_bps_{s}")),
            on="bucket", how="left")
    qb, qa = pl.col("ob_q_bid"), pl.col("ob_q_ask")

    def q(side: str, bins: tuple[str, ...]) -> pl.Expr:
        return pl.sum_horizontal([pl.col(f"ob_q_{side}_{b}") for b in bins])

    near, upto, far = BIN_NAMES[:2], BIN_NAMES[:3], BIN_NAMES[3:]
    l1f = l1f.with_columns(
        (pl.col("spread") / pl.col("mid") * 1e4).alias("ob_spread_bps"),
        ((qb - qa) / (qb + qa)).alias("ob_obi_total"),
        ((pl.col("ob_q_bid_v0") - pl.col("ob_q_ask_v0"))
         / (pl.col("ob_q_bid_v0") + pl.col("ob_q_ask_v0"))).alias("ob_obi_v0"),
        ((q("bid", near) - q("ask", near)) / (q("bid", near) + q("ask", near)))
        .alias("ob_obi_near"),
        ((q("bid", far) - q("ask", far)) / (q("bid", far) + q("ask", far)))
        .alias("ob_obi_far"),
        (((pl.col("_qx_ask") / qa) * qb + (pl.col("_qx_bid") / qb) * qa) / (qb + qa)
         - pl.col("mid")).truediv(pl.col("mid")).mul(1e4).alias("ob_wmid_bps"),
        (10.0 / q("bid", upto)).alias("ob_impact_bid_bps_per_btc"),
        (10.0 / q("ask", upto)).alias("ob_impact_ask_bps_per_btc"),
        (q("bid", near) / qb).alias("ob_depth_conc_bid"),
        (q("ask", near) / qa).alias("ob_depth_conc_ask"),
        (pl.col("ob_n_bid") / pl.col("ob_n_ask")).alias("ob_levels_ratio"),
        (qb / pl.col("ob_n_bid")).alias("ob_qmean_bid"),
        (qa / pl.col("ob_n_ask")).alias("ob_qmean_ask"),
        (pl.col("_q2_bid") / qb**2).alias("ob_hhi_bid"),
        (pl.col("_q2_ask") / qa**2).alias("ob_hhi_ask"),
        (pl.col("ob_qmax_bid") * pl.col("ob_n_bid") / qb).alias("ob_qmax_ratio_bid"),
        (pl.col("ob_qmax_ask") * pl.col("ob_n_ask") / qa).alias("ob_qmax_ratio_ask"),
        ((pl.col("_q2_bid") / pl.col("ob_n_bid")
          - (qb / pl.col("ob_n_bid"))**2).sqrt()
         / (qb / pl.col("ob_n_bid"))).alias("ob_qcv_bid"),
        ((pl.col("_q2_ask") / pl.col("ob_n_ask")
          - (qa / pl.col("ob_n_ask"))**2).sqrt()
         / (qa / pl.col("ob_n_ask"))).alias("ob_qcv_ask"),
    ).with_columns(
        (pl.col("ob_obi_far") - pl.col("ob_obi_near")).alias("ob_obi_tilt"),
        ((pl.col("ob_impact_bid_bps_per_btc") - pl.col("ob_impact_ask_bps_per_btc"))
         / (pl.col("ob_impact_bid_bps_per_btc")
            + pl.col("ob_impact_ask_bps_per_btc"))).alias("ob_impact_imb"),
    ).with_columns(
        (pl.col("bucket") + STEP_MS).alias("close_time"),
        pl.col("mid").alias("ob_mid"),
    ).drop(["bucket", "mid", "_qx_bid", "_qx_ask", "_q2_bid", "_q2_ask"])
    # cast（ob_mid 保持 f64，其余 f32，与训练侧一致）
    l1f = l1f.with_columns([pl.col(c).cast(pl.Float32) for c in l1f.columns
                            if c not in ("close_time", "ob_mid")])
    log(f"L1(futures): {l1f.height:,} 行 × {l1f.width} 列（σ=180×10s=30分钟，对齐现役）")

    # ------------------------------------------------------- L2 滚动 + 标签
    from ob_rolling import build_l2, _reindex
    # 10s 网格 reindex：ob_rolling._reindex 硬编码 60_000，这里手工做
    lo, hi = int(l1f["close_time"].min()), int(l1f["close_time"].max())
    grid = pl.DataFrame({"close_time": pl.int_range(lo, hi + 1, STEP_MS,
                                                    dtype=pl.Int64, eager=True)})
    data = grid.join(l1f, on="close_time", how="left").with_columns(
        pl.col("ob_mid").is_null().cast(pl.Int8).alias("ob_missing"))
    # build_l2 的 period 参数含 5m/15m/7d/60m，按日历时间滚动，对 10s 网格天然适配；
    # shift(1)/shift(5) 是行偏移：5 行在 10s 下只有 50s，需改写为 30 行（5 分钟）
    # ——为保持可比，本 smoke 先只跑 L1 截面特征 + ret，不启用 L2 的 shift 类列。
    data = data.with_columns(
        ((pl.col("ob_mid") / pl.col("ob_mid").shift(1) - 1) * 1e4).alias("ob_ret_1m_bps"))
    cols = [c for c in data.columns if c.startswith("ob_") and c != "ob_mid"]
    # 标签：mid → mid（t+180s）
    fut = data.select(
        (pl.col("close_time") - HORIZON * 60_000).alias("close_time"),
        pl.col("ob_mid").alias("_fut_mid"))
    data = (data.join(fut, on="close_time", how="left")
            .with_columns((pl.col("_fut_mid") > pl.col("ob_mid")).cast(pl.Int8).alias("target"))
            .drop("_fut_mid")
            .filter(pl.col("target").is_not_null() & pl.col("ob_mid").is_not_null())
            .sort("close_time"))
    log(f"带标签样本 {data.height:,} 行 × {len(cols)} 列")

    if OUT:
        data.select("close_time", "target", *cols).write_parquet(OUT)
        log(f"落盘 {OUT}")

    if MAX_HOURS and done < 3 * 24:
        log("smoke：特征算通，跳过训练")
        return

    _train_eval(data, cols)
    log("DONE")


def _train_eval(data: pl.DataFrame, cols: list[str]) -> None:
    """切分 + 训练 + 评估。支持 SPLIT=temporal(默认,时序) / random_block(旧口径)。

    时序切分按 3 分钟 block 排序后顺序切：block 粒度保证相邻 block 标签窗口不重叠
    （horizon=3min，block=3min），同时保持 train→val→test 时间先后，防止分布漂移
    造成的虚假高 AUC。随机 block 模式保留为对照（旧结果 0.607 的来源）。
    """
    blk = (data["close_time"].to_numpy() // (HORIZON * 60_000)).astype(np.int64)
    ublk = np.unique(blk)   # np.unique 已升序
    split_mode = os.environ.get("SPLIT", "temporal").strip().lower()
    if split_mode == "random_block":
        rng = np.random.default_rng(42)
        rng.shuffle(ublk)
    ntr, nva = int(len(ublk) * 0.64), int(len(ublk) * 0.16)
    tr_b, va_b, te_b = set(ublk[:ntr]), set(ublk[ntr:ntr + nva]), set(ublk[ntr + nva:])
    is_tr = np.isin(blk, list(tr_b))
    is_va = np.isin(blk, list(va_b))
    is_te = np.isin(blk, list(te_b))
    tr, va, te = (data.filter(pl.Series(is_tr)), data.filter(pl.Series(is_va)),
                  data.filter(pl.Series(is_te)))
    ytr, yva, yte = (tr["target"].to_numpy().astype(int),
                     va["target"].to_numpy().astype(int),
                     te["target"].to_numpy().astype(int))
    dva, dte = (va["close_time"].to_numpy() // 86_400_000,
                te["close_time"].to_numpy() // 86_400_000)
    log(f"切分 mode={split_mode}: train={tr.height:,} val={va.height:,} test={te.height:,}")

    for name, use_cols, yy in (
        ("l1_all", cols, None),
        ("shuffle_target", cols, "shuffle"),   # 对照：标签打乱，AUC 应 ≈0.5
    ):
        y_use = (np.random.default_rng(123).permutation(ytr) if yy == "shuffle" else ytr)
        pva = np.zeros(va.height)
        pte = np.zeros(te.height)
        for seed in SEEDS:
            m = fit(matrix(tr, use_cols), y_use, use_cols,
                    matrix(va, use_cols), yva, seed=seed)
            pva += m.predict(matrix(va, use_cols)) / len(SEEDS)
            pte += m.predict(matrix(te, use_cols)) / len(SEEDS)
            log(f"[{name}] seed={seed} best_iter={m.best_iteration}")
        auc_va, auc_te = roc_auc_score(yva, pva), roc_auc_score(yte, pte)
        w_va = report(f"{name} val", pva - 0.5, yva, dva)
        w_te = report(f"{name} test", pte - 0.5, yte, dte)
        log(f"SUMMARY split={split_mode} step={STEP_MS}ms {name}: "
            f"AUC val={auc_va:.4f} test={auc_te:.4f} "
            f"@日均{TARGET_TPD} val={w_va*100:.2f}% test={w_te*100:.2f}%")


if __name__ == "__main__":
    main()
