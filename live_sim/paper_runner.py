#!/usr/bin/env python3
"""h15 工作日 paper 执行器（延迟测定 + 信号记录，不发真实订单）。

定位：模拟实盘第一站。每分钟 bar close 后拉最新 1m K 线（合约+现货公开 REST），
用导出的 49 列口径模型推理，命中阈值则记一笔 paper 单并推 ntfy；持仓到期自动结算。
全部延迟打点进 JSONL，用于回答「真实延迟几秒、锚定价漂移多大」，决定回放是否
需要 OFFSET_MIN>0 档。

口径纪律（与 §47.18 v3 回放逐项对齐）：
  - 特征 = kl.build + h10_signal.add_flow（49 列），monkey-patch 与 live_sim 一致；
  - 模型/阈值 = Kaggle 导出的当月 reference（meta.json + models/m{i}.txt），
    过了 meta.valid_until_ms 自动拒绝开新单（防止跨月复用旧模型）；
  - 只在 UTC 周一~周五交易；全局阈值 |p-0.5| >= thr；
  - 槽位 SLOTS 并发（15 分钟到期自动释放）、开仓冷却 COOLDOWN_MIN 分钟；
  - 锚定价 = bar close 的 um close（与回放 target=close[t+H]>close[t] 同源），
    结算价 = t+H 那根 bar 的 um close；同时记指数价供对账。

数据量纪律：内存只保留 ROLL_DAYS 天 1m bar（默认 5 天 ≈ 7200 行 × 十几列，几 MB），
不加载全历史——符合「本地不做大数据加载」的约束。推理每分钟一次，CPU 占用可忽略。

运行：python live_sim/paper_runner.py（先跑 h15wdexp kernel 并把产物放到
PAPER_MODELS_DIR，见文件底部注释）。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import urllib.parse
import urllib.request

from morph import kline_long as kl  # noqa: E402
from morph import h10_signal as _hs  # noqa: E402
import lightgbm as lgb  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

# ---------- 配置 ----------
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
MODELS_DIR = Path(os.environ.get("PAPER_MODELS_DIR", ROOT / "paper_models" / "h15wd"))
LOG_DIR = Path(os.environ.get("PAPER_LOG_DIR", ROOT / "paper_log"))
SLOTS = int(os.environ.get("SLOTS", "10"))
COOLDOWN_MIN = int(os.environ.get("COOLDOWN_MIN", "15"))
PAYOUT = float(os.environ.get("PAYOUT", "0.838"))
ROLL_DAYS = int(os.environ.get("ROLL_DAYS", "5"))
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")  # 空 = 不推送
FAPI = "https://fapi.binance.com"
SPOT_API = "https://api.binance.com"
MS_MIN, MS_DAY = 60_000, 86_400_000

log_path = LOG_DIR / "entries.jsonl"


def log(msg: str) -> None:
    print(f"[{dt.datetime.now(dt.timezone.utc).strftime('%m-%d %H:%M:%S')}] {msg}",
          flush=True)


def notify(title: str, body: str) -> None:
    if not NTFY_TOPIC:
        return
    try:
        req = urllib.request.Request(
            f"https://ntfy.sh/{urllib.parse.quote(NTFY_TOPIC)}",
            data=body.encode("utf-8"),
            headers={"Title": title.encode("ascii", "ignore").decode() or "bnbt",
                     "Priority": "default", "Tags": "chart"},
        )
        urllib.request.urlopen(req, timeout=10)
    except Exception as e:  # 通知失败不影响交易记录
        log(f"ntfy 失败: {e}")


# ---------- 数据抓取（公开 REST，无鉴权） ----------
def fetch_klines(base_url: str, path: str, symbol: str, end_ms: int | None,
                 limit: int) -> list[list]:
    """抓 1m K 线（endTime 过滤按 open_time）；end_ms=None 只抓最新一页。"""
    params = dict(symbol=symbol, interval="1m", limit=limit)
    if end_ms is not None:
        params["endTime"] = end_ms
    q = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{base_url}{path}?{q}", timeout=15) as r:
        return json.loads(r.read().decode())


def to_df(um_rows: list[list], sp_rows: list[list]) -> pl.DataFrame:
    """复刻 load_raw 的列语义（build/add_flow 需要的列名逐一对齐）。

    close_time 归一化为 open_time + 60000（与数据集口径一致：bar 覆盖
    [close_time-60000, close_time)），REST 原始 close_time=open+59999 不可直接用。
    """
    um = pl.DataFrame(um_rows, schema=["open_time", "open", "high", "low", "close",
                                       "volume", "close_time", "quote_vol", "count",
                                       "tb", "tbq", "ig"], orient="row")
    sp = pl.DataFrame(sp_rows, schema=["open_time", "s_open", "s_high", "s_low",
                                       "spot_close", "s_volume", "s_close_time",
                                       "s_quote", "s_count", "s_tb", "s_tbq", "s_ig"],
                      orient="row")
    df = (um.unique(subset=["open_time"], keep="last")
          .join(sp.unique(subset=["open_time"], keep="last")
                .select(["open_time", "spot_close", "s_volume", "s_tb"]),
                on="open_time", how="inner")
          .with_columns([
              pl.col("open_time").cast(pl.Int64),
              pl.col("close").cast(pl.Float64),
              pl.col("volume").cast(pl.Float64),
              pl.col("tb").cast(pl.Float64),
              pl.col("s_volume").cast(pl.Float64),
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
    return df.select(["close_time", "close", "volume", "taker_buy_volume",
                      "um_buy_vol", "um_sell_vol", "spot_buy_vol", "spot_sell_vol",
                      "spot_close"])


# ---------- 模型 ----------
meta = json.loads((MODELS_DIR / "meta.json").read_text(encoding="utf-8"))
FEATS = meta["feats"]
THR = float(meta["thr"])
HORIZON = int(meta["horizon"])
BOOSTERS = [lgb.Booster(model_file=str(MODELS_DIR / "models" / f"m{i}.txt"))
            for i in range(len(meta["seeds"]))]
log(f"模型载入 {len(BOOSTERS)} seeds | thr={THR:.5f} | 目标月 {meta['month']} "
    f"| 有效期至 {dt.datetime.fromtimestamp(meta['valid_until_ms'] / 1000, dt.timezone.utc)}")


def predict_last(feat_df: pl.DataFrame) -> tuple[float, int]:
    x = feat_df.select([pl.col(c).cast(pl.Float32) for c in FEATS]).to_numpy()[-1:]
    p = float(np.mean([b.predict(x, num_iteration=None)[0] for b in BOOSTERS]))
    return p, int(p > .5)


# ---------- 主循环 ----------
def warm_up() -> tuple[list[list], list[list], int]:
    now_ms = int(time.time() * 1000)
    log(f"预热抓取 {ROLL_DAYS} 天 1m K 线（um + spot）……")
    um_rows = fetch_klines(FAPI, "/fapi/v1/klines", SYMBOL, None, 1500)
    need = ROLL_DAYS * 1440 + 10
    while len(um_rows) < need:
        older = fetch_klines(FAPI, "/fapi/v1/klines", SYMBOL, um_rows[0][0] - 1, 1500)
        if not older:
            break
        um_rows = older + um_rows
    sp_rows = fetch_klines(SPOT_API, "/api/v3/klines", SYMBOL, None, 1000)
    while len(sp_rows) < need:
        older = fetch_klines(SPOT_API, "/api/v3/klines", SYMBOL, sp_rows[0][0] - 1, 1000)
        if not older:
            break
        sp_rows = older + sp_rows
    log(f"预热完成 um={len(um_rows)} spot={len(sp_rows)}")
    return um_rows, sp_rows, need


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log(f"启动：SYMBOL={SYMBOL} H={HORIZON} thr={THR:.5f} slots={SLOTS} "
        f"cooldown={COOLDOWN_MIN}m | 日志 {log_path}")

    um_rows, sp_rows, need = warm_up()

    open_positions: list[dict] = []   # {bar_close_ms, anchor, dir, p, ...}
    last_entry_ms = 0
    seen_bars: set[int] = set()

    while True:
        try:
            now_ms = int(time.time() * 1000)
            # 1) 结算到期持仓（结算 bar：open_time = 信号 bar 的 open_time = close_time-1min，
            #    其 close_time = entry + H*MS_MIN，即 close[t+H] vs close[t]）
            for pos in [p for p in open_positions if now_ms >= p["settle_due_ms"]]:
                entry_open = pos["bar_close_ms"] - MS_MIN
                rows = fetch_klines(FAPI, "/fapi/v1/klines", SYMBOL,
                                    entry_open + HORIZON * MS_MIN - 1, 2)
                if rows and rows[-1][0] == entry_open:
                    settle_close = float(rows[-1][4])
                    pos["win"] = ((settle_close > pos["anchor"]) if pos["dir"] == 1
                                  else (settle_close < pos["anchor"]))
                    pos["settle_ms"] = int(time.time() * 1000)
                    pos["settle_close"] = settle_close
                    rec = {k: pos[k] for k in ("bar_close_ms", "anchor", "dir", "p",
                                               "submit_ms", "latency_ms", "settle_ms",
                                               "settle_close", "win")}
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"type": "settle", **rec}, ensure_ascii=False) + "\n")
                    open_positions.remove(pos)
                    log(f"结算 dir={pos['dir']} anchor={pos['anchor']:.2f} "
                        f"settle={settle_close:.2f} → {'WIN' if pos['win'] else 'LOSS'}")
                    notify("bnbt settle",
                           f"{dt.datetime.fromtimestamp(pos['bar_close_ms'] / 1000, dt.timezone.utc):%m-%d %H:%M} "
                           f"p={pos['p']:.3f} → {'WIN' if pos['win'] else 'LOSS'}")
                else:
                    pos["settle_due_ms"] += 30_000  # 数据未就绪，30s 后重试

            # 2) 等下一根 bar close（每分钟 :02 起处理）
            next_close = (now_ms // MS_MIN + 1) * MS_MIN
            wake = next_close + 2_000
            if now_ms < wake:
                time.sleep((wake - now_ms) / 1000)
                continue
            bar_close_ms = next_close  # 刚结束的 bar 的 close_time（归一化口径）

            # 3) 增量拉最新 bar（um + spot）
            um_rows += fetch_klines(FAPI, "/fapi/v1/klines", SYMBOL, None, 3)
            sp_rows += fetch_klines(SPOT_API, "/api/v3/klines", SYMBOL, None, 3)
            um_rows = um_rows[-need:]
            sp_rows = sp_rows[-need:]
            t_data = int(time.time() * 1000)
            if bar_close_ms in seen_bars:
                continue
            df = to_df(um_rows, sp_rows)
            df = df.filter(pl.col("close_time") <= bar_close_ms)
            last_ct = int(df.tail(1)["close_time"].item()) if df.height else 0
            if df.height < 3000 or last_ct != bar_close_ms:
                log(f"bar {bar_close_ms} 数据未就绪/不足（{df.height} 行 last={last_ct}），跳过")
                seen_bars.add(bar_close_ms)
                continue

            # 4) 特征 + 推理（与训练口径同源）
            feat_df, _ = kl.build(df)
            feat_df, _ = _hs.add_flow(feat_df, [])
            t_feat = int(time.time() * 1000)
            p, direction = predict_last(feat_df)
            t_pred = int(time.time() * 1000)
            seen_bars.add(bar_close_ms)

            wd = dt.datetime.fromtimestamp(bar_close_ms / 1000, dt.timezone.utc).weekday() + 1
            if wd > 5:
                continue  # 周末不交易（口径：UTC Mon-Fri）

            # 5) 风控闸门：有效期 / 冷却 / 槽位
            if now_ms >= meta["valid_until_ms"]:
                log("模型已过有效期，停止开新单（需跑 h15wdexp 导出下月模型）")
                time.sleep(60)
                continue
            ok_cooldown = bar_close_ms - last_entry_ms >= COOLDOWN_MIN * MS_MIN
            ok_slots = len(open_positions) < SLOTS
            if np.abs(p - .5) < THR:
                continue
            if not ok_cooldown or not ok_slots:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"type": "reject", "bar_close_ms": bar_close_ms,
                                        "p": p, "reason": "cooldown" if not ok_cooldown
                                        else "no_slot"}) + "\n")
                continue

            # 6) paper 开仓：锚价 = 该 bar 的 um close（与回放 target 同源）；
            #    同时记该 bar 的指数 close 供「结算价 vs close」对账
            anchor = float(df.tail(1)["close"].item())
            try:
                with urllib.request.urlopen(
                        f"{FAPI}/fapi/v1/indexPriceKlines?symbol={SYMBOL}&interval=1m&limit=1",
                        timeout=10) as r:
                    idx_close = float(json.loads(r.read().decode())[0][4])
            except Exception:
                idx_close = float("nan")
            t_submit = int(time.time() * 1000)
            pos = dict(bar_close_ms=bar_close_ms, anchor=anchor, index_close=idx_close,
                       dir=direction, p=p, thr=THR,
                       submit_ms=t_submit, latency_ms=t_submit - bar_close_ms,
                       ms_data=t_data - bar_close_ms, ms_feat=t_feat - t_data,
                       ms_pred=t_pred - t_feat,
                       settle_due_ms=bar_close_ms + HORIZON * MS_MIN + 2_000)
            open_positions.append(pos)
            last_entry_ms = bar_close_ms
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "entry", **pos}, ensure_ascii=False) + "\n")
            log(f"ENTRY dir={direction} p={p:.4f} anchor={anchor:.2f} "
                f"latency={pos['latency_ms']}ms (data {pos['ms_data']} / feat {pos['ms_feat']} "
                f"/ pred {pos['ms_pred']}) 持仓 {len(open_positions)}")
            notify("bnbt entry",
                   f"{dt.datetime.fromtimestamp(bar_close_ms / 1000, dt.timezone.utc):%m-%d %H:%M} "
                   f"dir={'UP' if direction else 'DOWN'} p={p:.3f} anchor={anchor:.0f}")
        except KeyboardInterrupt:
            log("手动退出")
            break
        except Exception as e:
            log(f"循环异常：{e!r}，60s 后重试")
            time.sleep(60)

    print("EXIT")


if __name__ == "__main__":
    main()
