"""本地 Kaggle 编排器（不进 kernel，仅本地用）。

按 --project 在临时目录生成 kernel（拷贝 kaggle_bootstrap.py + 写 entry.txt + 写 kernel-metadata.json），
然后 kaggle kernels push → 轮询 status → 拉 logs（可选解析关键指标）。

约定：
- 默认 enable_gpu=false，只用 CPU（faiss-cpu / lightgbm CPU），绝不自动开 GPU；
- GPU 例外（固定策略）：神经网络/时序模型（CNN/TCN/LSTM/Transformer、morph_ts、
  nn_tcn、kline_dl* 等）在 PROJECTS 对应项写 gpu=True 即可开 GPU；其余项目一律 CPU，
  不装 faiss-gpu。详见 `Kaggle工作流设计.md` §9.6；
- 运行由你显式触发，不会像某些 IDE 插件偷偷占 Kaggle GPU 配额；
- kernel-metadata 模板化在此，项目文件夹里不再散落 json。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
# 公用组件在独立的 kaggle-tools 仓库（../../kaggle-tools），bootstrap 不属于任何业务项目
KTOOLS = os.path.join(os.path.dirname(REPO_ROOT), "kaggle_tools")
BOOTSTRAP = os.path.join(KTOOLS, "kaggle_bootstrap.py")
SECRETS = os.path.join(REPO_ROOT, ".codebuddy", "settings.json")   # 已被 .gitignore


def _secrets(names):
    """从本地 settings.json 取指定密钥；缺失就跳过（对应 env 由项目自己校验）。"""
    if not names:
        return {}
    try:
        with open(SECRETS, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        print(f"[warn] 读不到 {SECRETS}，缺 {','.join(names)}")
        return {}
    return {k: d[k] for k in names if k in d}

# 各项目的 kernel 配置（slug / title / 入口 / 数据集 / 是否需联网）
PROJECTS = {
    "morph": dict(
        slug="byh850515/btc-vs-eth-faiss-cpu-2020",
        title="BTC vs ETH 价格形态聚类存在性证明 (faiss-cpu, 2020+)",
        entry="morph.kaggle_entry",
        enable_internet=True,
        dataset_sources=["byh850515/eth-btc-1m-2020"],
    ),
    # 外部参考（termbin f8mx）可借鉴项 A/B：方向步进 / 自相关状态 / 分裂专模 / 极浅树
    # 判据：roll3d 三窗均值 +≥0.5pp 且最差窗不退化（单窗 <1.5pp 视为噪声）
    "borrow": dict(
        slug="byh850515/btcusdt-borrowed-idea-ab",
        title="BTCUSDT Borrowed Idea AB",
        entry="morph.borrow_ab",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"OFFSETS": "0,60,120", "SEEDS": "42,43", "ROUNDS": "60",
             "TRAIN_STRIDE": "2",
             "VARIANTS": "base,dir,auto,diraut,regime,shallow",
             "OUT": "/kaggle/working/borrow_pred.parquet"},
    ),
    # K 线腿引入非价格新信息（资金费率/持仓量/大户多空比/taker 多空量比）
    "newinfo": dict(
        slug="byh850515/btcusdt-kline-newinfo",
        title="BTCUSDT Kline NewInfo",
        entry="morph.kline_newinfo",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"OFFSETS": "0,60,120", "SEEDS": "42,43", "ROUNDS": "60",
             "TRAIN_STRIDE": "2"},
    ),
    # Stoch「指标趋势线突破」（用户实盘画法）：斜率是否决定延续性、到极值要多久
    # 纯统计，CPU；数据（ETHUSDT 1m）在 kernel 内从 GitHub Release 拉，不占本地带宽
    "kdtrend": dict(
        slug="byh850515/ethusdt-stoch-trendline",
        title="ETHUSDT Stoch Trendline Breakout",
        entry="morph.kd_trendline",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "ETHUSDT", "YEARS": "2024,2025,2026", "MINS": "1,5"},
    ),
    # 波动率分桶：低波动期是否更好预测、是否该只在低波动档下单
    "volbkt": dict(
        slug="byh850515/btcusdt-vol-bucket",
        title="BTCUSDT Vol Bucket",
        entry="orderbook.vol_bucket",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
        env={"OFFS": "0,30", "SEEDS": "42,43,44,45,46", "ROUNDS": "60", "NB": "5"},
    ),
    # 指标稳定性：只换种子组，看 static / roll_1d / roll_3d 各自抖多少
    "mstab": dict(
        slug="byh850515/btcusdt-metric-stability",
        title="BTCUSDT Metric Stability",
        entry="orderbook.metric_stability",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
        env={"OFF": "0", "ROUNDS": "60",
             "SEED_GROUPS": "42,43,44,45,46;142,143,144,145,146;242,243,244,245,246"},
    ),
    # 复跑 2026-11-03 那条产出 0.6410 的旧链路（fusion_kl.py），落 pred 供离线核对
    "fuseold": dict(
        slug="byh850515/btcusdt-fuse-old-repro",
        title="BTCUSDT Fuse Old Repro",
        entry="orderbook.fusion_kl",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features",
                         "byh850515/btcusdt-1m-full-2020"],
        env={"KAGGLE_OFFSETS": "0", "KAGGLE_OSEEDS": "42,43,44,45,46",
             "KAGGLE_KSEEDS": "42,43,44", "KAGGLE_HORIZON": "3",
             "KAGGLE_FUSION_PRED": "/kaggle/working/old_pred.parquet"},
    ),
    # 口径对照：同一模型在 static_val / roll_1d / roll_3d 下的数字 + 覆盖天/单天峰值自证
    "caliber": dict(
        slug="byh850515/btcusdt-caliber-check",
        title="BTCUSDT Caliber Check",
        entry="orderbook.caliber_check",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
        env={"OFFS": "0", "SEEDS": "42,43,44,45,46", "ROUNDS": "60", "WF_WIN": "365",
             "ES": "1", "WF": "0"},
    ),
    # 三项已验证有效的改动合成：wf365 重训 + no_mom + 融合，扫 w×K 给最优操作点
    "best": dict(
        slug="byh850515/btcusdt-best-combo",
        title="BTCUSDT Best Combo",
        entry="orderbook.best_combo",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features",
                         "byh850515/btcusdt-1m-full-2020"],
        env={"OFFS": "0,60,120", "OSEEDS": "42,43,44", "KSEEDS": "42,43",
             "ROUNDS": "60", "WF_WIN": "365"},
    ),
    # taker 主动成交多空量比（5 分钟 metrics）作为 K 线腿新信息：lag0 vs lag5 对照前视幅度
    "taker": dict(
        slug="byh850515/btcusdt-kline-taker",
        title="BTCUSDT Kline Taker",
        entry="morph.kline_taker",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"OFFSETS": "0,60,120", "SEEDS": "42,43", "ROUNDS": "60",
             "TRAIN_STRIDE": "1", "VARIANTS": "base,recent,lag5,lag0,takonly"},
    ),
    # 诊断：newinfo 异常高 AUC 的泄漏源
    "newdiag": dict(
        slug="byh850515/btcusdt-newinfo-diag",
        title="BTCUSDT NewInfo Diag",
        entry="morph.newinfo_diag",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={},
    ),
    # 盘口腿 walk-forward 滚动重训：验证"模型太旧/漂移"是不是 0.62 卡住的主因
    "wfrefit": dict(
        slug="byh850515/btcusdt-wf-refit",
        title="BTCUSDT WF Refit",
        entry="orderbook.wf_refit",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
        env={"OFFS": "0,60,120", "SEEDS": "42,43,44", "BASE_SEEDS": "42,43,44,45,46",
             "ROUNDS": "60", "WINS": "180,365"},
    ),
    # 两腿融合 + 频次-准确率曲线（65% 目标的落点）
    "fusek": dict(
        slug="byh850515/btcusdt-fuse-kbest",
        title="BTCUSDT Fuse KBest",
        entry="orderbook.fuse_kbest",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features",
                         "byh850515/btcusdt-1m-full-2020"],
        env={"OFFS": "0,60,120", "OSEEDS": "42,43,44,45,46", "KSEEDS": "42,43",
             "ROUNDS": "60", "KL_SUBSET": "no_mom",
             "OUT": "/kaggle/working/fuse_pred.parquet"},
    ),
    # K 线腿特征组消融：定位独立信息在哪一类特征（第 1 步：单腿提升）
    "ablate": dict(
        slug="byh850515/btcusdt-kline-ablate",
        title="BTCUSDT Kline Ablate",
        entry="morph.kline_ablate",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"OFFSETS": "0,60,120", "SEEDS": "42,43", "ROUNDS": "60",
             "TRAIN_STRIDE": "2",
             "VARIANTS": "all,no_mom,flow_shape,flow_only,shape_only,vol_shape",
             "OUT": "/kaggle/working/ablate_pred.parquet"},
    ),
    # K 线腿多 horizon 的滚动 z 复核：§26 的 h 扫描是 static 口径，需确认 10/15min 优势是否真实
    "khz": dict(
        slug="byh850515/btcusdt-kline-h-roll",
        title="BTCUSDT Kline H Roll",
        entry="morph.kline_h_roll",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"HS": "3,5,10,15,30", "OFFSETS": "0,60,120", "SEEDS": "42,43",
             "ROUNDS": "60", "TRAIN_STRIDE": "2"},
    ),
    # 同上实验的最终裁决：把 regime 分裂专模搬到**盘口腿（生产腿）**，口径与 znorm_eval 一致
    "borrowob": dict(
        slug="byh850515/btcusdt-borrow-regime-ob",
        title="BTCUSDT Borrow Regime OB",
        entry="orderbook.borrow_ob",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
        env={"OFFS": "0,60,120", "SEEDS": "42,43,44,45,46", "ROUNDS": "60",
             "VARIANTS": "base,auto,regime,rauto"},
    ),
    "orderbook": dict(
        slug="byh850515/btc-orderbook-lgbm",
        title="BTCUSDT OrderBook Features - LightGBM t+3",
        entry="orderbook.train",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
    ),
    "fusion": dict(
        slug="byh850515/btcusdt-orderbook-x-faiss-morph-fusion-a-b",
        title="BTCUSDT OrderBook x faiss Morph Fusion A/B",
        entry="orderbook.fusion_test",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features", "byh850515/eth-btc-1m-2020"],
        env={"KAGGLE_HORIZON": "3",
             "KAGGLE_FUSION_PRED": "/kaggle/working/fusion_pred_3m.parquet",
             "KAGGLE_FUSION_DERIVED": "1",
             "KAGGLE_FUSION_DECAY": "120",
             "KAGGLE_FUSION_WFIXED": "0"},
    ),
    "fusion15": dict(
        slug="byh850515/btcusdt-orderbook-x-faiss-morph-fusion-a-b",
        title="BTCUSDT OrderBook x faiss Morph Fusion A/B",
        entry="orderbook.fusion_test",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features", "byh850515/eth-btc-1m-2020"],
        env={"KAGGLE_HORIZON": "15"},
    ),
    # 3min orderbook 变体矩阵：一次跑多组特征/权重/过滤/超参，快速定位有效方向
    "matrix3": dict(
        slug="byh850515/btcusdt-fusion-matrix-3min",
        title="BTCUSDT Fusion Matrix 3min",
        entry="orderbook.fusion_matrix",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
        env={"KAGGLE_HORIZON": "3",
             "KAGGLE_HORIZONS": "1",
             "KAGGLE_VARIANTS": "base,derived,reg,dr",
             "KAGGLE_TEST_OFFSETS": "0",
             "KAGGLE_SEEDS": "42,43,44,45,46,47,48,49,50,51",
             "KAGGLE_FUSION_PRED": "/kaggle/working/matrix_pred.parquet"},
    ),
    # 纯 K 线 3min 模型：5.5 年数据（2020+）+ 60 余个 K 线特征
    "kline3": dict(
        slug="byh850515/btcusdt-kline-feats-3min",
        title="BTCUSDT Kline Feats 3min",
        entry="morph.kline_lgb",
        enable_internet=True,
        dataset_sources=[],
        env={"KAGGLE_HORIZON": "3",
             "KAGGLE_TEST_OFFSETS": "0"},
    ),
    # 3min 攻坚 4：固定轮数 vs 早停（修集成不稳定）
    "h3fixed": dict(
        slug="byh850515/btcusdt-h3-fixed",
        title="BTCUSDT H3 Fixed",
        entry="orderbook.h3_fixed",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
    ),
    # 3min 攻坚 3：时段稳定性验证（多 test 段）
    "h3session": dict(
        slug="byh850515/btcusdt-h3-session",
        title="BTCUSDT H3 Session",
        entry="orderbook.h3_session",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
    ),
    # 3min 攻坚 2：时段分层 + 3 分钟累积订单流特征
    "h3time": dict(
        slug="byh850515/btcusdt-h3-time",
        title="BTCUSDT H3 Time",
        entry="orderbook.h3_time",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
    ),
    # 3min 专项攻坚（事件合约最小周期=3min）：一致性打分 + 连续加权
    "h3push": dict(
        slug="byh850515/btcusdt-h3-push",
        title="BTCUSDT H3 Push",
        entry="orderbook.h3_push",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
        env={"KAGGLE_FUSION_PRED": "/kaggle/working/h3_push_pred.parquet"},
    ),
    # 多 horizon 分数混合：h=1 强信号补 h=3（合并成单一打分）
    "blend3": dict(
        slug="byh850515/btcusdt-blend-h1-h2-h3",
        title="BTCUSDT Blend H1 H2 H3",
        entry="orderbook.blend_h",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
        env={"KAGGLE_HORIZONS": "1,2,3",
             "KAGGLE_FUSION_PRED": "/kaggle/working/blend_pred.parquet"},
    ),
    # 两腿融合：K 线 5.5 年（63 量价特征）× 盘口 15 个月（150 微观特征）——两条腿用**不同的训练集**
    "fusionkl": dict(
        slug="byh850515/btcusdt-fusion-kline-x-orderbook",
        title="BTCUSDT Fusion Kline x OrderBook",
        entry="orderbook.fusion_kl",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-orderbook-features"],
        env={"KAGGLE_HORIZON": "3",
             "KAGGLE_KSEEDS": "42,43,44",
             "KAGGLE_OSEEDS": "42,43,44,45,46",
             "KAGGLE_OFFSETS": "0,60,120",
             "KAGGLE_W_FIXED": "0.2",
             "KAGGLE_FUSION_PRED": "/kaggle/working/fusion_kl_pred.parquet"},
    ),
    # 15min 形态时序模型（1D CNN，CPU）：faiss 腿的替代/升级，产出 pred parquet 供组合器使用
    "morph15": dict(
        slug="byh850515/btcusdt-15min-morph-ts-1d-cnn-cpu",
        title="BTCUSDT 15min Morph TS 1D CNN CPU",
        entry="morph.morph_ts",
        enable_internet=True,
        dataset_sources=["byh850515/eth-btc-1m-2020"],
        env={"KAGGLE_HORIZON": "15",
             "KAGGLE_MORPH_TS_OUT": "/kaggle/working/morph_ts_15m.parquet"},
    ),
    # v2 单变量对照：v1 只用了 px/st 两通道（误挂 OHLC-only 数据）且明显欠拟合
    # (train loss 0.6911→0.6902、早停第 3 轮)。改挂 btcusdt-1m-full-2020
    # (含 volume/taker_buy_volume) 后 build_channels 自动补 vol+cvd 两通道。
    # --max-ct 把数据末尾钉到 v1 的 2026-09-30，train/val/test 切分严格一致。
    "morph15v2a": dict(
        slug="byh850515/btcusdt-15min-morph-ts-v2a-channels",
        title="BTCUSDT 15min Morph TS v2a Channels",
        entry="morph.morph_ts",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"KAGGLE_HORIZON": "15",
             "KAGGLE_MORPH_TS_OUT": "/kaggle/working/morph_ts_v2a.parquet",
             # 与 v1 完全相同的超参，唯一差异 = 多两个通道
             "MORPH_TS_ARGS": "--max-ct 1790811900000 --seeds 42,43 --epochs 6 "
                              "--patience 2 --lr 0.002 --drop 0.2 --train-stride 8 "
                              "--test-days 92 --val-days 30 --window 120"},
    ),
    "morph15v2b": dict(
        slug="byh850515/btcusdt-15min-morph-ts-v2b-fit",
        title="BTCUSDT 15min Morph TS v2b Fit",
        entry="morph.morph_ts",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"KAGGLE_HORIZON": "15",
             "KAGGLE_MORPH_TS_OUT": "/kaggle/working/morph_ts_v2b.parquet",
             # 加通道 + 修欠拟合：降 lr、放宽 dropout、样本加倍、允许多轮
             "MORPH_TS_ARGS": "--max-ct 1790811900000 --seeds 42,43 --epochs 10 "
                              "--patience 3 --lr 0.0007 --drop 0.05 --train-stride 4 "
                              "--test-days 92 --val-days 30 --window 120"},
    ),
    # v3：把「训练/选模目标」直接对准高置信尾部（§14 根因：目标错配）。
    # 回到 v1 的 2 通道 OHLC 数据与完全相同的超参，各只改一个变量，严格可比。
    "morph15v3a": dict(
        slug="byh850515/btcusdt-15min-morph-ts-v3a-tail-select",
        title="BTCUSDT 15min Morph TS v3a Tail Select",
        entry="morph.morph_ts",
        enable_internet=True,
        dataset_sources=["byh850515/eth-btc-1m-2020"],
        env={"KAGGLE_HORIZON": "15",
             "KAGGLE_MORPH_TS_OUT": "/kaggle/working/morph_ts_v3a.parquet",
             "MORPH_TS_ARGS": "--max-ct 1790811900000 --seeds 42,43 --epochs 6 "
                              "--patience 2 --lr 0.002 --drop 0.2 --train-stride 8 "
                              "--test-days 92 --val-days 30 --window 120 "
                              "--select-metric tail"},
    ),
    "morph15v3b": dict(
        slug="byh850515/btcusdt-15min-morph-ts-v3b-topq-loss",
        title="BTCUSDT 15min Morph TS v3b TopQ Loss",
        entry="morph.morph_ts",
        enable_internet=True,
        dataset_sources=["byh850515/eth-btc-1m-2020"],
        env={"KAGGLE_HORIZON": "15",
             "KAGGLE_MORPH_TS_OUT": "/kaggle/working/morph_ts_v3b.parquet",
             "MORPH_TS_ARGS": "--max-ct 1790811900000 --seeds 42,43 --epochs 6 "
                              "--patience 2 --lr 0.002 --drop 0.2 --train-stride 8 "
                              "--test-days 92 --val-days 30 --window 120 "
                              "--loss-mode topq --topq 0.10"},
    ),
    # 基线可信度检验：v1 配置完全不变，只把 test 段整体前移 92 / 184 天。
    # 若 0.6337 复现不了，说明它是 test 段运气，前面所有「优化变差」都不是改动之过。
    "morph15off1": dict(
        slug="byh850515/btcusdt-15min-morph-ts-offset-1",
        title="BTCUSDT 15min Morph TS Offset 1",
        entry="morph.morph_ts",
        enable_internet=True,
        dataset_sources=["byh850515/eth-btc-1m-2020"],
        env={"KAGGLE_HORIZON": "15",
             "KAGGLE_MORPH_TS_OUT": "/kaggle/working/morph_ts_off1.parquet",
             "MORPH_TS_ARGS": "--max-ct 1782863100000 --seeds 42,43 --epochs 6 "
                              "--patience 2 --lr 0.002 --drop 0.2 --train-stride 8 "
                              "--test-days 92 --val-days 30 --window 120"},
    ),
    "morph15off2": dict(
        slug="byh850515/btcusdt-15min-morph-ts-offset-2",
        title="BTCUSDT 15min Morph TS Offset 2",
        entry="morph.morph_ts",
        enable_internet=True,
        dataset_sources=["byh850515/eth-btc-1m-2020"],
        env={"KAGGLE_HORIZON": "15",
             "KAGGLE_MORPH_TS_OUT": "/kaggle/working/morph_ts_off2.parquet",
             "MORPH_TS_ARGS": "--max-ct 1774914300000 --seeds 42,43 --epochs 6 "
                              "--patience 2 --lr 0.002 --drop 0.2 --train-stride 8 "
                              "--test-days 92 --val-days 30 --window 120"},
    ),
    # 数据生产：2020+ 全量 um 1m K 线（含 volume/taker），产物注册为 Kaggle Dataset
    "klineds": dict(
        slug="byh850515/btcusdt-1m-full-2020-dataset-maker",
        title="BTCUSDT 1m Full 2020 Dataset Maker",
        entry="morph.make_full_dataset",
        enable_internet=True,
        dataset_sources=[],
    ),
    # 纯 K 线第十三轮：定稿二 —— 5 seed + CNN 窗口120/10epoch/CVD斜率加速度
    # 第十二轮已证 VP 无效（AUC 0.5277->0.5280，2/4 窗口反向），故 USE_VP=0
    "boost13": dict(
        slug="byh850515/btcusdt-kline-final2",
        title="BTCUSDT Kline Final2",
        entry="morph.kline_final2",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44,45,46", "ROUNDS": "60", "USE_VP": "0",
             "VP_WINS": "240,960,1440", "VP_TICK": "2.0", "VP_ANCHOR": "10",
             "CNN_CHANS": "9", "CNN_SEEDS": "42,43", "CNN_EPOCHS": "10",
             "CNN_WINDOW": "120", "CNN_STRIDE": "16"},
    ),
    # 纯 K 线第十六轮：多数票目标（修正 off-by-one 标签）+ 连涨连跌形态条件概率表
    "boost16": dict(
        slug="byh850515/btcusdt-kline-mvote2",
        title="BTCUSDT Kline MVote2",
        entry="morph.kline_mvote2",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44,45,46", "MV_SEEDS": "42,43,44", "ROUNDS": "60",
             "MVS": "5:3,5:4,10:5,10:6,10:7"},
    ),
    # 纯 K 线第十五轮：三条"新视角"复核 —— 3m 公平头对头 + 多数票目标（连开）
    "boost15": dict(
        slug="byh850515/btcusdt-kline-probe-3m-mvote",
        title="BTCUSDT Kline Probe 3m MVote",
        entry="morph.kline_probe",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44,45,46", "MV_SEEDS": "42,43,44", "ROUNDS": "60",
             "MVS": "5:3,10:6,10:5"},
    ),
    # 纯 K 线第十四轮：只把 seed 加到 5，CNN 保持第十一轮的 7 通道/60 窗口/5 epoch，
    # 隔离"seed 增益"（第十三轮 CNN9 与 CNN7 打平，混在一起看不清）
    "boost14": dict(
        slug="byh850515/btcusdt-kline-final2-cnn7",
        title="BTCUSDT Kline Final2 CNN7",
        entry="morph.kline_final2",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44,45,46", "ROUNDS": "60", "USE_VP": "0",
             "CNN_CHANS": "7", "CNN_SEEDS": "42,43", "CNN_EPOCHS": "5",
             "CNN_WINDOW": "60", "CNN_STRIDE": "8"},
    ),
    # 纯 K 线第十二轮：VP（量价分布）指标 —— POC 距离/价值区间位置/上下方量比/VWAP 偏离
    "boost12": dict(
        slug="byh850515/btcusdt-kline-vp",
        title="BTCUSDT Kline VP",
        entry="morph.kline_vp",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43", "ROUNDS": "60",
             "VP_WINS": "240,960,1440", "VP_TICK": "2.0", "VP_ANCHOR": "10"},
    ),
    # 纯 K 线第十一轮（定稿）：63特征多horizon + 无vol CNN 融合
    "boost11": dict(
        slug="byh850515/btcusdt-kline-final",
        title="BTCUSDT Kline Final",
        entry="morph.kline_final",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43", "CNN_EPOCHS": "5", "CNN_STRIDE": "8", "ROUNDS": "60"},
    ),
    # 纯 K 线第十轮：剔除总成交量特征 + CNN 7 通道（合约 CVD）
    "boost10": dict(
        slug="byh850515/btcusdt-kline-novol",
        title="BTCUSDT Kline NoVol",
        entry="morph.kline_novol",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43", "CNN_EPOCHS": "5", "CNN_STRIDE": "8", "ROUNDS": "60"},
    ),
    # 纯 K 线第九轮：多 horizon 一致性加权（h=1/2/3/5/10 互相验证）
    "boost9": dict(
        slug="byh850515/btcusdt-kline-multi-h",
        title="BTCUSDT Kline Multi H",
        entry="morph.kline_multi",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43", "ROUNDS": "60"},
    ),
    # 纯 K 线第八轮：窗口形状聚类 + 簇胜率前向编码 作为 LGB 特征
    "boost8": dict(
        slug="byh850515/btcusdt-kline-shape-cluster",
        title="BTCUSDT Kline Shape Cluster",
        entry="morph.kline_shape",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44", "ROUNDS": "60"},
    ),
    # 纯 K 线第七轮：回归目标（学幅度）+ 时间衰减权重 + 分类×回归组合
    "boost7": dict(
        slug="byh850515/btcusdt-kline-reg",
        title="BTCUSDT Kline Reg",
        entry="morph.kline_reg",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43", "ROUNDS": "60"},
    ),
    # 纯 K 线第六轮：CNN 8 通道（实体/影线/收益）+ 权重扫描融合
    "boost6": dict(
        slug="byh850515/btcusdt-kline-dl2-shape",
        title="BTCUSDT Kline DL2 Shape",
        entry="morph.kline_dl2",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44", "CNN_SEEDS": "42,43", "CNN_EPOCHS": "5",
             "CNN_STRIDE": "8", "ROUNDS": "60"},
    ),
    # 纯 K 线第五轮：3m 基础 K 线 + 1D CNN 形态模型 + 四路融合
    "boost5": dict(
        slug="byh850515/btcusdt-kline-dl-3m-cnn",
        title="BTCUSDT Kline DL 3m CNN",
        entry="morph.kline_dl",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44,45,46", "CNN_SEEDS": "42,43", "CNN_EPOCHS": "4",
             "CNN_STRIDE": "8", "CNN_STRIDE3": "4", "ROUNDS": "60"},
    ),
    # 纯 K 线第四轮：评估端中心偏移调优（mu / 单边 vs 对称），val 选参 test 评估
    "boost4": dict(
        slug="byh850515/btcusdt-kline-boost4-threshold",
        title="BTCUSDT Kline Boost4 Threshold",
        entry="morph.kline_boost4",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44,45,46", "ROUNDS": "60"},
    ),
    # 纯 K 线第三轮：8seed / 软加权 / h1-2-3 融合 / 多样性 bagging
    "boost3": dict(
        slug="byh850515/btcusdt-kline-boost3-ens",
        title="BTCUSDT Kline Boost3 Ens",
        entry="morph.kline_boost3",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44,45,46,47,48,49", "ROUNDS": "60", "ONLY": ""},
    ),
    # 纯 K 线第二轮：噪声基线（seed/窗口 sd）+ 标签净化 + 形态×符号
    "boost2": dict(
        slug="byh850515/btcusdt-kline-boost2-noise-label",
        title="BTCUSDT Kline Boost2 Noise Label",
        entry="morph.kline_boost2",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44,45,46", "ROUNDS": "60", "ONLY": ""},
    ),
    # 纯 K 线提升对照 v0-v4（1m/3m 重采样/符号累加/形态子集/堆叠），数据直接取 dataset
    "boost": dict(
        slug="byh850515/btcusdt-kline-boost-v0-v4",
        title="BTCUSDT Kline Boost v0-v4",
        entry="morph.kline_boost",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43", "ROUNDS": "60", "ONLY": ""},
    ),
    # 一条命令跑完：kernel 内直接拉 bn_hisdata 的 Release（K 线 + 订单簿特征）->
    # 算特征 -> 训练 -> 评估。迭代特征就改代码重推，不落"数据集"、不挂 Dataset。
    "twolegs": dict(
        slug="byh850515/btcusdt-two-legs-fusion",
        title="BTCUSDT Two Legs Fusion",
        entry="morph.two_legs",
        enable_internet=True,
        dataset_sources=[],
        # 一次扫 4 个 horizon：特征/数据只取一次，每条腿按 h 重训（≈11 分钟）
        env={"SYMBOL": "BTCUSDT", "KLINE_SRC": "um", "WITH_BASIS": "0",
             "HORIZONS": "3,5,10,15", "TARGET_TPD": "15", "ROUNDS": "2000"},
    ),
    # h=3 专用宽表尝试（K线 + 订单簿 + 跨域），**独立于 twolegs 基线**，便于回退；
    # 每次跑完把 EXP 行抄进 `实验详录.md 篇四`。
    "h3wide": dict(
        slug="byh850515/btcusdt-h3-wide",
        title="BTCUSDT H3 Wide",
        entry="morph.h3_wide",
        enable_internet=True,
        dataset_sources=[],
        # FEATS 逗号分隔：一次内核里跑多组特征集（数据/跨域只算一次）
        # 多 seed（≥5）概率平均：单 seed 的 ±0.5pp 差异淹没在种子方差里（记录 §待办 1）
        env={"SYMBOL": "BTCUSDT", "FEATS": "ob,ob+cross,k+ob,k+ob+cross", "HORIZON": "3",
             "TARGET_TPD": "15", "ROUNDS": "2000", "EXP": "W",
             "SEEDS": "42,43,44,45,46"},
    ),
    # 2026-11-22 用户目标：周末现役 h3 完全冻结；只在工作日重训专模，保持 10~15 单/天并提胜率。
    # 新 slug，不动 byh850515/btcusdt-h3-gate 及任何现役产物；CPU（LightGBM）。
    "h3wdmodel": dict(
        slug="byh850515/h3-weekday-model",
        title="H3 Weekday Model",
        entry="morph.h3_weekday_model",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "3", "TPD_WD": "12",
             "ROUNDS": "2000", "SEEDS": "42,43,44,45,46", "EXP": "WD1"},
    ),
    # A/B：val 是否并入训练集重训（用户 2026-11-14 提出）。A=现役 64/16/20，
    # B=train+val 重训（轮数固定为 A 的平均早停轮数），阈值同分位保证单量可比。
    "h3retrain": dict(
        slug="byh850515/btcusdt-h3-retrain-ab",
        title="BTCUSDT H3 Retrain AB",
        entry="morph.h3_retrain",
        enable_internet=True,
        dataset_sources=[],          # 数据由 kaggle_bootstrap 从 GitHub release 拉
        env={"HORIZON": "3", "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "TPD": "15"},
    ),
    # 提 AUC 扫描：模型复杂度 × 标签净化（剔除 |ret3|<eps 的随机样本）。
    # 动机：早停只有 24~49 棵，怀疑「AUC 0.54 是上限」有参数因素。
    "h3sweep": dict(
        slug="byh850515/btcusdt-h3-sweep",
        title="BTCUSDT H3 Sweep",
        entry="morph.h3_sweep",
        enable_internet=True,
        dataset_sources=[],
        env={"HORIZON": "3", "SEEDS": "42,43,44", "ROUNDS": "2000", "TPD": "15",
             "EPS_LIST": "0,0.00005,0.0001"},
    ),
    # 时序动态特征：184 列快照 -> 加速度差分/3 分钟滚动。唯一没榨过的信息维度。
    "h3lagfeat": dict(
        slug="byh850515/btcusdt-h3-lagfeat",
        title="BTCUSDT H3 Lagfeat",
        entry="morph.h3_lagfeat",
        enable_internet=True,
        dataset_sources=[],
        env={"HORIZON": "3", "SEEDS": "42,43,44", "ROUNDS": "2000", "TPD": "15",
             "SETS": "base,d1,d1m3"},
    ),
    # horizon 阶梯：§29.5 落地决策。现役信号 h=3（小平台有 3m），币安最短 10m、赔率 0.8
    # （平衡线 55.56%）。同口径（184 列纯订单簿 / val 定阈值 / test 评估）一次跑 3,5,10,15，
    # 看 h=10 胜率能否过 55.56%：>57% 币安可当主力，55~57% 只能补充，<55.56% 直接否掉。
    "h3hz": dict(
        slug="byh850515/btcusdt-h3-hz",
        title="BTCUSDT H3 Horizon Ladder",
        entry="morph.h3_lagfeat",
        enable_internet=True,
        dataset_sources=[],
        env={"HORIZONS": "3,5,10,15", "SETS": "base",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "TPD": "15"},
    ),
    # 等单量对照（2026-11-15）：外部 notebook 报 h=10 58.3%@12.7单/天，我们 h=10 是
    # 53.68%@48.6单/天。胜率是单量的函数（§18），不同单量不能比。这里对每档 tpd
    # 各自在 val 定阈值，输出 h=3 与 h=10 的「单量-胜率」曲线，把特征差异和口径差异分离。
    "h3eq": dict(
        slug="byh850515/btcusdt-h3-equal-tpd",
        title="BTCUSDT H3 Equal TPD Curve",
        entry="morph.h3_lagfeat",
        enable_internet=True,
        dataset_sources=[],
        env={"HORIZONS": "3,10", "SETS": "base",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000",
             "TPD_LIST": "120,60,30,15,10,5,2"},
    ),
    # h=10 因果阈值实盘口径（2026-11-15）：kline_long 的 @日均15单 是全期 top-K（前视），
    # 2026-11-22：h10 K 线工作日专模对照（不用盘口；周末 h3 冻结）。新 slug，CPU。
    "h10wdmodel": dict(
        slug="byh850515/h10-weekday-model",
        title="H10 Weekday Model",
        entry="morph.h10_weekday_model",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "1460",
             "TPD_WD": "12", "ROUNDS": "2000", "SEEDS": "42,43,44,45,46", "EXP": "WD1"},
    ),
    # 2026-11-22：与现役 h10sig 同口径的逐月 walk-forward 工作日专模（WEEKDAY_ONLY=1）。
    # 单切分版 h10wdmodel 只用于快速诊断；这个才是可比较的滚动版本，CPU，新 slug。
    "h10wdroll": dict(
        slug="byh850515/h10-weekday-roll",
        title="H10 Weekday Roll",
        entry="morph.h10_weekday_roll",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "1460",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "8,12", "PRIMARY_TPD": "12", "KLINE_FROM": "2020", "PLACEBO": "0"},
    ),
    # 这里把 h3_signal 的纪律搬到 h=10——阈值只在窗口尾部 thr 段定，逐月 walk-forward。
    # 目标：无前视胜率 ≥60%（主操作点预登记 tpd=8，不事后挑最优点）。
    "h10sig": dict(
        slug="byh850515/btcusdt-h10-causal-signal",
        title="BTCUSDT H10 Causal Signal",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8", "KLINE_FROM": "2020"},
    ),
    # h10sig 的单变量衍生（2026-11-15，基线 tpd=8 无前视 63.32%）。
    # A：es/thr 压到各 3% —— 基线里 thr 10%+es 5% 占 219 天，模型预测时最后一次见数据是 219 天前。
    "h10sigA": dict(
        slug="byh850515/btcusdt-h10-causal-a",
        title="BTCUSDT H10 Causal A",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.03", "THR_FRAC": "0.03",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8", "KLINE_FROM": "2020"},
    ),
    # B：滚动窗 4 年 -> 2 年，适应最近 regime（其余同基线）。
    "h10sigB": dict(
        slug="byh850515/btcusdt-h10-causal-b",
        title="BTCUSDT H10 Causal B",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "730", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8", "KLINE_FROM": "2020"},
    ),
    # h=10 训练口径诊断（2026-11-15）：train AUC 0.62 / valid 0.53 是否过拟合 + 有无泄漏。
    # placebo（打乱训练标签）验泄漏；stride=HORIZON 抽样去掉 90% 冗余样本（标签重叠），顺带快 10 倍。
    "h10diag": dict(
        slug="byh850515/btcusdt-h10-diag",
        title="BTCUSDT H10 Diag",
        entry="morph.h10_diag",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "SEEDS": "42,43",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "WINDOWS": "2026-08,2026-09,2026-10", "STRIDES": "1,10", "TPD": "8",
             "KLINE_FROM": "2020"},
    ),
    # ETH h=10（2026-11-15）：BTC h=10 已定案 63.59%，但 ETH 只测过 h=30（月度 std 10.6pp、
    # 连续 3 个月破 45%，判负）。h=10 从未测过，用同一套因果阈值管线跑一次。
    "h10eth": dict(
        slug="byh850515/ethusdt-h10-causal-signal",
        title="ETHUSDT H10 Causal Signal",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "ETHUSDT", "HORIZON": "10", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-11",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8", "KLINE_FROM": "2020"},
    ),
    # C：多一个月真正没看过的样本外（2026-11 只有半个月，样本少，仅作前向确认）。
    "h10sigC": dict(
        slug="byh850515/btcusdt-h10-causal-c",
        title="BTCUSDT H10 Causal C",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-11",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8", "KLINE_FROM": "2020"},
    ),
    # 记忆回放（2026-11-16，用户经验）：近期 90 天 + 历史「预测正确」样本 2 万条，等价占比约 18%。
    # 用户原项目：近期 10 万行（≈70 天）+ 2 万历史正确样本，稳定阶段约 +2pp。
    # **必须短窗**：记忆池只由已评估测试月的样本外预测构成（严格因果），
    # 若近期窗是 1460d，所有已评估月都在窗内 → 被「行号<窗口起点」全剔除，池恒空。
    # 对照组为同窗无记忆；参照现役 1460d 基线 h=10 63.32% / h=5 59.74% / h=15 59.61%。
    # 判据：与同窗无记忆版比，tpd=8 胜率 +1pp 以上 **且** 月 min 不下降，才算有效。
    "mem10": dict(
        slug="byh850515/btcusdt-h10-mem90-control",
        title="BTCUSDT H10 Mem90 Control",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "90", "MEM_N": "0",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.80,0.828", "KLINE_FROM": "2020"},
    ),
    "mem10x": dict(
        slug="byh850515/btcusdt-h10-mem90-20k",
        title="BTCUSDT H10 Mem90 +20k",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "90", "MEM_N": "20000",
             "MEM_W": "1.0", "MEM_PER_MONTH": "2000",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.80,0.828", "KLINE_FROM": "2020"},
    ),
    # 历史预测**不进训练集**，只做「分档胜率 + 滚动因果否决」诊断（MEM_MODE=export）。
    # 回答：历史预测里到底有没有可用的排序信息（meta 过滤器的前置验证）。
    "mem10e": dict(
        slug="byh850515/btcusdt-h10-mem-export",
        title="BTCUSDT H10 Mem Export",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "90", "MEM_MODE": "export",
             "MEM_N": "0", "HIST_BINS": "5", "HIST_MIN": "250", "HIST_MIN_BUCKET": "40",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.80,0.828", "KLINE_FROM": "2020"},
    ),
    "mem5e": dict(
        slug="byh850515/btcusdt-h5-mem-export",
        title="BTCUSDT H5 Mem Export",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "5", "WIN_DAYS": "90", "MEM_MODE": "export",
             "MEM_N": "0", "HIST_BINS": "5", "HIST_MIN": "250", "HIST_MIN_BUCKET": "40",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.818,0.838", "KLINE_FROM": "2020"},
    ),
    "mem15e": dict(
        slug="byh850515/btcusdt-h15-mem-export",
        title="BTCUSDT H15 Mem Export",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "WIN_DAYS": "90", "MEM_MODE": "export",
             "MEM_N": "0", "HIST_BINS": "5", "HIST_MIN": "250", "HIST_MIN_BUCKET": "40",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.838,0.853", "KLINE_FROM": "2020"},
    ),
    # VP 量价分布在强正则化（reg2）基线下的重测：当年判「无效」时用的是
    # num_leaves=63/mcs=100 的过拟合配置，且实测其实有 +0.0011。
    "vp10": dict(
        slug="byh850515/btcusdt-h10-vp-probe",
        title="BTCUSDT H10 VP Probe",
        entry="morph.vp_probe",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "90", "PAY": "0.80",
             "SEEDS": "42,43,44", "ROUNDS": "2000",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "VP_WINS": "240,960,1440", "VP_ANCHOR": "10", "VP_TICK": "2.0",
             "VP_SELFCHECK": "1", "KLINE_FROM": "2020"},
    ),
    # 超参随机搜索：选参段 2026-01~06（只优化「14~22 单/天」区间的 EV），
    # 报告段 2026-07~10 与 2025 全年完全不参与选参。30 trials、6 维随机采样。
    "aucs10": dict(
        slug="byh850515/btcusdt-h10-auc-search",
        title="BTCUSDT H10 AUC Search",
        entry="morph.auc_search",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "90", "PAY": "0.80",
             "N_TRIALS": "30", "SEARCH_SEEDS": "42,43", "REPORT_SEEDS": "42,43,44",
             "SEARCH_RANGE": "2026-01,2026-06",
             "REPORT_RANGE_1": "2026-07,2026-10", "REPORT_RANGE_2": "2025-01,2025-12",
             "TPD_GRID": "12,15,18,20", "TPD_LO": "14", "TPD_HI": "22",
             "BARS_PER_DAY": "1440", "KLINE_FROM": "2020"},
    ),
    # 超参验证：把 auc_probe 选出的强正则化档位套回 mem_replay 的**实盘口径**
    # （逐月阈值 + 5 seeds），与已有 control 日志直接对照（配置其余部分完全相同）。
    "reg10": dict(
        slug="byh850515/btcusdt-h10-lgb-reg2",
        title="BTCUSDT H10 Lgb Reg2",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "90", "MEM_MODE": "off",
             "LGB_REG": "reg2",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.80,0.828", "KLINE_FROM": "2020"},
    ),
    "reg5": dict(
        slug="byh850515/btcusdt-h5-lgb-reg2",
        title="BTCUSDT H5 Lgb Reg2",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "5", "WIN_DAYS": "90", "MEM_MODE": "off",
             "LGB_REG": "reg2",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.818,0.838", "KLINE_FROM": "2020"},
    ),
    "reg15": dict(
        slug="byh850515/btcusdt-h15-lgb-reg2",
        title="BTCUSDT H15 Lgb Reg2",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "WIN_DAYS": "90", "MEM_MODE": "off",
             "LGB_REG": "reg2",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.838,0.853", "KLINE_FROM": "2020"},
    ),
    # reg2 接线到**生产入口**（2026-11-16）：上面的 reg10/5/15 走的是 mem_replay 的
    # 90 天窗实验口径，而现役生产是 h10_signal + WIN_DAYS=1460。这三项只改超参档位，
    # 其余（窗长/切分/阈值/seeds/主操作点 tpd=8）与现役 h10sig 逐字相同，用来确认
    # 接线后回归能否在长窗上复现"同向改善"，而不是只在小窗实验里成立。
    "h10sigR": dict(
        slug="byh850515/btcusdt-h10-causal-signal-reg2",
        title="BTCUSDT H10 Causal Signal Reg2",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10", "LGB_REG": "reg2",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8", "KLINE_FROM": "2020"},
    ),
    # h5sigR / h15sigR 目前**未运行**：H10（唯一有完整 OOS 证据的周期）在长窗上
    # tpd=8 已判负（62.33% vs base 63.32%，月 min −3.29pp，见记录 §11），按预登记判据
    # 不再外推到 H5/H15。配置保留，若将来训练窗长/样本量变化可再测。
    "h5sigR": dict(
        slug="byh850515/btcusdt-h5-causal-signal-reg2",
        title="BTCUSDT H5 Causal Signal Reg2",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "5", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10", "LGB_REG": "reg2",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.818,0.838", "KLINE_FROM": "2020"},
    ),
    "h15sigR": dict(
        slug="byh850515/btcusdt-h15-causal-signal-reg2",
        title="BTCUSDT H15 Causal Signal Reg2",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10", "LGB_REG": "reg2",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.838,0.853", "KLINE_FROM": "2020"},
    ),
    # AUC 探针：Stage1 比 5 组超参（全仓库硬编码 num_leaves=63/mcs=100，从未搜过），
    # Stage2 比 base / +struct / +liq / +both（后两组写好但从未验证）。
    "auc10": dict(
        slug="byh850515/btcusdt-h10-auc-probe",
        title="BTCUSDT H10 AUC Probe",
        entry="morph.auc_probe",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "90",
             "SEEDS": "42,43,44", "ROUNDS": "2000", "STAGE": "all",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "PRIMARY_TPD": "8", "BARS_PER_DAY": "1440", "KLINE_FROM": "2020"},
    ),
    "auc5": dict(
        slug="byh850515/btcusdt-h5-auc-probe",
        title="BTCUSDT H5 AUC Probe",
        entry="morph.auc_probe",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "5", "WIN_DAYS": "90",
             "SEEDS": "42,43,44", "ROUNDS": "2000", "STAGE": "all",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "PRIMARY_TPD": "8", "BARS_PER_DAY": "1440", "KLINE_FROM": "2020"},
    ),
    "auc15": dict(
        slug="byh850515/btcusdt-h15-auc-probe",
        title="BTCUSDT H15 AUC Probe",
        entry="morph.auc_probe",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "WIN_DAYS": "90",
             "SEEDS": "42,43,44", "ROUNDS": "2000", "STAGE": "all",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "PRIMARY_TPD": "8", "BARS_PER_DAY": "1440", "KLINE_FROM": "2020"},
    ),
    # 阈值稳健化：同一次训练并行对比 raw / ewma / hist / mix 四种阈值估计（完全配对）。
    # 病根是 thr 由 test 前 ~9 天估 99.4% 分位，抖动 8 倍、单量 1.5~51 单/天。
    "thr10": dict(
        slug="byh850515/btcusdt-h10-thr-robust",
        title="BTCUSDT H10 Thr Robust",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "90", "MEM_MODE": "off",
             "THR_MODES": "raw,wide,widemi", "THR_ALPHA": "0.5", "THR_HIST_MIN": "1",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.80,0.828", "KLINE_FROM": "2020"},
    ),
    "thr5": dict(
        slug="byh850515/btcusdt-h5-thr-robust",
        title="BTCUSDT H5 Thr Robust",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "5", "WIN_DAYS": "90", "MEM_MODE": "off",
             "THR_MODES": "raw,wide,widemi", "THR_ALPHA": "0.5", "THR_HIST_MIN": "1",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.818,0.838", "KLINE_FROM": "2020"},
    ),
    "thr15": dict(
        slug="byh850515/btcusdt-h15-thr-robust",
        title="BTCUSDT H15 Thr Robust",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "WIN_DAYS": "90", "MEM_MODE": "off",
             "THR_MODES": "raw,wide,widemi", "THR_ALPHA": "0.5", "THR_HIST_MIN": "1",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.838,0.853", "KLINE_FROM": "2020"},
    ),
    "mem5": dict(
        slug="byh850515/btcusdt-h5-mem90-control",
        title="BTCUSDT H5 Mem90 Control",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "5", "WIN_DAYS": "90", "MEM_N": "0",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.818,0.838", "KLINE_FROM": "2020"},
    ),
    "mem5x": dict(
        slug="byh850515/btcusdt-h5-mem90-20k",
        title="BTCUSDT H5 Mem90 +20k",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "5", "WIN_DAYS": "90", "MEM_N": "20000",
             "MEM_W": "1.0", "MEM_PER_MONTH": "2000",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.818,0.838", "KLINE_FROM": "2020"},
    ),
    "mem15": dict(
        slug="byh850515/btcusdt-h15-mem90-control",
        title="BTCUSDT H15 Mem90 Control",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "WIN_DAYS": "90", "MEM_N": "0",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.838,0.853", "KLINE_FROM": "2020"},
    ),
    "mem15x": dict(
        slug="byh850515/btcusdt-h15-mem90-20k",
        title="BTCUSDT H15 Mem90 +20k",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "WIN_DAYS": "90", "MEM_N": "20000",
             "MEM_W": "1.0", "MEM_PER_MONTH": "2000",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.838,0.853", "KLINE_FROM": "2020"},
    ),
    # ETH h=30 因果口径对齐（2026-11-15）：用户在 BTC h=30 摸底后问「BTC 都这样，ETH 岂不是
    # 更差」。ETH h=30 的旧结论（59.19%、月 std 10.60pp、连续三月 42.8/49.7/44.2 判负）是
    # **前视 top-K + 2 年滚动窗**下的，与 §37 的发现（窗口 2 年→6.7 年能把月 std 砍到 4.28pp）
    # 直接冲突，必须用同口径重测才能下结论。配置与 h30sig 完全一致，只换标的。
    # 赔率按用户 2026-11-18 纠正：h30/h60 在所有平台都 >=0.85（币安 0.85、小平台 0.853），
    # 原 0.808/0.75 是不存在场景，已撤回；按 0.853 重跑 EV 由 -0.028 改为 -0.008（仍判负）。
    "h30eth": dict(
        slug="byh850515/ethusdt-h30-causal-signal",
        title="ETHUSDT H30 Causal Signal",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "ETHUSDT", "HORIZON": "30", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "30",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-11",
             "TPD_LIST": "1,2,4,8", "PRIMARY_TPD": "4",
             "PLACEBO": "1", "PLACEBO_SEEDS": "2",
             "PAYOUTS": "0.853,0.85", "KLINE_FROM": "2020"},
    ),
    # 5m 真 K 线 + 60 分钟（= 12 步，与 1m/h=10 的 10 步同量级的标签重叠）（2026-11-15）
    # 用户指出：E2 的「bar 尺度无关」是拿 1m 特征取每桶最后一个快照，等于没换尺度。
    # 这里用 group_by_dynamic 真聚合成 5m OHLCV，并在 5m 上重算全部特征（b_* 前缀）。
    # 用户明确「不需要保持每天 15 单」→ 主操作点预登记 tpd=4（60 分钟持仓下并发 1/6），
    # 同时报 1/2/8/15 全曲线，不事后挑最优。
    # 注意：5m×2400 天 = 69 万行，独立样本 69万/12 ≈ 5.7 万，是 h=30（12 万）的一半，
    # 样本更紧张，靠信噪比补偿。
    "bar5sig": dict(
        slug="byh850515/btcusdt-5m-bar-60min-signal",
        title="BTCUSDT 5m Bar 60min Signal",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "BAR": "5", "HORIZON": "60",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000",
             "WIN_DAYS": "2400", "STRIDE": "12",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "1,2,4,8,15", "PRIMARY_TPD": "4",
             "PLACEBO": "1", "PLACEBO_SEEDS": "2",
             "PAYOUTS": "0.853,0.85", "KLINE_FROM": "2020"},
    ),
    # 1h 真 K 线 + 预测下一根（= 1 小时）（2026-11-18）：用户问「1h K 预测未来 1 根能否行」。
    # 与基础模型（Chronos 1h AUC 0.498 FAIL）对照，这次用 LGBM + build_bar 的 b_* 原生特征。
    # 1h bar 稀疏：4 年窗只有 ~35k 行 → MIN_TRAIN=20000 / MIN_TEST=400；
    # 每月 ~720 个候选，tpd=4 意味 top 0.56%（分位分母 BARS_PER_DAY=24）。
    "bar60sig": dict(
        slug="byh850515/btcusdt-60m-bar-next-signal",
        title="BTCUSDT 60m Bar Next Signal",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "BAR": "60", "HORIZON": "60",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000",
             "WIN_DAYS": "1460", "STRIDE": "1",
             "MIN_TRAIN": "20000", "MIN_TEST": "400",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "1,2,4,8", "PRIMARY_TPD": "4",
             "PLACEBO": "1", "PLACEBO_SEEDS": "2",
             "PAYOUTS": "0.85,0.853", "KLINE_FROM": "2020"},
    ),
    # HOURFILT 变体（2026-11-18 审计复核补登记）：原实验只靠手动 kk run 推送，
    # launcher 里没有对应项目，复现链路断裂。白名单只用训练窗 thr 段定、不看 test。
    # PAYOUTS 按用户纠正统一为 0.85/0.853（原 kernel 的 0.8 档不存在）。
    # 注意：2026-11 样本外未通过（见 EXPERIMENTS.md §4），不可直接上线。
    "bar60hf": dict(
        slug="byh850515/audit-bar60-hf-full",
        title="audit-bar60-hf-full",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "BAR": "60", "HORIZON": "60",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000",
             "WIN_DAYS": "1460", "STRIDE": "1",
             "MIN_TRAIN": "20000", "MIN_TEST": "400",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "1,2,4,8", "PRIMARY_TPD": "4",
             "PLACEBO": "1", "PLACEBO_SEEDS": "2",
             "HOURFILT": "1", "PAYOUTS": "0.85,0.853", "KLINE_FROM": "2020"},
    ),
    # h=30 因果口径摸底（2026-11-15）：仓库里 h=30 只有前视 top-K 的 55.20%（月 min 43.7%、
    # EV@0.853 仅 +2.3%），与 h=10 的因果 63.32% 不同口径、不可比。先把 h10_signal 管线
    # 参数化到 h=30 拿同口径数字。判据预登记：因果口径 ≥58% 才进特征 A/B；56~58% 只当分散
    # 配置；<56% 直接放弃 h=30（h=30 要打平 h=10 的 +14% EV 需 61.5% 胜率）。
    # 关键调整：训练窗拉到 6.7 年（h=30 独立样本 = 3.6M/30 ≈ 12 万；历史 h=30 用 2 年滚动窗
    # 只有 3.5 万）、stride=30 抽样（与全量等价，§35）、placebo 一档（§35.3 换 horizon 准入）。
    # 成本 ~15 分钟；bar 尺度仍用 1m（E2 已否），订单簿腿不参与（信息寿命 3~5 分钟）。
    "h30sig": dict(
        slug="byh850515/btcusdt-h30-causal-signal",
        title="BTCUSDT H30 Causal Signal",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "30", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "30",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "1,2,4,8", "PRIMARY_TPD": "4",
             "PLACEBO": "1", "PLACEBO_SEEDS": "2",
             "PAYOUTS": "0.853,0.85", "KLINE_FROM": "2020"},
    ),
    # h=15 同口径摸底（2026-11-15，用户问「30 不行，15 呢」）：h=10 因果 63.32%@19.9 单/天
    # 已定案，h=30 只有 58% 左右，赔率 0.853 也救不回来。h=15 是两者中点，历史只有
    # kline_long 的前视 top-K 数字（57.21%@0.838），从未跑过因果固定阈值。
    # 变量只换 HORIZON，其余与 h10sig 完全一致（WIN_DAYS=1460/es0.05/thr0.10/TPD_LIST 同一套），
    # 这样 tpd 相同 → 单/天相同（阈值分母都是 1440 个 1m 位置），胜率可直接和 h=10 的
    # 63.32%@19.9 单/天 对撞，回答「同胜率同单量」的赔率之争。
    # 预登记判据（先算再跑，禁止事后挑点）：
    #   打平 h=10 需 0.838p-(1-p) = 0.1575 → p ≥ 62.97%；仅保正 EV 需 p > 54.42%。
    #   ≥60% 视为「多一条独立曲线」，<58% 直接放弃 h=15（不值得占一个账号）。
    # stride=15 抽样（与全量等价，§35），placebo 一档做换 horizon 的泄漏准入（§35.3）。
    "h15sig": dict(
        slug="byh850515/btcusdt-h15-causal-signal",
        title="BTCUSDT H15 Causal Signal",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "STRIDE": "15",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PLACEBO": "1", "PLACEBO_SEEDS": "2",
             "PAYOUTS": "0.838,0.853", "KLINE_FROM": "2020"},
    ),
    # h=15 优化第一刀：训练窗 4 年 → 6.7 年（与 h=30 的唯一差别就是这一条）。
    # 依据不是猜的：§37 在 h=30 上实测「2 年 → 6.7 年」把月 std 从 10.6pp 砍到 4.28pp、
    # 月 min 从 43.7% 抬到 50.56%，而 h=15 摸底（h15sig）恰恰是月 std 9.80pp / 月 min 47.50%
    # / 滚动100单 min 33.0% / 破50%窗 17.1% —— 稳定性明显比 h=10 差一个档，正是窗短的典型症状。
    # h=15 独立样本 4 年 ≈ 14 万 → 6.7 年 ≈ 23.5 万，代价只是训练行数变多（stride 抽样后仍轻）。
    "h15sigB": dict(
        slug="byh850515/btcusdt-h15-causal-b",
        title="BTCUSDT H15 Causal B",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "15",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PLACEBO": "0", "PAYOUTS": "0.838,0.853", "KLINE_FROM": "2020"},
    ),
    # h=15 低单量细分（2026-11-15，用户看 h15sigB 觉得 tpd 3~5「也还凑合」）。
    # 背景：tpd=5 实测 5.1 单/天 61.22% / EV +0.125 / 月 min 50.00% / 破50%月 0/10 ——
    # 是 h=15 里唯一「月 min 最高 + 零破线月 + 单笔 EV 仍 60%+」的档，用户直觉不是错的。
    # 但 3/4 档从未跑过（原网格是 2,5,8,15,30），补跑属于**事后加密网格**，因此把规则
    # 先写死，禁止挑最大值：
    #   判据 = 3~5 区间内每档都要同时满足 胜率 ≥60.5% 且 月 min ≥50% 且 破50%月 0/10，
    #   全部满足→取区间中点 tpd=4 记录为 h=15 操作点；任一档不满足→该档不算数，只报曲线。
    # 注意滚动100单口径：窗口长度 = 100/单量 天。tpd=5 是 20 天/窗（月级），h=10 的
    # 19.9 单/天只有 5 天/窗（周级）——两边的「滚动100单 min」不可直接比大小。
    "h15sigC": dict(
        slug="byh850515/btcusdt-h15-causal-c",
        title="BTCUSDT H15 Causal C",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "15", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "15",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "3,4,5,6", "PRIMARY_TPD": "4",
             "PLACEBO": "0", "PAYOUTS": "0.838,0.853", "KLINE_FROM": "2020"},
    ),
    # h=5 因果口径摸底（2026-11-15，用户要继续下探到 h=5）。仓库里 h=5 只有两条旧记录：
    #   §h3宽表 1472「h=5 59.18% vs 赔率 0.818」—— 盘口宽表、前视 top-K 口径，不可执行；
    #   §40「5m 真 K 线 + 60 分钟」—— 那是 BAR=5 改 bar 尺度，不是 h=5。
    # 所以 h=5 的 K 线腿 + 因果固定阈值**从未跑过**。赔率 0.818 → 平衡线 55.00%。
    # 预登记判据：打平 h=10 的 EV +0.158 需 p = 1.158/1.818 = **63.70%**（赔率更低，门槛反而更高）；
    #   仅保正 EV 需 p > 55.00%；<58% 直接放弃，58~60% 只当分散腿，≥60% 才谈主力。
    # 训练窗按 h=10 的验证结果取 1460（h=10 上 730 是负的、2400 在 h=30/h=15 才好）；
    # 同时推一个 2400 的对照（h5sigB），因为「长窗更好」在 h=15/h=30 上是真实翻转的变量。
    # STRIDE=5（=horizon，§35 已证等价、只抽 train/es），placebo 一档做换 horizon 准入（§35.3）。
    "h5sig": dict(
        slug="byh850515/btcusdt-h5-causal-signal",
        title="BTCUSDT H5 Causal Signal",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "5", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "STRIDE": "5",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PLACEBO": "1", "PLACEBO_SEEDS": "2",
             "PAYOUTS": "0.818,0.838", "KLINE_FROM": "2020"},
    ),
    "h5sigB": dict(
        slug="byh850515/btcusdt-h5-causal-b",
        title="BTCUSDT H5 Causal B",
        entry="morph.h10_signal",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "5", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "5",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PLACEBO": "0", "PAYOUTS": "0.818,0.838", "KLINE_FROM": "2020"},
    ),
    # 形态端到端（2026-11-15，用户判定）：形态应由模型自己学，不该先给「窗口几根/怎么归一化」
    # 的定义；同时手工价格衍生特征可以砍掉。独立文件 `morph/shape_net.py`，**不动现役代码**。
    #   - 输入只有 7 个无量纲通道（ret1/实体/上影/下影/振幅/对数成交量/主动买占比），
    #     没有动量、均线、布林、RSI、区间位置 —— 这些原本就是价格序列的重新组合，交给卷积自己学；
    #   - 时间伸缩由「多尺度卷积核 4/8/16/32/64 + 时间轴 max/avg 双池化」表达（不走 DTW，太慢）；
    #   - 纪律与 h10_signal 完全一致：逐月 WF、阈值只在 thr 段定、段末 purge HORIZON、可开 placebo。
    # GPU：用户授权（Kaggle 每周 30h 未用），本项目按策略写 gpu=True。
    # 首跑刻意压小（WIN=240/6 epoch/2 seed/stride=10/MAX_TRAIN=40 万）以便 15 分钟内出结论。
    # 判据先写死：主操作点 tpd=8 胜率 ≥63.32%（现役 LGBM）才算"纯形态能替代手工特征"；
    #   <58%（约 AUC<0.533）判死，不扩 seed/不扩窗。
    "shapenet": dict(
        slug="byh850515/btcusdt-shape-net",
        title="BTCUSDT Shape Net (end-to-end)",
        entry="morph.shape_net",
        enable_internet=True,
        gpu=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN": "240", "EPOCHS": "6",
             "BATCH": "1024", "MAX_TRAIN": "400000", "LR": "0.003",
             "SEEDS": "42,43", "WIN_DAYS": "1460", "STRIDE": "10",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.80,0.828", "KLINE_FROM": "2020"},
    ),
    # 端到端形态 v2（2026-11-22）：修复 v1 三处缺陷（因果 padding / 尾部胜率早停 / GPU 扩样本），
    # 新 slug 不覆盖 shapenet。判据已写死在 shape_net_v2.py：tpd8 >=63.32% 替代, <58% 判死。
    "shapenetv2": dict(
        slug="byh850515/btcusdt-shape-net-v2-smoke",
        title="BTCUSDT Shape Net V2 Smoke",
        entry="morph.shape_net_v2",
        enable_internet=True,
        gpu=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN": "240", "EPOCHS": "8",
             "BATCH": "512", "MAX_TRAIN": "1500000", "LR": "0.0005", "WD": "0.0001",
             "SEEDS": "42,43,44", "WIN_DAYS": "1460", "STRIDE": "2",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.80,0.828", "KLINE_FROM": "2020"},
    ),
    # bar 尺度隔离（2026-11-15）：外部 notebook h=10 报 58.3%，用的是 5m bar；我们全部
    # 历史实验都是 1m bar（h=10 = 预测 10 步、标签重叠 10 根）。同一份 K 线数据只换
    # bar 尺度（1/5/10m），阈值纪律不变，看 4.6pp 的差距有多少来自这一条。
    "h3bar": dict(
        slug="byh850515/btcusdt-h3-bartf",
        title="BTCUSDT H3 Bar Timeframe",
        entry="morph.h3_bartf",
        enable_internet=True,
        dataset_sources=[],
        env={"FEATS": "k", "BARS": "1,5,10", "HORIZON_MIN": "10",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "KLINE_FROM": "2020",
             "TPD_LIST": "120,60,30,15,10,5,2"},
    ),
    # 跨域接入两腿基线：口径照抄 twolegs，只把订单簿腿换成 ob / ob+cross 做对照
    "h3fuse": dict(
        slug="byh850515/btcusdt-h3-fuse-cross",
        title="BTCUSDT H3 Fuse Cross",
        entry="morph.h3_fuse_cross",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "KLINE_SRC": "um", "WITH_BASIS": "0",
             "VARIANTS": "ob,ob+cross", "HORIZON": "3", "TARGET_TPD": "15",
             "ROUNDS": "2000", "SEEDS": "42,43,44,45,46", "EXP": "F"},
    ),
    # 诊断：同进程内并排跑两种切分口径（time/row）× ob / ob+cross，FUSE=0 只比订单簿腿
    "h3ab": dict(
        slug="byh850515/btcusdt-h3-fuse-cross",
        title="BTCUSDT H3 Fuse Cross",
        entry="morph.h3_fuse_cross",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "KLINE_SRC": "um", "WITH_BASIS": "0",
             "VARIANTS": "ob,ob+cross", "SPLITS": "time,row", "FUSE": "0",
             "HORIZON": "3", "TARGET_TPD": "15", "ROUNDS": "2000",
             "KLINE_FROM": "2025", "SEEDS": "42,43,44,45,46", "EXP": "A",
             "OUT": "/kaggle/working/h3_ab_pred.parquet"},
    ),
    # 亚分钟盘口动态（S*）：从原始 orderbook 事件流提取"分钟内过程"，补 185 列丢掉的信息
    # key 从 .codebuddy/settings.json 注入，不进仓库
    "obsub": dict(
        slug="byh850515/btcusdt-ob-subminute",
        title="BTCUSDT OB Subminute",
        entry="morph.ob_subminute",
        enable_internet=True,
        dataset_sources=[],
        secrets=["CHD_API_KEY"],
        env={"SYMBOL": "BTCUSDT", "MONTH": "2026-09", "TARGET_TPD": "15",
             "ROUNDS": "2000", "SEEDS": "42,43,44,45,46", "EXP": "S1",
             "KLINE_FROM": "2025", "MAX_HOURS": "0",
             "OUT": "/kaggle/working/ob_subminute.parquet"},
    ),
    # 复核：换一组种子重跑 ob / ob+cross，确认跨域增益不是种子偶然（X* 编号）
    "h3wide2": dict(
        slug="byh850515/btcusdt-h3-wide",
        title="BTCUSDT H3 Wide",
        entry="morph.h3_wide",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "FEATS": "ob,ob+cross", "HORIZON": "3",
             "TARGET_TPD": "15", "ROUNDS": "2000", "EXP": "X",
             "SEEDS": "142,143,144,145,146"},
    ),
    # G*：二阶段下单过滤（不动模型/特征，只改下单口径）；val 定阈值、test 配对 bootstrap
    # smoke：--set OB_MONTHS=2026-09 --set KLINE_FROM=2026 --set SEEDS=42 --set ROUNDS=50
    #        --set BOOT=50 --set PLACEBO=20 --set SPLITS=time --set EXP=G0
    "h3gate": dict(
        slug="byh850515/btcusdt-h3-gate",
        title="BTCUSDT H3 Gate",
        entry="morph.h3_gate",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "KLINE_SRC": "um", "WITH_BASIS": "0",
             "KLINE_FROM": "2025", "SPLITS": "time,row",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "TARGET_TPD": "15",
             "BOOT": "1000", "PLACEBO": "200", "MIN_COV": "0.34", "EXP": "G1",
             "OUT": "/kaggle/working/h3_gate_pred.parquet"},
    ),
    # ETH 数据集 schema 探针（只读挂载数据，不训练）
    "ethprobe": dict(
        slug="byh850515/ethusdt-schema-probe",
        title="ETHUSDT Schema Probe",
        entry="morph.eth_probe",
        enable_internet=True,
        dataset_sources=["byh850515/ethusdt-merged-features"],
        env={},
    ),
    # ETH vol8 纯盘口数据生产（185 列，与 ob_BTCUSDT.parquet 同构）；7h 长任务
    # smoke：--set MODE=smoke --set MAX_DAYS=2（只验证 band + L1(vol8) 管线）
    "ethbuild": dict(
        slug="byh850515/ethusdt-vol8-ob-build",
        title="ETHUSDT Vol8 OB Build",
        entry="morph.eth_build",
        enable_internet=True,
        dataset_sources=[],
        secrets=["CHD_API_KEY"],
        env={"MODE": "build", "OB_SYMBOL": "ETHUSDT",
             "START": "2025-07-01", "END": "2026-10-20", "MAX_DAYS": "0"},
    ),
    # E*：ETH 用现役 h=3 基线同逻辑评估；挂载 ethbuild 的 output（等 build 完成后再推）
    "h3eth": dict(
        slug="byh850515/ethusdt-h3-baseline",
        title="ETHUSDT H3 Baseline",
        entry="morph.h3_eth",
        enable_internet=True,
        dataset_sources=[],
        kernel_sources=["byh850515/ethusdt-vol8-ob-build"],
        env={"SYMBOL": "ETHUSDT", "KLINE_SRC": "um", "WITH_BASIS": "0",
             "KLINE_FROM": "2025", "SPLITS": "time,row",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "TARGET_TPD": "15",
             "EXP": "E1", "OUT": "/kaggle/working/h3_eth_pred.parquet"},
    ),
    # W1：walk-forward 逐月重训（实盘口径）；回答固定划分那 6.7pp 差距里
    # 有多少是「模型陈旧」、多少是「时段差异」
    "wfeval": dict(
        slug="byh850515/btcusdt-h3-walkforward",
        title="BTCUSDT H3 Walk Forward",
        entry="morph.wf_eval",
        enable_internet=True,
        dataset_sources=[],
        env={"SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "KLINE_FROM": "2025",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10", "ES_FRAC": "0.2",
             "OUT": "/kaggle/working/wf_monthly.csv"},
    ),
    # 同一逻辑的 5 seed 版（原 slug 推 v2 时报 409，换 slug 建新 kernel）
    "wfeval5": dict(
        slug="byh850515/btcusdt-h3-walkforward-5seed",
        title="BTCUSDT H3 Walk Forward 5seed",
        entry="morph.wf_eval",
        enable_internet=True,
        dataset_sources=[],
        env={"SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "KLINE_FROM": "2025",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10", "ES_FRAC": "0.2",
             "OUT": "/kaggle/working/wf_monthly.csv"},
    ),
    # W1 复跑：只加 ROLL_OUT=1，把逐日滚动胜率序列打进日志（不落 parquet、不下载产物）。
    # SEEDS=42 与 wf_eval.log 的原始 W1 保持一致，用于画覆盖 2026-01~10 的完整滚动曲线。
    "wfevalroll": dict(
        slug="byh850515/btcusdt-h3-walkforward-rolling",
        title="BTCUSDT H3 Walk Forward Rolling",
        entry="morph.wf_eval",
        enable_internet=True,
        dataset_sources=[],
        env={"SEEDS": "42", "ROUNDS": "2000", "KLINE_FROM": "2025",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10", "ES_FRAC": "0.2",
             "ROLL_OUT": "1", "OUT": "/kaggle/working/wf_monthly_roll.csv"},
    ),
    # W2：长 horizon 的实盘口径（h=15/30/60，盘口 184 列原样，只改标签）。
    # 目的：在换特征源之前，先确认「盘口在长 horizon 是否彻底没戏」
    "wf15": dict(
        slug="byh850515/btcusdt-wf-h15", title="BTCUSDT WF H15", entry="morph.wf_eval",
        enable_internet=True, dataset_sources=[],
        env={"HORIZON": "15", "SEEDS": "42", "ROUNDS": "2000", "KLINE_FROM": "2025",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10", "ES_FRAC": "0.2"},
    ),
    "wf30": dict(
        slug="byh850515/btcusdt-wf-h30", title="BTCUSDT WF H30", entry="morph.wf_eval",
        enable_internet=True, dataset_sources=[],
        env={"HORIZON": "30", "SEEDS": "42", "ROUNDS": "2000", "KLINE_FROM": "2025",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10", "ES_FRAC": "0.2"},
    ),
    "wf60": dict(
        slug="byh850515/btcusdt-wf-h60", title="BTCUSDT WF H60", entry="morph.wf_eval",
        enable_internet=True, dataset_sources=[],
        env={"HORIZON": "60", "SEEDS": "42", "ROUNDS": "2000", "KLINE_FROM": "2025",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10", "ES_FRAC": "0.2"},
    ),
    # L1：长周期（15/30/60）K 线特征 + walk-forward。长周期不用盘口（W2 已判死）。
    # 特征：多尺度动量/均线/波动结构/量价/位置/效率比/季节性/基差，约 55 列
    "klinelong": dict(
        slug="byh850515/btcusdt-kline-long-h15",
        title="BTCUSDT Kline Long H15",
        entry="morph.kline_long",
        enable_internet=True,
        dataset_sources=[],
        env={"HORIZON": "15", "SEEDS": "42", "ROUNDS": "2000", "KLINE_FROM": "2020",
             "WIN_DAYS": "730", "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "OUT": "/kaggle/working/kline_long_h15.csv"},
    ),
    # L1b：同一套长周期特征，5 seed（平滑概率）+ h=30（趋势更持久？）
    "klinelong5": dict(
        slug="byh850515/btcusdt-kline-long-h15-5seed",
        title="BTCUSDT Kline Long H15 5seed",
        entry="morph.kline_long",
        enable_internet=True,
        dataset_sources=[],
        env={"HORIZON": "15", "SEEDS": "42,43,44,45,46", "ROUNDS": "2000",
             "KLINE_FROM": "2020", "WIN_DAYS": "730",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "OUT": "/kaggle/working/kline_long_h15_5s.csv"},
    ),
    "klinelong30": dict(
        slug="byh850515/btcusdt-kline-long-h30",
        title="BTCUSDT Kline Long H30",
        entry="morph.kline_long",
        enable_internet=True,
        dataset_sources=[],
        env={"HORIZON": "30", "SEEDS": "42", "ROUNDS": "2000",
             "KLINE_FROM": "2020", "WIN_DAYS": "730",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "OUT": "/kaggle/working/kline_long_h30.csv"},
    ),
    "klinelong30s": dict(
        slug="byh850515/btcusdt-kline-long-h30-5seed",
        title="BTCUSDT Kline Long H30 5seed",
        entry="morph.kline_long",
        enable_internet=True,
        dataset_sources=[],
        env={"HORIZON": "30", "SEEDS": "42,43,44,45,46", "ROUNDS": "2000",
             "KLINE_FROM": "2020", "WIN_DAYS": "730",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "OUT": "/kaggle/working/kline_long_h30_5s.csv"},
    ),
    # 赔率驱动的两个补测（2026-11-12）：小所 10m 0.828（平衡 54.71%）、ETH 30m 0.853（平衡 53.97%）。
    # 这两档此前只有 3 窗均值 / 完全未测，需用同一套 10 个月 walk-forward + 5 seed 口径确认。
    "klinelong10s": dict(
        slug="byh850515/btcusdt-kline-long-h10-5seed",
        title="BTCUSDT Kline Long H10 5seed",
        entry="morph.kline_long",
        enable_internet=True,
        dataset_sources=[],
        env={"HORIZON": "10", "SEEDS": "42,43,44,45,46", "ROUNDS": "2000",
             "KLINE_FROM": "2020", "WIN_DAYS": "730",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "OUT": "/kaggle/working/kline_long_h10_5s.csv"},
    ),
    "klinelong_eth30s": dict(
        slug="byh850515/ethusdt-kline-long-h30-5seed",
        title="ETHUSDT Kline Long H30 5seed",
        entry="morph.kline_long",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "ETHUSDT", "HORIZON": "30", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "KLINE_FROM": "2020", "WIN_DAYS": "730",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "OUT": "/kaggle/working/kline_long_eth_h30_5s.csv"},
    ),
    # L2：h15 / h30 / 融合三配置，按实盘验收判据（总体≥63/65、滚动100期≥50、月度≥50）
    "klinefuse": dict(
        slug="byh850515/btcusdt-kline-fuse-h15-h30",
        title="BTCUSDT Kline Fuse H15 H30",
        entry="morph.kline_fuse",
        enable_internet=True,
        dataset_sources=[],
        env={"SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "KLINE_FROM": "2020",
             "WIN_DAYS": "730", "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TOPN": "15", "OUT": "/kaggle/working/kline_fuse.csv"},
    ),
    # 与 klinefuse 完全同代码，备用 slug。2026-11-10 实测：同一 kernel 推新版本
    # 必须等上一版本完全收尾（含 nbconvert），否则新版本会一直 QUEUED 僵尸化；
    # 这不是账号配额或单 kernel 次数限制，换 slug / 等收尾后重推即可启动。
    "klinefuse2": dict(
        slug="byh850515/btcusdt-kline-fuse-diag",
        title="BTCUSDT Kline Fuse Diag",
        entry="morph.kline_fuse",
        enable_internet=True,
        dataset_sources=[],
        env={"SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "KLINE_FROM": "2020",
             "WIN_DAYS": "730", "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TOPN": "15", "OUT": "/kaggle/working/kline_fuse.csv"},
    ),
    # 离线回放（不训练）：挂载 klinefuse2 的全历史 OOS 分数，测试因果滚动分位归一化
    # 能否在总单量不变下把单量分散到更多天、改善滚动100单与连亏。
    "klinenorm": dict(
        slug="byh850515/btcusdt-kline-norm-eval",
        title="BTCUSDT Kline Norm Eval",
        entry="morph.kline_norm_eval",
        enable_internet=True,
        dataset_sources=[],
        kernel_sources=["byh850515/btcusdt-kline-fuse-diag"],
        env={"SCORES_NAME": "kline_fuse_hist_scores.parquet",
             "TPD": "15", "ROLL_N": "100", "W_LIST": "0,7,30,90,365"},
    ),
    # 统计形态特征逐项验证（用户 2026-11-11）：因果性 / 跨段IC / FDR / 档差 / 负控。
    # 数据源 vision-base 2020+ 全量 1m（含现货+合约四列主动买卖量），不下载大产物，
    # 只输出小 csv + 日志。h=15 对应形态腿，h=3 对应产品周期。
    "statfeat15": dict(
        slug="byh850515/btcusdt-statfeat-validate-h15",
        title="BTCUSDT Statfeat Validate H15",
        entry="morph.statfeat.validate",
        enable_internet=True,
        dataset_sources=[],
        env={"KLINE_FROM": "2020",
             "STATFEAT_ARGS": "--horizon 15 --step 5 --out /kaggle/working/statfeat_h15.csv"},
    ),
    "statfeat3": dict(
        slug="byh850515/btcusdt-statfeat-validate-h3",
        title="BTCUSDT Statfeat Validate H3",
        entry="morph.statfeat.validate",
        enable_internet=True,
        dataset_sources=[],
        env={"KLINE_FROM": "2020",
             "STATFEAT_ARGS": "--horizon 3 --step 5 --out /kaggle/working/statfeat_h3.csv"},
    ),
    # 统计特征**画像归档**（不淘汰）：8 个 horizon(3m~1w) × 3 段 × 双标的，
    # 长 horizon 用非重叠抽样避免标签重叠伪相关，输出结构化档案 csv。
    "statprof_btc": dict(
        slug="byh850515/btcusdt-statfeat-profile",
        title="BTCUSDT Statfeat Profile",
        entry="morph.statfeat.profile",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "KLINE_FROM": "2020",
             "STATPROF_ARGS": "--step 5 --out /kaggle/working/profile_btc.csv"},
    ),
    "statprof_eth": dict(
        slug="byh850515/ethusdt-statfeat-profile",
        title="ETHUSDT Statfeat Profile",
        entry="morph.statfeat.profile",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "ETHUSDT", "KLINE_FROM": "2020",
             "STATPROF_ARGS": "--step 5 --out /kaggle/working/profile_eth.csv"},
    ),
    # **无假设**条件分桶扫描（hypothesis generator）：16 个因果条件维度 × h=3/15/60，
    # 与 features.py 的区别是「不写公式、只枚举条件」，用来发现我们没想到的规律。
    # 口径：非重叠抽样(step=h) + BH-FDR + 3 段同号 + 强制报假阳性预期。
    # 只输出小 csv + 日志，不落大数据产物。显著数 ≤ 假阳性预期即判该 horizon 无规律。
    "statscan_btc": dict(
        slug="byh850515/btcusdt-statfeat-scan",
        title="BTCUSDT Statfeat Scan",
        entry="morph.statfeat.scan",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "KLINE_FROM": "2020",
             "SCAN_OUT": "/kaggle/working/scan_btc.csv"},
    ),
    "statscan_eth": dict(
        slug="byh850515/ethusdt-statfeat-scan",
        title="ETHUSDT Statfeat Scan",
        entry="morph.statfeat.scan",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "ETHUSDT", "KLINE_FROM": "2020",
             "SCAN_OUT": "/kaggle/working/scan_eth.csv"},
    ),
    # 统计**知识库**（不设交易准入门）：6 个目标（收益/绝对收益/波幅/回撤/量能/资金流）
    # × 5 个 horizon（3m~1d）× 16 个条件维度，全量归档成可检索长表。
    # 与 scan 的区别：scan 只问「涨跌概率」，本项把「什么时候波动大/量大/回撤深」也归档，
    # 结论对二元合约无用也保留（用户 2026-11-11 明确口径）。
    "statlib_btc": dict(
        slug="byh850515/btcusdt-statfeat-library",
        title="BTCUSDT Statfeat Library",
        entry="morph.statfeat.library",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "KLINE_FROM": "2020",
             "LIB_OUT": "/kaggle/working/library_btc.csv"},
    ),
    "statlib_eth": dict(
        slug="byh850515/ethusdt-statfeat-library",
        title="ETHUSDT Statfeat Library",
        entry="morph.statfeat.library",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "ETHUSDT", "KLINE_FROM": "2020",
             "LIB_OUT": "/kaggle/working/library_eth.csv"},
    ),
    # 扫描发现 × 现役信号的**正交性交叉检验**（零训练成本，不重训模型）：
    # 把 scan.py 找到的条件桶套到 h3_signal 已触发的单上，看是否还有分化；
    # 并按 |p-0.5| 三分位分层，判断条件桶是真的新信息还是置信度的代理。
    # 需要挂 h3gate kernel 的 output（h3_gate_pred.parquet）。
    "statxcheck": dict(
        slug="byh850515/btcusdt-statfeat-xcheck",
        title="BTCUSDT Statfeat Xcheck",
        entry="morph.statfeat.xcheck",
        enable_internet=True,
        dataset_sources=[],
        kernel_sources=["byh850515/btcusdt-h3-gate"],
        env={"KLINE_FROM": "2025",
             "PRED": "/kaggle/input/btcusdt-h3-gate/h3_gate_pred.parquet"},
    ),
    # 仓位分配：固定每天 15 单不变，只比「每单下注多少」（等权 / |q−0.5| / Kelly）。
    # 先出十等分校准曲线，再按预注册判据（夏普≥1.2×、回撤不更深、有效注数≥5）判 GO/STOP。
    # 注意：数据集 byh850515/btcusdt-orderbook-features 已 403 不可挂载（2026-11-13 实测），
    # Release merged-features 也已不存在 → 盘口走 ob-dataset-vol8（375MB，脚本内下载），
    # K 线挂仍可用的 btcusdt-1m-full-2020。
    "weight": dict(
        slug="byh850515/btcusdt-weight-eval",
        title="BTCUSDT Weight Eval",
        entry="orderbook.weight_eval",
        enable_internet=True,
        dataset_sources=["byh850515/btcusdt-1m-full-2020"],
        env={"SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "TPD": "15",
             "MIN_NEFF": "5", "SHARPE_GAIN": "1.2", "BOOT": "2000"},
    ),
    # D0：ETH 为什么比 BTC 差（机制诊断）。同窗口同特征同口径，1 seed；
    # 只把统计打到 stdout + 一个小 json，**不落大数据产物**
    "ethdiag": dict(
        slug="byh850515/eth-vs-btc-h3-diag",
        title="ETH vs BTC H3 Diagnostic",
        entry="morph.eth_diag",
        enable_internet=True,
        dataset_sources=[],
        kernel_sources=["byh850515/ethusdt-vol8-ob-build"],
        env={"SEED": "42", "ROUNDS": "400", "TARGET_TPD": "15",
             "OUT": "/kaggle/working/eth_diag.json"},
    ),
    # 长周期 K 线 walk-forward：**固定阈值触发**（不控单量）vs 强制@40单/天。
    # 2026-11-13 离线发现：ETH 上 val top2% 阈值 → test 30m 62.0%、60m 62.6%；
    # 「强制每天 N 单」会硬塞低置信单、压低胜率。本项在 BTC 2020+ 全量逐月复核：
    # 每月 train730d → val30d 定 |score| 分位阈值 → test 该月逐 bar 触发。
    # 基础 K 尺度与 horizon 匹配：30m 用 1m/5m、60m 用 1m/5m；特征都在该尺度定义。
    "klinethr": dict(
        # slug 必须与 title 推导出的 clean-url slug 完全一致，否则 kaggle push 返回 409
        slug="byh850515/btcusdt-kline-threshold-wf",
        title="BTCUSDT Kline Threshold WF",
        entry="morph.kline_thr_wf",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "WIN_DAYS": "730", "VAL_DAYS": "30", "SEEDS": "42,43,44",
             "KLINE_FROM": "2020"},
    ),

    # v2/v3：以「提升胜率」为目标的过滤网格实验，34 个月样本。
    # 已实测排除：现货基差(14 特征, AUC 无增量)、顺趋势/高波动过滤(系统性有害)、
    # 信号持续性 p3(无差异)、跨品种 ETH(AUC +0.001 但胜率不稳定)。
    # 当前进行中：LABEL=tb 对称三重障碍标签（先触及 ±kσ 者定标签），治「h 后方向」
    # 标签噪声大的病根；FSETS=base 因 xasset 已证伪，省一半算力。
    # 要复现 v2/v3 的方向标签结果，用 --set LABEL=dir --set FSETS=base,xasset。
    "klinethr2": dict(
        # slug 必须与 title 推导出的 clean-url slug 完全一致，否则 kaggle push 返回 409
        slug="byh850515/btcusdt-kline-threshold-wf-2",
        title="BTCUSDT Kline Threshold WF 2",
        entry="morph.kline_thr_wf2",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "START_MONTH": "2024-01", "END_MONTH": "2026-10",
             "WIN_DAYS": "730", "VAL_DAYS": "30", "SEEDS": "42,43,44",
             "KLINE_FROM": "2020", "AUX_SYMBOL": "ETHUSDT",
             "LABEL": "tb", "TB_K": "1.0", "FSETS": "base"},
    ),
    # 结构点起点的 VP（成交密集/稀疏区）：用户 2026-11-21 口径，回看 150 根取
    # max(high)/min(low) 中离当前更近者作起点，[起点,t] 按绝对 log 价格分箱算 VP。
    # 8 列含位置/状态/状态持续（"维持 vs 突破"）。现役 base 口径一次性验证，预登记见脚本 doc。
    "avp10": dict(
        slug="byh850515/btcusdt-h10-struct-vp-probe",
        title="BTCUSDT H10 Struct VP Probe",
        entry="morph.vp_anchored_probe",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "SEEDS": "42,43,44,45,46",
             "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8", "PAY": "0.80",
             "AV_LOOKBACK": "150", "AV_MIN_SPAN": "30", "AV_TICK": "5.0",
             "AV_CAP": "300.0", "AV_SELFCHECK": "1", "KLINE_FROM": "2020"},
    ),
    # Stoch 结构点形态特征诊断（用户 2026-11-21 notebook 口径）：逐行确认制无重绘，
    # 17 列事件驱动特征。诊断 kernel 只算单特征 AUC + 与 base 相关性，不训练模型。
    "scdiag10": dict(
        slug="byh850515/btcusdt-h10-struct-diag",
        title="BTCUSDT H10 Struct Diag",
        entry="morph.stoch_struct_probe",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "K_PERIOD": "80",
             "START_MONTH": "2026-01", "END_MONTH": "2026-10",
             "SC_SELFCHECK": "1", "KLINE_FROM": "2020"},
    ),
    # Stoch 结构点 → 下一段属性 的预测力诊断（用户 2026-11-21）：在确认点预测
    # 持续时间(log ρ)/振幅(ρ)/下一极值方向(AUC)，对标 §21 MACD 段长 ρ=0.280。
    "sctarget10": dict(
        slug="byh850515/btcusdt-h10-struct-target",
        title="BTCUSDT H10 Struct Target",
        entry="morph.stoch_struct_target_probe",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "K_PERIOD": "80",
             "TEST_START": "2026-01", "SC_SELFCHECK": "1", "KLINE_FROM": "2020"},
    ),
    # Stoch 确认点 → 真反转二元诊断（用户 2026-11-21 修正目标）：超买确认后先下穿20
    # 还是先重回80（真反转 vs 假突破）。非重言式，ptype-only 对照证伪重言。
    "screv10": dict(
        slug="byh850515/btcusdt-h10-struct-reversal",
        title="BTCUSDT H10 Struct Reversal",
        entry="morph.stoch_struct_reversal_probe",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "K_PERIOD": "80", "TEST_START": "2026-01",
             "MAX_WINDOW": "10080", "SC_SELFCHECK": "1", "KLINE_FROM": "2020"},
    ),
}

# 量能 7 列对照（2026-11-16）：与 oos25h10r / reg10 配置完全相同，只切 VOL=1。
# 若有效，说明现役基线一直漏掉了 kl.build 里被 pick() 跳过的 7 个量能特征。
for _vtag, _a, _b, _slug in (("25", "2025-01", "2025-12", "btcusdt-h10-vol25-reg2"),
                             ("26", "2026-01", "2026-10", "btcusdt-h10-vol26-reg2")):
    PROJECTS[f"vol{_vtag}h10"] = dict(
        slug=f"byh850515/{_slug}",
        title=f"BTCUSDT H10 Vol{_vtag} Reg2",
        entry="morph.mem_replay",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "BTCUSDT", "HORIZON": "10", "WIN_DAYS": "90", "MEM_MODE": "off",
             "LGB_REG": "reg2", "VOL": "1",
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
             "START_MONTH": _a, "END_MONTH": _b,
             "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
             "PAYOUTS": "0.80,0.828", "KLINE_FROM": "2020"},
    )

# 超参样本外确认（2026-11-16）：reg2 是在 2026-01~10 上选出来的，必须换一段数据复核。
# 2025 全年 base vs reg2 各跑一遍，配置除超参外完全相同。
for _h, _pay in ((5, "0.818,0.838"), (10, "0.80,0.828"), (15, "0.838,0.853")):
    for _tag, _reg in (("b", "base"), ("r", "reg2")):
        PROJECTS[f"oos25h{_h}{_tag}"] = dict(
            slug=f"byh850515/btcusdt-h{_h}-oos25-{_reg}",
            title=f"BTCUSDT H{_h} OOS25 {_reg.capitalize()}",
            entry="morph.mem_replay",
            enable_internet=True,
            dataset_sources=[],
            env={"SYMBOL": "BTCUSDT", "HORIZON": str(_h), "WIN_DAYS": "90",
                 "MEM_MODE": "off", "LGB_REG": _reg,
                 "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "STRIDE": "1",
                 "START_MONTH": "2025-01", "END_MONTH": "2025-12",
                 "TPD_LIST": "2,5,8,15,30", "PRIMARY_TPD": "8",
                 "PAYOUTS": _pay, "KLINE_FROM": "2020"},
        )

# 外部 notebook（事件合约test.ipynb）工作日 H30/H60 v0 复核（2026-11-29）。
# 该 notebook 全程 dow<=5 只在工作日回测，汇总 59.4%@8.17单/工作日(H30 Cd3m)；
# 本内核加逐月明细 / 2026-11 单月 / H30+H60 组合按天单量分布，判断是否值得当"每天几单"运营点。
# 2026-12-01：h15 工作日专模逐 bar 实盘模拟——复用 live_sim/h10_live_sim.py 全部函数，
# 新文件只加"只保留工作日"过滤，口径对齐 §47.12 确认的 63.65%@5.7单。
PROJECTS["h15wdsim"] = dict(
    slug="byh850515/h15-weekday-live-sim",
    title="H15 Weekday Live Sim",
    entry="live_sim.h15_wd_live_sim",
    enable_internet=True,
    dataset_sources=[],
    env={"OFFSET_MIN": "0", "SLOTS": "10", "PERTURB_N": "12"},
)

# 2026-12-01 paper 执行器用的当月模型导出（口径与 h15wdsim v3 逐位一致）：
# kl.build + h10_signal.add_flow 49 列 / 工作日 / 2400 天窗 / 5 seeds / 全局阈值 tpd=6。
# 产物 meta.json + models/m{0..4}.txt 落 /kaggle/working/h15wd_paper_models，
# 下载后发布为 Kaggle Dataset（byh850515/h15wd-paper-models），paper_runner 启动时拉取。
# 每月 1 日重跑一次并 dataset version +1；paper_runner 对过 valid_until_ms 的模型拒绝开单。
PROJECTS["h15wdexp"] = dict(
    slug="byh850515/h15-weekday-model-export",
    title="H15 Weekday Model Export",
    entry="live_sim.h15_wd_export",
    enable_internet=True,
    dataset_sources=[],
    env={},
)

# 2026-12-01：serv00 纯 Python 移植的上线前校验（bt_web/parity_check.py）——
# REST 抓 5 天 BTCUSDT 1m，polars 口径 kl.build+add_flow vs bt_web.featport 逐位对比，
# lightgbm Booster.predict vs bt_web.lgb_txt 明文解析器对比，全对输出 PARITY_OK。
PROJECTS["webparity"] = dict(
    slug="byh850515/btweb-parity-check",
    title="Btweb Parity Check",
    entry="bt_web.parity_check",
    enable_internet=True,
    dataset_sources=[],
    env={},
)

# 2026-12-03：多模型 K 线 parity 校验（MODEL/CT_FROM 可选 env）。
# bootstrap 同时 clone bt-web + bn_bt 到 /tmp/bt-web 和 /tmp/bn_bt（parity_check.py 默认路径）。
PROJECTS["klparity"] = dict(
    slug="byh850515/kl-parity-multi-model-v1",
    title="KL Parity Multi-Model v1",
    entry="bt_web.parity_check",
    enable_internet=True,
    dataset_sources=[],
    repos="bt-web,bn_bt",
    env={"MODEL": "h15wd", "CT_FROM": "2026-12-01"},
)

# 2026-12-02：订单簿特征 PARITY（bt_web/ob_parity_check.py）——data-2026-11 日包
# band+mid 重放 bt_web.ob_live（Book/l1_row/Roller/build）vs bn_hisdata 参照链
# （build_l1/build_l2/_cross）与 ob-dataset-vol8 发布值逐位对比 + h3ob 端到端 Δp。
# CPU 即可（纯 Python 重放 + polars 参照）。
PROJECTS["obparity"] = dict(
    slug="byh850515/btweb-ob-parity",
    title="Btweb OB Parity",
    entry="bt_web.ob_parity_check",
    enable_internet=True,
    dataset_sources=[],
    env={},
    repos="bn_bt,bt-web,bn_hisdata",
)

# 2026-12-03：10s 盘口快照实验（orderbook/ob10s.py）——事件合约任意时刻开单，
# 验证更密快照 vs 分钟末快照是否有可测增量。mid→mid 标签，3 分钟 block 切分防泄漏。
# 走 R2 原始事件流（CHD_API_KEY），CPU 即可；先 9 月 smoke，再扩 3 月。
PROJECTS["ob10s"] = dict(
    slug="byh850515/btcusdt-ob-10s-v5",
    title="BTCUSDT OB 10s V5",
    entry="orderbook.ob10s",
    enable_internet=True,
    dataset_sources=[],
    secrets=["CHD_API_KEY"],
    env={"MONTH": "2026-09", "STEP_MS": "10000", "HORIZON": "3",
         "SEEDS": "42,43,44,45,46", "TARGET_TPD": "15", "ROUNDS": "600",
         "MAX_HOURS": "6", "SPLIT": "temporal",
         "OUT": "/kaggle/working/ob10s_smoke.parquet"},
    repos="bn_bt,bn_hisdata",
)

# 2026-12-03：标签口径判别（发布版 184 列分钟数据，只换锚/结算价字段）
PROJECTS["oblabel"] = dict(
    slug="byh850515/btcusdt-ob-label-check-v2",
    title="BTCUSDT OB Label Check V2",
    entry="orderbook.ob_label_check",
    enable_internet=True,
    dataset_sources=[],
    env={"MONTH": "2026-09", "SEEDS": "42,43,44,45,46",
         "ROUNDS": "600", "SPLIT": "temporal", "TARGET_TPD": "15"},
)

# 2026-12-01 bt_web 二期格子模型导出（通用导出器 live_sim/export_model.py，参数化）。
# 口径出处：实验总结 §1 / 详录 §47.12 定稿表。
PROJECTS["exp_h10"] = dict(          # 现役基线：63.32%@7.4单/天，1460 天窗全周
    slug="byh850515/btweb-exp-h10",
    title="Btweb Exp H10",
    entry="live_sim.export_model",
    enable_internet=True,
    dataset_sources=[],
    env={"EXPORT_CFG": "h10", "SYMBOL": "BTCUSDT", "HORIZON": "10",
         "WIN_DAYS": "1460", "DAYS_MODE": "all", "TPD": "8", "PAYOUT": "0.82"},
)
PROJECTS["exp_h30"] = dict(          # 精品腿：66.09%@1.0单/天，2400 天窗工作日
    slug="byh850515/btweb-exp-h30",
    title="Btweb Exp H30",
    entry="live_sim.export_model",
    enable_internet=True,
    dataset_sources=[],
    env={"EXPORT_CFG": "h30wd", "SYMBOL": "BTCUSDT", "HORIZON": "30",
         "WIN_DAYS": "2400", "DAYS_MODE": "workday", "TPD": "2", "PAYOUT": "0.853"},
)
PROJECTS["exp_eth15"] = dict(        # 第二标的：62.57%@8.1单/天，2400 天窗全周
    slug="byh850515/btweb-exp-eth15",
    title="Btweb Exp ETH15",
    entry="live_sim.export_model",
    enable_internet=True,
    dataset_sources=[],
    env={"EXPORT_CFG": "eth_h15", "SYMBOL": "ETHUSDT", "HORIZON": "15",
         "WIN_DAYS": "2400", "DAYS_MODE": "all", "TPD": "6", "PAYOUT": "0.838"},
)
PROJECTS["exp_h15we"] = dict(        # 周末补充：64.53%@6.6单/天（未确认档，标注 ⚠️）
    slug="byh850515/btweb-exp-h15we",
    title="Btweb Exp H15 Weekend",
    entry="live_sim.export_model",
    enable_internet=True,
    dataset_sources=[],
    env={"EXPORT_CFG": "h15_we", "SYMBOL": "BTCUSDT", "HORIZON": "15",
         "WIN_DAYS": "2400", "DAYS_MODE": "weekend", "TPD": "6", "PAYOUT": "0.838"},
)

# 2026-11-29：我们自己的 h10 特征 + 1460 天窗 + es/thr 因果框架，唯一改动=分时段阈值。
# 新文件独立实现，**不改 h10_signal.py**。SESSION_MODE=0 基线对照 / 1 分时段。
PROJECTS["h10sess"] = dict(
    slug="byh850515/h10-session-threshold",
    title="H10 Session Threshold",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "1", "HORIZON": "10", "SEEDS": "42,43,44,45,46",
         "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,5,8,15", "PRIMARY_TPD": "8", "PAYOUTS": "0.80,0.828"},
)

# 基线对照：同一新文件、SESSION_MODE=0（全天一个阈值），与 h10sess 分时段版对撞。
# 注意：这是**验证新文件本身的口径保真**，不是重跑现役 h10_signal.py。
PROJECTS["h10sessbase"] = dict(
    slug="byh850515/h10-session-baseline",
    title="H10 Session Baseline",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "HORIZON": "10", "SEEDS": "42,43,44,45,46",
         "ROUNDS": "2000", "WIN_DAYS": "1460", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,5,8,15", "PRIMARY_TPD": "8", "PAYOUTS": "0.80,0.828"},
)

# 工作日专用：只保留 UTC 周一~周五 + 分时段阈值（用户核心目标：工作日也能稳定出单）
PROJECTS["h10sesswd"] = dict(
    slug="byh850515/h10-session-weekday",
    title="H10 Session Weekday",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "1", "WORKDAY_ONLY": "1", "HORIZON": "10",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "1460",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,5,8,15", "PRIMARY_TPD": "8", "PAYOUTS": "0.80,0.828"},
)

# 工作日多周期低单量组合：h15/h30 各跑 tpd=1,2（h10 工作日已有 tpd=2/5），
# 逐单落盘供离线精确对撞组合胜率。窗口与 h10sesswd 完全一致（1460/5%/10%/5seed）。
for _h, _tag in ((15, "h15wd"), (30, "h30wd")):
    PROJECTS[_tag] = dict(
        slug=f"byh850515/{_tag}-session-tpd12",
        title=f"{_tag.upper()} Session TPD12",
        entry="morph.h10_sessionthr",
        enable_internet=True,
        dataset_sources=[],
        env={"SESSION_MODE": "1", "WORKDAY_ONLY": "1", "HORIZON": str(_h),
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "1460",
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-11",
             "TPD_LIST": "1,2", "PRIMARY_TPD": "2",
             "PAYOUTS": ("0.838,0.853" if _h == 15 else "0.853,0.85"),
             "OUT_PREFIX": _tag},
    )

# 2026-11-29 修正：h30 工作日必须用 §37 验证过的 2400 天窗 + STRIDE=30（1460 天窗被 §37 明确否掉），
# SESSION_MODE=0 与 §37 现役口径一致，只加 WORKDAY_ONLY=1。TEST 只在工作日下单。
PROJECTS["h30wd2400"] = dict(
    slug="byh850515/h30-weekday-2400-correct",
    title="H30 Weekday 2400 Correct",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "1", "HORIZON": "30",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "30",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "1,2,4", "PRIMARY_TPD": "2",
         "PAYOUTS": "0.853,0.85", "OUT_PREFIX": "h30wd2400"},
)

# h30 工作日高单量档扫描：tpd=2 已 65.95%@1.4单/天，tpd=4 64.86%@3.6单/天，
# 按单调曲线 tpd=6/8 预计仍在 60%+，实测确认（2400 天窗 + STRIDE=30 不变）。
PROJECTS["h30wdhi"] = dict(
    slug="byh850515/h30-weekday-high-tpd",
    title="H30 Weekday High TPD",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "1", "HORIZON": "30",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "30",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "4,6,8,12", "PRIMARY_TPD": "8",
         "PAYOUTS": "0.853,0.85", "OUT_PREFIX": "h30wdhi"},
)

# 2026-11-29 修正：h15 工作日必须用 §h15sigB 验证过的 2400 天窗 + STRIDE=15
# （之前 h15wd 用 1460 天窗是错的，与 h30 同款错误）。SESSION_MODE=0 + WORKDAY_ONLY=1。
PROJECTS["h15wd2400"] = dict(
    slug="byh850515/h15-weekday-2400-correct",
    title="H15 Weekday 2400 Correct",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "1", "HORIZON": "15",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "15",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,4,6,8", "PRIMARY_TPD": "4",
         "PAYOUTS": "0.838,0.853", "OUT_PREFIX": "h15wd2400"},
)

# h60 工作日：1m bar 密集特征（与 h30 同构），2400 天窗 + STRIDE=60。
# 赔率 0.85/0.853（h60 全平台 >=0.85，用户确认）；若胜率接近 h30 则日收益更优。
PROJECTS["h60wd2400"] = dict(
    slug="byh850515/h60-weekday-2400",
    title="H60 Weekday 2400",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "1", "HORIZON": "60",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "60",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,4,6,8", "PRIMARY_TPD": "4",
         "PAYOUTS": "0.853,0.85", "OUT_PREFIX": "h60wd2400"},
)

# h60 用 2m/3m 真 K 线重采样（BAR>1），检验 1m bar 是否噪声过大。
# 复用现役 to_bar/build_bar（真 OHLCV 聚合），2400 天窗 + STRIDE=HORIZON/BAR。
for _bar, _tag in ((2, "h60b2wd"), (3, "h60b3wd")):
    PROJECTS[_tag] = dict(
        slug=f"byh850515/{_tag}-h60",
        title=f"{_tag.upper()} H60 Bar{_bar} Weekday",
        entry="morph.h10_sessionthr",
        enable_internet=True,
        dataset_sources=[],
        env={"SESSION_MODE": "0", "WORKDAY_ONLY": "1", "HORIZON": "60", "BAR": str(_bar),
             "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400",
             "STRIDE": str(60 // _bar),
             "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-11",
             "TPD_LIST": "2,4,6,8", "PRIMARY_TPD": "4",
             "PAYOUTS": "0.853,0.85", "OUT_PREFIX": _tag},
    )

# h15 专模效应验证：周末专模 + 全周诊断（工作日专模已有 h15wd2400: 61.97%@tpd6）
PROJECTS["h15we"] = dict(
    slug="byh850515/h15-weekend-direct",
    title="H15 Weekend Direct",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WEEKEND_ONLY": "1", "HORIZON": "15",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "15",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-10",
         "TPD_LIST": "2,4,6,8", "PRIMARY_TPD": "6",
         "PAYOUTS": "0.838,0.853", "OUT_PREFIX": "h15we"},
)
PROJECTS["h15alldiag"] = dict(
    slug="byh850515/h15-all-diagnostic",
    title="H15 All Diagnostic",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "0", "HORIZON": "15",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "15",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-10",
         "TPD_LIST": "2,4,6,8", "PRIMARY_TPD": "6",
         "PAYOUTS": "0.838,0.853", "OUT_PREFIX": "h15all"},
)

# 2026-12-01 ETH h10/h30 当前流程重测（h15 已证全周可用 62.57%，工作日专模判负）。
# 两组各全周+工作日，2400 天窗 STRIDE=1 5 seeds；赔率 h10=0.808, h30=0.853。
for _hor, _tpds, _prim in ((10, "5,8", "8"), (30, "2,4,8", "4")):
    for _wd in ("0", "1"):
        _tag = f"ethh{_hor}{'wd' if _wd=='1' else 'all'}"
        PROJECTS[_tag] = dict(
            slug=f"byh850515/{_tag}-stride1",
            title=f"ETH H{_hor} " + ("Weekday" if _wd=="1" else "All") + " Stride1",
            entry="morph.h10_sessionthr",
            enable_internet=True,
            dataset_sources=[],
            env={"SYMBOL":"ETHUSDT","SESSION_MODE":"0","WORKDAY_ONLY":_wd,
                 "HORIZON":str(_hor),"SEEDS":"42,43,44,45,46","ROUNDS":"2000",
                 "WIN_DAYS":"2400","STRIDE":"1","ES_FRAC":"0.05","THR_FRAC":"0.10",
                 "START_MONTH":"2026-01","END_MONTH":"2026-11",
                 "TPD_LIST":_tpds,"PRIMARY_TPD":_prim,
                 "PAYOUTS":("0.808,0.80" if _hor==10 else "0.853,0.85"),
                 "OUT_PREFIX":_tag},
        )

# 2026-11-30 ETH 重测：用当前完整流程（49列+5seed+因果阈值+2400天窗+STRIDE=1）跑 ETH，
# 与 BTC h15 工作日 63.65%@5.7单 对撞。ETH 赔率 0.838（15m）；全周+工作日双口径。
for _tag, _wd in (("ethh15all", "0"), ("ethh15wd", "1")):
    PROJECTS[_tag] = dict(
        slug=f"byh850515/{_tag}-stride1",
        title="ETH H15 " + ("Weekday" if _wd == "1" else "All") + " Stride1",
        entry="morph.h10_sessionthr",
        enable_internet=True,
        dataset_sources=[],
        env={"SYMBOL": "ETHUSDT", "SESSION_MODE": "0", "WORKDAY_ONLY": _wd,
             "HORIZON": "15", "SEEDS": "42,43,44,45,46", "ROUNDS": "2000",
             "WIN_DAYS": "2400", "STRIDE": "1", "ES_FRAC": "0.05", "THR_FRAC": "0.10",
             "START_MONTH": "2026-01", "END_MONTH": "2026-11",
             "TPD_LIST": "4,6", "PRIMARY_TPD": "6",
             "PAYOUTS": "0.838,0.853", "OUT_PREFIX": _tag},
    )

# 2026-11-30 h5 补齐：历史 §43 是全周 STRIDE=5 探索值，需补 STRIDE=1 确认 + 工作日专模。
PROJECTS["h5allS1"] = dict(
    slug="byh850515/h5-all-stride1",
    title="H5 All Stride1",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "0", "HORIZON": "5",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "1",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,5,8,15", "PRIMARY_TPD": "5",
         "PAYOUTS": "0.818,0.808", "OUT_PREFIX": "h5allS1"},
)
PROJECTS["h5wdS1"] = dict(
    slug="byh850515/h5-weekday-stride1",
    title="H5 Weekday Stride1",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "1", "HORIZON": "5",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "1",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,5,8,15", "PRIMARY_TPD": "8",
         "PAYOUTS": "0.818,0.808", "OUT_PREFIX": "h5wdS1"},
)

# 2026-11-30：把当前 h10/h15/h30 的完整流程（49 列 K 线 + flow + LGBM 5 seeds + 1460 天窗
# + es/thr 因果阈值 + STRIDE=1 全量 + tpd 评估）搬到 h3。此前 h3 的 K 线尝试是老 63 列 +
# 60 轮 3 seed + 前视 topK 口径，与当前流程完全不同，用户要求同口径重测。
PROJECTS["h3klineS1"] = dict(
    slug="byh850515/h3-kline-current-pipeline",
    title="H3 Kline Current Pipeline",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "0", "HORIZON": "3",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "1460", "STRIDE": "1",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "5,10,15,30", "PRIMARY_TPD": "15",
         "PAYOUTS": "0.808,0.8", "OUT_PREFIX": "h3kline"},
)

# 上线前确认：h10 工作日专模 STRIDE=1 全量 + 逐单落盘（此前 h10-session-weekday 用 SESSION_MODE=1
# 且无逐单落盘；分时段阈值已判负，此处用 SESSION_MODE=0 与现役同口径）。
# h10 窗口保持 1460（§45.11 拉到 2400 判负），5 seeds，tpd=2/5/8。
PROJECTS["h10wdS1"] = dict(
    slug="byh850515/h10-weekday-stride1",
    title="H10 Weekday Stride1",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "1", "HORIZON": "10",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "1460", "STRIDE": "1",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,5,8", "PRIMARY_TPD": "5",
         "PAYOUTS": "0.82,0.80", "OUT_PREFIX": "h10wdS1"},
)

# 上线前确认：h15 工作日专模 tpd=6 用 STRIDE=1 全量重跑（STRIDE=15 时 61.97%@6.1单/天）。
PROJECTS["h15wdS1"] = dict(
    slug="byh850515/h15-weekday-stride1",
    title="H15 Weekday Stride1",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "1", "HORIZON": "15",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "1",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "4,6", "PRIMARY_TPD": "6",
         "PAYOUTS": "0.838,0.853", "OUT_PREFIX": "h15wdS1"},
)

# 上线前确认：h30 工作日专模 tpd=8 用 STRIDE=1 全量重跑，与 STRIDE=30 的结果对撞。
# §45.2.2 教训：STRIDE=H 聚合胜率近似等价但月度稳定性不等价，必须全量确认。
PROJECTS["h30wdS1"] = dict(
    slug="byh850515/h30-weekday-stride1",
    title="H30 Weekday Stride1",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "1", "HORIZON": "30",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "1",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,4,8", "PRIMARY_TPD": "8",
         "PAYOUTS": "0.853,0.85", "OUT_PREFIX": "h30wdS1"},
)

# 诊断：同一新引擎跑全周 h30，与现役 h30sig 58.79% 对撞，定位差异来自引擎还是时段拆分。
PROJECTS["h30alldiag"] = dict(
    slug="byh850515/h30-all-diagnostic",
    title="H30 All Diagnostic",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WORKDAY_ONLY": "0", "HORIZON": "30",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "30",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-10",
         "TPD_LIST": "1,2,4,8", "PRIMARY_TPD": "4",
         "PAYOUTS": "0.853,0.85", "OUT_PREFIX": "h30all"},
)

# 周末 h30 直测：与 h30wd2400 同配置（2400 天窗 + STRIDE=30），只换 WEEKEND_ONLY=1。
# 目的：核实"h30 周末没 edge"的反推，不用于运营（周末已有 h3 63.24%@123.7单碾压）。
PROJECTS["h30we"] = dict(
    slug="byh850515/h30-weekend-direct",
    title="H30 Weekend Direct",
    entry="morph.h10_sessionthr",
    enable_internet=True,
    dataset_sources=[],
    env={"SESSION_MODE": "0", "WEEKEND_ONLY": "1", "HORIZON": "30",
         "SEEDS": "42,43,44,45,46", "ROUNDS": "2000", "WIN_DAYS": "2400", "STRIDE": "30",
         "ES_FRAC": "0.05", "THR_FRAC": "0.10",
         "START_MONTH": "2026-01", "END_MONTH": "2026-11",
         "TPD_LIST": "2,4,8", "PRIMARY_TPD": "4",
         "PAYOUTS": "0.853,0.85", "OUT_PREFIX": "h30we"},
)

# 2026-11-29：把 notebook 的工作日分时段相对阈值迁到 1m bar 的 H5/H10/H15，
# 目标是在工作日拿到稳定单量（H30/H60 的 15m/5m bar 单量天花板太低）。
PROJECTS["wdshort"] = dict(
    slug="byh850515/weekday-short-h5-h10-h15-session-threshold",
    title="Weekday Short H5 H10 H15 Session Threshold",
    entry="morph.wd_short",
    enable_internet=True,
    dataset_sources=[],
    env={"HORIZONS": "5,10,15", "TOP_PCTS": "1.0,2.0", "SEEDS": "42,101,202",
         "START_MONTH": "2025-07", "END_MONTH": "2026-11", "PAYOUT": "0.85"},
)

PROJECTS["wdv0"] = dict(
    slug="byh850515/weekday-h30-h60-v0-recheck",
    title="Weekday H30 H60 v0 Recheck",
    entry="morph.wd_v0",
    enable_internet=True,
    dataset_sources=[],
    env={"SMOKE": "0", "SYMBOLS": "BTC,ETH", "SEEDS": "42,101,202",
         "START_H30": "2025-07", "START_H60": "2024-01",
         "END_MONTH": "2026-11", "PAYOUT": "0.85"},
)


def stage(project, overrides=None):
    cfg = PROJECTS[project]
    d = tempfile.mkdtemp(prefix=f"kaggle_{project}_")
    # Kaggle script kernel 只上传 code_file 一个文件，旁路文件(entry.txt)不会被传；
    # 因此把入口直接注入 bootstrap 副本首行（环境变量），确保入口随 code_file 一起上传。
    boot = open(BOOTSTRAP, encoding="utf-8").read()
    lines = ["import os as _os", f'_os.environ["KAGGLE_ENTRY"] = {cfg["entry"]!r}',
             f'_os.environ["KAGGLE_REPOS"] = {cfg.get("repos", "bn_bt")!r}']
    env = dict(cfg.get("env", {}))
    env.update(overrides or {})      # --set K=V：临时覆盖，不用改配置就能跑 smoke
    # 密钥只从本地 .codebuddy/settings.json 读（该目录被 .gitignore 忽略），绝不写进仓库
    for k, v in _secrets(cfg.get("secrets", [])).items():
        env[k] = v
    for k, v in env.items():
        lines.append(f"_os.environ[{k!r}] = {v!r}")
    inject = "\n".join(lines) + "\n"
    with open(os.path.join(d, "kaggle_bootstrap.py"), "w", encoding="utf-8") as f:
        f.write(inject + boot)
    meta = {
        "id": cfg["slug"],
        "title": cfg["title"],
        "code_file": "kaggle_bootstrap.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        # GPU 策略（Kaggle工作流设计.md §9.6）：默认 CPU；仅神经网络/时序模型项目
        # 在 PROJECTS 里写 gpu=True 才开，其余（LightGBM/faiss/数据处理）一律 CPU。
        "enable_gpu": bool(cfg.get("gpu", False)),
        "enable_internet": cfg["enable_internet"],
        "dataset_sources": cfg["dataset_sources"],
        "competition_sources": [],
        "kernel_sources": cfg.get("kernel_sources", []),
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return d


def _poll(slug):
    print(f"[poll] {slug}")
    while True:
        out = subprocess.run(["kaggle", "kernels", "status", slug],
                             capture_output=True, text=True).stdout
        line = out.strip().splitlines()[-1] if out.strip() else ""
        print("   ", line)
        low = line.lower()
        if "complete" in low or "error" in low:
            return "error" not in low
        time.sleep(30)


def _decode_logs(raw):
    """kaggle kernels logs 返回 JSON 数组 [{stream_name,time,data},...]，
    也可能带前导逗号或逐行对象，统一解码为纯文本。"""
    import json as _json
    raw = (raw or "").strip()
    if not raw:
        return ""
    for candidate in (raw, raw.lstrip(",")):
        try:
            arr = _json.loads(candidate)
            if isinstance(arr, list):
                return "".join(i.get("data", "") for i in arr)
        except Exception:
            pass
    parts = []
    for line in raw.splitlines():
        line = line.strip().lstrip(",").rstrip(",")
        if not line:
            continue
        try:
            obj = _json.loads(line)
            if isinstance(obj, dict) and "data" in obj:
                parts.append(obj["data"])
        except Exception:
            pass
    return "".join(parts) if parts else raw


def _logs(slug, parse=False):
    # Windows 控制台默认 GBK，kaggle CLI 输出是 UTF-8：不解码会 UnicodeDecodeError；
    # 含 \ufffd 的乱码行还会在 print 时抛 UnicodeEncodeError，所以统一走 errors="replace"
    out = subprocess.run(["kaggle", "kernels", "logs", slug],
                         capture_output=True, encoding="utf-8", errors="replace").stdout
    text = _decode_logs(out or "")
    enc = sys.stdout.encoding or "utf-8"
    sys.stdout.write(text.encode(enc, errors="replace").decode(enc, errors="replace") + "\n")
    if parse:
        print("=== 关键指标 ===")
        for ln in text.splitlines():
            s = ln.strip()
            if not s:
                continue
            if any(k in s for k in ("comb@", "基准", "准确率", "AUC", "ACC",
                                    "选择性", "覆盖率", "best_iteration", "差值", "结论",
                                    "检验", "假阳性", "触发单", "结论", "桶=")):
                print("  ", s)


def run(project, push, wait, logs, parse, overrides=None):
    cfg = PROJECTS[project]
    d = stage(project, overrides)
    print(f"[stage] {d}")
    if push:
        r = subprocess.run(["kaggle", "kernels", "push", "-p", d],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print("[!] kaggle push 失败:")
            print((r.stdout or "").strip())
            print((r.stderr or "").strip())
            raise SystemExit(1)
        print((r.stdout or "").strip())
    if wait:
        ok = _poll(cfg["slug"])
        if not ok:
            print("[!] kernel 运行出错，详见 logs")
    if logs:
        _logs(cfg["slug"], parse=parse)


def main():
    ap = argparse.ArgumentParser(description="Kaggle 项目编排器")
    ap.add_argument("--project", required=True, choices=list(PROJECTS))
    ap.add_argument("--no-push", action="store_true", help="只生成 kernel 目录，不 push")
    ap.add_argument("--no-wait", action="store_true", help="push 后不轮询")
    ap.add_argument("--no-logs", action="store_true", help="不拉 logs")
    ap.add_argument("--parse", action="store_true", help="从 logs 中解析关键指标")
    ap.add_argument("--set", action="append", default=[], metavar="K=V",
                    help="临时覆盖 env（可多次），用于 smoke 而不用改配置")
    a = ap.parse_args()
    overrides = {}
    for kv in a.set:
        if "=" not in kv:
            ap.error(f"--set 需要 K=V，收到 {kv!r}")
        k, v = kv.split("=", 1)
        overrides[k.strip()] = v.strip()
    run(a.project,
        push=not a.no_push,
        wait=not a.no_wait,
        logs=not a.no_logs,
        parse=a.parse,
        overrides=overrides)


if __name__ == "__main__":
    main()
