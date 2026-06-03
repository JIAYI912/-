#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stock_alert.py — 简易 A 股「买入预警」脚本（均线策略 + 波动率 / VaR 风控）

功能概要：
  1. 拉取指定股票过去约 60 个交易日的收盘价（国内数据源，经 AKShare）
  2. 计算 5 日、20 日均线
  3. 基于最近 30 日收益，计算年化波动率与 95% 历史模拟法 VaR
  4. 若均线多头且风险指标在阈值内 → 红色打印买入信号；否则保持观望

推荐标的：沪深 A 股 6 位代码（如 600519 贵州茅台），无需代理、稳定性最好。
美股代码（如 AAPL）可尝试，但国内接口支持有限，学习演示请以 A 股为主。

安装与运行（Mac）：
  cd /Users/luomashifeixiang/Desktop/python
  python3 -m pip install -r requirements.txt
  python3 stock_alert.py              # 默认 600519
  python3 stock_alert.py 600036       # 指定 A 股
"""

from __future__ import annotations

import os
import re
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, TypeVar

import numpy as np
import pandas as pd

try:
    import akshare as ak
except ImportError:
    print("未安装 akshare，请在终端执行：")
    print("  python3 -m pip install akshare pandas numpy")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 可调参数：策略与风控阈值（可按个人风险偏好修改）
# ---------------------------------------------------------------------------
HISTORY_DAYS = 60          # 拉取历史长度（交易日，约数）
RISK_WINDOW = 30           # 波动率 / VaR 使用的最近交易日数
MA_SHORT = 5               # 短期均线
MA_LONG = 20               # 长期均线

# 年化波动率上限（例如 0.40 表示 40%），超过视为风险偏高
MAX_ANNUAL_VOLATILITY = 0.40

# 95% 置信度、1 日持有期历史 VaR 占现价比例上限（例如 0.04 = 4%）
MAX_VAR_95_RATIO = 0.04

DEFAULT_SYMBOL = "600519"  # 贵州茅台

NETWORK_RETRIES = 3
NETWORK_RETRY_BASE_SEC = 1.0

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def normalize_a_share_code(raw: str) -> str:
    """将 sh600519、600519.SS 等统一为 6 位数字代码。"""
    code = raw.strip().upper()
    code = re.sub(r"\.(SS|SZ|SH|BJ)$", "", code)
    code = re.sub(r"^(SH|SZ|BJ)", "", code)
    if not re.fullmatch(r"\d{6}", code):
        raise ValueError(f"无效的 A 股代码：{raw!r}，请使用 6 位数字，如 600519")
    return code


def market_prefix(code: str) -> str:
    """推断交易所前缀，供腾讯日线等接口使用。"""
    if code.startswith(("6", "5", "9")):
        return "sh"
    if code.startswith(("0", "3")):
        return "sz"
    if code.startswith(("8", "4")):
        return "bj"
    return "sh"


def to_tx_symbol(code: str) -> str:
    return f"{market_prefix(code)}{code}"


def _retry_call(
    fn: Callable[..., T],
    /,
    *args: Any,
    retries: int = NETWORK_RETRIES,
    base_delay: float = NETWORK_RETRY_BASE_SEC,
    **kwargs: Any,
) -> T:
    """网络请求失败时指数退避重试。"""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(base_delay * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _kv_to_dict(df: pd.DataFrame) -> dict[str, object]:
    if df.empty or "item" not in df.columns or "value" not in df.columns:
        return {}
    return dict(zip(df["item"].astype(str), df["value"]))


def print_red_bold(message: str) -> None:
    """在 Mac 终端用红色粗体输出（ANSI 转义码）。"""
    print(f"\033[1;31m{message}\033[0m")


def print_proxy_hint(exc: Exception) -> None:
    msg = str(exc)
    if any(
        x in msg
        for x in ("RemoteDisconnected", "Connection aborted", "Proxy", "Max retries")
    ):
        print("提示：若使用 VPN/代理，可尝试：")
        print("  unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY")


# ---------------------------------------------------------------------------
# 数据获取（东财优先，失败则腾讯日线 — 均经 AKShare，无需雅虎）
# ---------------------------------------------------------------------------
def fetch_stock_name(code: str) -> str:
    """尽量获取中文简称；失败则用代码代替。"""
    try:
        info_df = _retry_call(ak.stock_individual_info_em, symbol=code, retries=2)
        info = _kv_to_dict(info_df)
        name = info.get("股票简称")
        if name:
            return str(name).strip()
    except Exception:
        pass
    return code


def _load_history_raw(code: str, start: str, end: str) -> pd.DataFrame:
    """
    拉取日 K 线。优先东方财富 stock_zh_a_hist，失败则用腾讯 stock_zh_a_hist_tx。
    """
    try:
        return _retry_call(
            ak.stock_zh_a_hist,
            symbol=code,
            period="daily",
            start_date=start,
            end_date=end,
            adjust="qfq",  # 前复权，均线与收益更连贯
        )
    except Exception:
        tx = _retry_call(
            ak.stock_zh_a_hist_tx,
            symbol=to_tx_symbol(code),
            start_date=start,
            end_date=end,
            adjust="qfq",
        )
        if tx.empty:
            return tx
        tx = tx.rename(columns={"date": "日期", "close": "收盘"})
        return tx


def fetch_history_closes(code: str, trading_days: int = HISTORY_DAYS) -> pd.DataFrame:
    """
    获取最近约 trading_days 个交易日的日期与收盘价。

    返回列：日期（datetime64）、收盘（float）
    """
    end = datetime.now().strftime("%Y%m%d")
    # 日历多取一些天，再 tail，避免节假日导致不足 60 根 K 线
    start = (datetime.now() - timedelta(days=trading_days * 3)).strftime("%Y%m%d")

    hist = _load_history_raw(code, start, end)
    if hist.empty:
        raise RuntimeError(f"无法获取 {code} 的历史行情，请检查代码或网络。")

    hist = hist.copy()
    hist["日期"] = pd.to_datetime(hist["日期"])
    hist["收盘"] = pd.to_numeric(hist["收盘"], errors="coerce")
    hist = hist.dropna(subset=["收盘"]).sort_values("日期")

    if len(hist) < MA_LONG + 1:
        raise RuntimeError(
            f"历史数据不足（仅 {len(hist)} 条），至少需要 {MA_LONG + 1} 个交易日。"
        )

    return hist.tail(trading_days).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 策略与风险指标
# ---------------------------------------------------------------------------
def compute_moving_averages(hist: pd.DataFrame) -> pd.DataFrame:
    """在行情表上增加 ma5、ma20 列。"""
    out = hist.copy()
    out[f"ma{MA_SHORT}"] = out["收盘"].rolling(MA_SHORT).mean()
    out[f"ma{MA_LONG}"] = out["收盘"].rolling(MA_LONG).mean()
    return out


def compute_risk_metrics(hist: pd.DataFrame, window: int = RISK_WINDOW) -> dict[str, float]:
    """
    基于最近 window 个交易日的日收益率，计算：
      - 年化历史波动率（标准差 × sqrt(252)）
      - 95% 置信度、1 日持有期的历史模拟法 VaR（金额与占现价比例）

    VaR 含义：在 95% 置信水平下，未来 1 个交易日最大可能损失（正值表示损失幅度）。
    """
    closes = hist["收盘"].tail(window + 1)
    if len(closes) < window + 1:
        raise RuntimeError(f"计算风险指标需要至少 {window + 1} 个收盘价。")

    # 日简单收益率
    returns = closes.pct_change().dropna()
    if len(returns) < window:
        returns = returns.tail(window)

    last_price = float(closes.iloc[-1])

    # 年化波动率
    daily_std = float(returns.std(ddof=1))
    annual_vol = daily_std * np.sqrt(252)

    # 历史模拟法 VaR（95%）：收益分布的第 5 百分位（左尾）
    var_quantile = float(np.percentile(returns, 5))
    # 损失为正数表示「最多亏多少」
    var_95_amount = max(0.0, -var_quantile * last_price)
    var_95_ratio = var_95_amount / last_price if last_price > 0 else 0.0

    return {
        "last_price": last_price,
        "annual_volatility": annual_vol,
        "var_95_amount": var_95_amount,
        "var_95_ratio": var_95_ratio,
        "window": float(len(returns)),
    }


def evaluate_signal(
    hist_with_ma: pd.DataFrame,
    risk: dict[str, float],
) -> tuple[bool, str, dict[str, float]]:
    """
    综合判断：
      - 条件 A：最新交易日 ma5 > ma20（短期趋势强于中期）
      - 条件 B：年化波动率 <= MAX_ANNUAL_VOLATILITY
      - 条件 C：VaR 占现价比例 <= MAX_VAR_95_RATIO

    返回：(是否买入, 说明文字, 最新均线等摘要)
    """
    latest = hist_with_ma.iloc[-1]
    ma_short = latest[f"ma{MA_SHORT}"]
    ma_long = latest[f"ma{MA_LONG}"]

    if pd.isna(ma_short) or pd.isna(ma_long):
        return False, "均线尚未算满，数据不足。", {}

    trend_ok = float(ma_short) > float(ma_long)
    vol_ok = risk["annual_volatility"] <= MAX_ANNUAL_VOLATILITY
    var_ok = risk["var_95_ratio"] <= MAX_VAR_95_RATIO

    summary = {
        "ma_short": float(ma_short),
        "ma_long": float(ma_long),
        "close": float(latest["收盘"]),
        "trend_ok": trend_ok,
        "vol_ok": vol_ok,
        "var_ok": var_ok,
    }

    reasons: list[str] = []
    if not trend_ok:
        reasons.append(f"MA{MA_SHORT} 未高于 MA{MA_LONG}")
    if not vol_ok:
        reasons.append(
            f"年化波动率 {risk['annual_volatility']:.2%} 超过上限 {MAX_ANNUAL_VOLATILITY:.0%}"
        )
    if not var_ok:
        reasons.append(
            f"95% VaR 占比 {risk['var_95_ratio']:.2%} 超过上限 {MAX_VAR_95_RATIO:.0%}"
        )

    if trend_ok and vol_ok and var_ok:
        return True, "均线多头且风险指标在设定阈值内。", summary

    detail = "；".join(reasons) if reasons else "未满足全部条件。"
    return False, detail, summary


def print_report(
    code: str,
    name: str,
    hist: pd.DataFrame,
    risk: dict[str, float],
    summary: dict[str, float],
    buy: bool,
    reason: str,
) -> None:
    """打印分析摘要。"""
    latest_date = hist["日期"].iloc[-1].strftime("%Y-%m-%d")
    print()
    print("=" * 60)
    print(f"  股票买入预警分析  |  {name}（{code}）")
    print(f"  最新交易日：{latest_date}")
    print("=" * 60)
    print(f"  最新收盘价：{risk['last_price']:.2f} 元")
    if summary:
        print(f"  MA{MA_SHORT}：{summary['ma_short']:.2f} 元")
        print(f"  MA{MA_LONG}：{summary['ma_long']:.2f} 元")
    print(f"  近 {int(risk['window'])} 日年化波动率：{risk['annual_volatility']:.2%}")
    print(
        f"  95% 历史 VaR（1 日）：{risk['var_95_amount']:.2f} 元"
        f"（占现价 {risk['var_95_ratio']:.2%}）"
    )
    print(f"  风控阈值：波动率 ≤ {MAX_ANNUAL_VOLATILITY:.0%}，"
          f"VaR 占比 ≤ {MAX_VAR_95_RATIO:.0%}")
    print("-" * 60)
    print(f"  策略结论：{reason}")
    print("-" * 60)

    if buy:
        print_red_bold(f"买入信号触发：{name} 符合策略且风险可控！")
    else:
        print("保持观望")
    print("=" * 60)
    print()
    print("免责声明：本脚本仅供学习，不构成任何投资建议。")


def main() -> None:
    raw = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SYMBOL

    try:
        code = normalize_a_share_code(raw)
    except ValueError as exc:
        print(exc)
        print("示例：python3 stock_alert.py 600519")
        sys.exit(1)

    print(f"正在获取 {code} 近 {HISTORY_DAYS} 个交易日行情（东财 / 腾讯，请稍候）…")

    try:
        name = fetch_stock_name(code)
        hist = fetch_history_closes(code, HISTORY_DAYS)
        hist_ma = compute_moving_averages(hist)
        risk = compute_risk_metrics(hist_ma, RISK_WINDOW)
        buy, reason, summary = evaluate_signal(hist_ma, risk)
        print_report(code, name, hist_ma, risk, summary, buy, reason)
    except Exception as exc:
        print(f"运行失败：{exc}")
        print_proxy_hint(exc)
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已取消。")
        sys.exit(130)
