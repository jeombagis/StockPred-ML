"""
방향성·경제성 검증 지표.

기본 정답(target)은 '익일 수익률 > +0.2%'라서, 변동성이 큰 날을 잘 고르기만 해도 ROC-AUC가 올라갑니다.
(같은 확률로 '-0.2% 넘게 하락한 날'도 골라내는 모델이면 방향이 아니라 변동성을 맞히는 것입니다.)
아래 지표로 '실제로 오를 날을 맞히는지'와 '매매에 썼을 때 그냥 보유보다 나은지'를 함께 확인합니다.
"""
from typing import Dict, Optional
import numpy as np
from sklearn.metrics import roc_auc_score

from stockpred.config import TrainingConfig

TRADING_DAYS_PER_YEAR = 252


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def direction_auc(next_returns: np.ndarray, probs: np.ndarray) -> Optional[float]:
    """순수 방향 AUC: 익일 수익률 > 0 (상승) 여부를 확률이 얼마나 잘 가르는지 (0.5 = 동전 던지기)"""
    r = np.asarray(next_returns, dtype=float)
    auc = _safe_auc((r > 0).astype(int), np.asarray(probs, dtype=float))
    return round(auc, 4) if auc is not None else None


def down_move_auc(next_returns: np.ndarray, probs: np.ndarray, threshold: float) -> Optional[float]:
    """
    '큰 하락(익일 수익률 < -threshold)'을 상승 확률이 얼마나 잘 가르는지.
    0.5보다 크면 상승 확률이 높은 날에 오히려 크게 떨어지는 날도 몰려 있다는 뜻(= 변동성 신호)입니다.
    """
    r = np.asarray(next_returns, dtype=float)
    auc = _safe_auc((r < -threshold).astype(int), np.asarray(probs, dtype=float))
    return round(auc, 4) if auc is not None else None


def block_bootstrap_auc_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    block_days: int = TrainingConfig.EVAL_BOOTSTRAP_BLOCK_DAYS,
    n_samples: int = TrainingConfig.EVAL_BOOTSTRAP_SAMPLES,
    seed: int = TrainingConfig.RANDOM_STATE,
) -> Dict[str, Optional[float]]:
    """
    연속된 block_days 거래일 묶음으로 다시 뽑는 블록 부트스트랩 95% AUC 신뢰구간.
    하한이 0.5 이하이면 Test 성능이 우연과 구분되지 않습니다.
    """
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=float)
    n = len(y)
    if n < block_days * 2 or len(np.unique(y)) < 2:
        return {"auc_ci_low": None, "auc_ci_high": None}

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_days))
    offsets = np.arange(block_days)
    aucs = []
    for _ in range(n_samples):
        starts = rng.integers(0, n - block_days + 1, n_blocks)
        idx = (starts[:, None] + offsets).ravel()[:n]
        auc = _safe_auc(y[idx], p[idx])
        if auc is not None:
            aucs.append(auc)
    if not aucs:
        return {"auc_ci_low": None, "auc_ci_high": None}
    return {
        "auc_ci_low": round(float(np.percentile(aucs, 2.5)), 4),
        "auc_ci_high": round(float(np.percentile(aucs, 97.5)), 4),
    }


def _return_stats(daily_returns: np.ndarray) -> Dict[str, float]:
    r = np.asarray(daily_returns, dtype=float)
    cum = float(np.prod(1.0 + r) - 1.0) if len(r) else 0.0
    std = float(r.std()) if len(r) > 1 else 0.0
    sharpe = float(r.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR)) if std > 0 else 0.0
    return {"cum_return": round(cum, 4), "sharpe": round(sharpe, 3)}


def buy_and_hold_stats(next_returns: np.ndarray) -> Dict[str, float]:
    """Test 전 기간 계속 보유했을 때의 누적 수익률과 연율화 Sharpe (거래 비용 없음)"""
    stats = _return_stats(next_returns)
    return {"buy_hold_return": stats["cum_return"], "buy_hold_sharpe": stats["sharpe"]}


def long_flat_backtest(
    next_returns: np.ndarray,
    signals: np.ndarray,
    cost_bps: float = TrainingConfig.EVAL_COST_BPS,
    n_random: int = TrainingConfig.EVAL_BOOTSTRAP_SAMPLES,
    seed: int = TrainingConfig.RANDOM_STATE,
) -> Dict[str, Optional[float]]:
    """
    신호가 1인 날 종가에 매수해 익일 종가까지 보유하고, 0이면 현금으로 있는 롱/현금 전략.
    포지션이 바뀔 때마다 cost_bps(bp)를 차감합니다.

    Returns:
        strategy_return / strategy_sharpe: 비용 차감 후 누적 수익률과 연율화 Sharpe
        exposure: 보유한 날의 비율
        switches: 포지션 전환 횟수
        random_pctile: 같은 보유 일수를 무작위 날짜에 배치한 전략들 중 이 전략(비용 차감 전)이 몇 백분위인지
                       (0.5 근처 = 날짜 선택 능력 없음, 0.95 이상 = 우연으로 보기 어려움)
    """
    r = np.asarray(next_returns, dtype=float)
    s = np.asarray(signals, dtype=int)
    if len(r) == 0:
        return {
            "strategy_return": None,
            "strategy_sharpe": None,
            "exposure": None,
            "switches": 0,
            "random_pctile": None,
        }

    switches = np.abs(np.diff(np.r_[0, s]))
    gross = s * r
    net = gross - switches * (cost_bps / 10_000.0)
    stats = _return_stats(net)

    random_pctile: Optional[float] = None
    if 0 < s.sum() < len(s):
        rng = np.random.default_rng(seed)
        gross_cum = float(np.prod(1.0 + gross) - 1.0)
        random_cums = np.array([np.prod(1.0 + rng.permutation(s) * r) - 1.0 for _ in range(n_random)])
        random_pctile = round(float((random_cums < gross_cum).mean()), 3)

    return {
        "strategy_return": stats["cum_return"],
        "strategy_sharpe": stats["sharpe"],
        "exposure": round(float(s.mean()), 4),
        "switches": int(switches.sum()),
        "random_pctile": random_pctile,
    }


def signal_quality_metrics(
    y_true: np.ndarray,
    next_returns: np.ndarray,
    probs: np.ndarray,
    signals: np.ndarray,
    target_threshold: float,
) -> Dict[str, Optional[float]]:
    """모델 하나의 방향성·신뢰구간·경제성 지표를 한 번에 계산합니다 (eval_metrics에 병합)."""
    return {
        "direction_auc": direction_auc(next_returns, probs),
        "down_move_auc": down_move_auc(next_returns, probs, target_threshold),
        **block_bootstrap_auc_ci(y_true, probs),
        **long_flat_backtest(next_returns, signals),
    }
