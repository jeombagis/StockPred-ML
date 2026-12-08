from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from stockpred.data_loader import DataLoader
from stockpred.evaluation import (
    block_bootstrap_auc_ci,
    direction_auc,
    down_move_auc,
    long_flat_backtest,
)
from stockpred.trainer import ModelTrainer

ET = ZoneInfo("America/New_York")


def _bars(dates):
    return pd.DataFrame(
        {"date": dates, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1_000.0}
    )


class TestUnfinalizedBars:
    """장중·장 마감 직후 받은 미완성 일봉이 학습/예측에 들어가지 않는지 검증"""

    def test_drops_today_during_market_hours(self):
        df = _bars(["20260921", "20260922"])
        now = datetime(2026, 9, 22, 11, 0, tzinfo=ET)  # 장중
        out = DataLoader.drop_unfinalized_bars(df, now=now)
        assert out["date"].tolist() == ["20260921"]

    def test_drops_today_right_after_close(self):
        # 16:30 ET: 종가는 나왔어도 지수 거래량이 확정되기 전
        df = _bars(["20260921", "20260922"])
        out = DataLoader.drop_unfinalized_bars(df, now=datetime(2026, 9, 22, 16, 30, tzinfo=ET))
        assert out["date"].tolist() == ["20260921"]

    def test_keeps_bar_after_finalize_delay(self):
        df = _bars(["20260921", "20260922"])
        out = DataLoader.drop_unfinalized_bars(df, now=datetime(2026, 9, 23, 0, 0, tzinfo=ET))
        assert out["date"].tolist() == ["20260921", "20260922"]

    def test_converts_other_timezones(self):
        # 한국 시각 9/23 05:30 = 뉴욕 9/22 16:30 -> 아직 미확정
        df = _bars(["20260921", "20260922"])
        now_kst = datetime(2026, 9, 23, 5, 30, tzinfo=ZoneInfo("Asia/Seoul"))
        assert DataLoader.drop_unfinalized_bars(df, now=now_kst)["date"].tolist() == ["20260921"]

    def test_seed_csv_has_no_partial_volume(self):
        """시드 CSV 마지막 행 거래량이 직전 20일 대비 비정상적으로 작지 않아야 함"""
        for key in ("SnP500", "Nasdaq100"):
            df, _, _ = DataLoader.get_stock_data(key)
            ratio = DataLoader.check_last_bar_volume(df, key)
            assert ratio is not None and ratio >= 0.3, f"{key} 마지막 행 거래량 비율 {ratio}"

    def test_volume_check_flags_partial_bar(self):
        df = _bars([f"202609{d:02d}" for d in range(1, 23)])
        df.loc[df.index[-1], "volume"] = 100.0
        assert DataLoader.check_last_bar_volume(df) == 0.1


class TestSignalQualityMetrics:
    """방향성·변동성·경제성 지표 계산 검증"""

    def test_volatility_detector_is_exposed(self):
        """|수익률|만 아는 확률은 정답(+0.2% 초과) AUC는 높아도 방향 AUC는 0.5 근처, 큰 하락 AUC는 0.5 초과"""
        rng = np.random.default_rng(0)
        r = rng.normal(0, 0.01, 4000)
        probs = np.abs(r)  # 변동성만 아는 '모델'
        assert abs(direction_auc(r, probs) - 0.5) < 0.03
        assert down_move_auc(r, probs, 0.002) > 0.6

    def test_bootstrap_ci_brackets_auc(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 2000)
        p = y * 0.2 + rng.random(2000)
        ci = block_bootstrap_auc_ci(y, p, n_samples=200)
        assert 0.5 < ci["auc_ci_low"] < ci["auc_ci_high"] < 1.0

    def test_long_flat_backtest_costs_and_exposure(self):
        r = np.array([0.01, -0.02, 0.01, 0.0])
        s = np.array([1, 0, 1, 1])
        out = long_flat_backtest(r, s, cost_bps=10, n_random=50)
        # 전환 3회(진입, 청산, 재진입) x 10bp
        assert out["switches"] == 3
        assert out["exposure"] == 0.75
        expected = (1 + 0.01 - 0.001) * (1 - 0.001) * (1 + 0.01 - 0.001) * 1.0 - 1
        assert abs(out["strategy_return"] - round(expected, 4)) < 1e-9

    def test_metrics_in_trainer_output(self, sample_stock_df):
        trainer = ModelTrainer.train(
            asset_key="SnP500", raw_df=sample_stock_df, fast_mode=True, save_artifacts=False
        )
        for metrics in trainer.eval_metrics.values():
            for key in ("direction_auc", "down_move_auc", "auc_ci_low", "auc_ci_high",
                        "strategy_return", "strategy_sharpe", "exposure", "random_pctile"):
                assert key in metrics
        assert "buy_hold_return" in trainer.baseline_metrics
        assert "buy_hold_sharpe" in trainer.baseline_metrics
