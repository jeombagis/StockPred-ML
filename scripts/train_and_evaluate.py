#!/usr/bin/env python3
"""
전체 자산(S&P 500, NASDAQ-100)에 대해 머신러닝 파이프라인을 실행하고,
PR 제출 시 본문에 바로 붙여넣을 수 있는 Markdown 벤치마크 성적표를 출력합니다.
"""
import sys
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from stockpred.config import TrainingConfig, SAVED_MODELS_DIR
from stockpred.data_loader import DataLoader
from stockpred.feature_engine import FeatureEngine
from stockpred.trainer import ModelTrainer
from stockpred.backtester import Backtester


def _baseline_hit_ratio(targets, majority: int, lookback: int):
    """최근 N거래일 동안 항상 다수 클래스를 예측했을 때의 적중률(%) (Backtester 적중률과 비교용)"""
    recent = targets.tail(lookback)
    if len(recent) == 0:
        return None
    return round(float((recent == majority).mean()) * 100, 1)


def _fmt(value, spec: str, suffix: str = "") -> str:
    return "-" if value is None else f"{value:{spec}}{suffix}"


def _print_signal_quality_table(summary_rows):
    """방향성(순수 상승 AUC)·AUC 신뢰구간·롱/현금 전략 경제성 표 (stockpred/evaluation.py 참고)"""
    cost = TrainingConfig.EVAL_COST_BPS
    print("\n### 🧭 방향성·경제성 검증 (Out-of-Sample Test Set)")
    print(
        f"> `방향 AUC`는 '익일 수익률 > 0'(순수 상승) 기준 AUC, `큰 하락 AUC`는 같은 확률로 "
        f"'익일 수익률 < -{TrainingConfig.THRESHOLD:.1%}'를 가른 AUC입니다. 둘 다 0.5보다 크면 모델이 방향보다 "
        f"**변동성**을 맞히고 있다는 뜻입니다. `AUC 95% CI`는 {TrainingConfig.EVAL_BOOTSTRAP_BLOCK_DAYS}거래일 "
        f"블록 부트스트랩 구간이며, 하한이 0.5 이하면 우연과 구분되지 않습니다. 전략은 신호가 '상승'인 날만 "
        f"익일 종가까지 보유하는 롱/현금 전략(전환 1회당 {cost:g}bp 비용)이고, `무작위 백분위`는 같은 보유 일수를 "
        f"무작위 날짜에 배치했을 때보다 나은 비율입니다(0.5 근처 = 날짜 선택 능력 없음).\n"
    )
    print(
        "| 지수 (Asset) | 모델 (Model) | 방향 AUC | 큰 하락 AUC | AUC 95% CI | 보유 비율 "
        "| 전략 누적수익 | 전략 Sharpe | 무작위 백분위 |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    warnings_out = []
    # 자산별 Buy & Hold 지표 (Baseline 행에 저장됨, 표에서는 모델 행 뒤에 나오므로 미리 모아 둠)
    buy_hold = {r["asset"]: r["quality"] for r in summary_rows if r["model"].startswith("Baseline")}
    for r in summary_rows:
        q = r["quality"]
        if r["model"].startswith("Baseline"):
            print(
                f"| {r['asset']} | _Buy & Hold (계속 보유)_ | - | - | - | 100% "
                f"| {_fmt(q.get('buy_hold_return'), '+.1%')} | {_fmt(q.get('buy_hold_sharpe'), '.2f')} | - |"
            )
            continue
        ci = (
            f"[{q['auc_ci_low']:.3f}, {q['auc_ci_high']:.3f}]"
            if q.get("auc_ci_low") is not None
            else "-"
        )
        m_label = f"**{r['model']}**" if r["model"] == "Ensemble" else r["model"]
        print(
            f"| {r['asset']} | {m_label} | {_fmt(q.get('direction_auc'), '.4f')} | {_fmt(q.get('down_move_auc'), '.4f')} "
            f"| {ci} | {_fmt(q.get('exposure'), '.0%')} | {_fmt(q.get('strategy_return'), '+.1%')} "
            f"| {_fmt(q.get('strategy_sharpe'), '.2f')} | {_fmt(q.get('random_pctile'), '.2f')} |"
        )
        if r["model"] == "Ensemble":
            label = f"{r['asset']} Ensemble"
            if q.get("auc_ci_low") is not None and q["auc_ci_low"] <= 0.5:
                warnings_out.append(f"{label}: AUC 95% 신뢰구간 하한이 0.5 이하 (우연과 구분 불가)")
            if q.get("direction_auc") is not None and q["direction_auc"] < 0.52:
                warnings_out.append(f"{label}: 순수 방향 AUC {q['direction_auc']:.3f} (상승/하락 자체는 거의 못 맞힘)")
            if q.get("down_move_auc") is not None and q["down_move_auc"] > 0.5:
                warnings_out.append(
                    f"{label}: 큰 하락 AUC {q['down_move_auc']:.3f} > 0.5 (상승 확률이 변동성 신호를 겸함)"
                )
            bh = buy_hold.get(r["asset"], {})
            if q.get("strategy_sharpe") is not None and bh.get("buy_hold_sharpe") is not None:
                if q["strategy_sharpe"] < bh["buy_hold_sharpe"]:
                    warnings_out.append(
                        f"{label}: 전략 Sharpe {q['strategy_sharpe']:.2f} < 계속 보유 {bh['buy_hold_sharpe']:.2f}"
                    )
    if warnings_out:
        print("\n⚠️ 방향성·경제성 주의:")
        for w in warnings_out:
            print(f"- {w}")


def run_benchmark(use_yfinance: bool = False, fast_mode: bool = False):
    print("=" * 72)
    print("📈 StockPred-ML 정규 학습 및 벤치마크 평가 파이프라인")
    print("=" * 72)

    summary_rows = []
    feature_top5_map = {}

    # 합동 학습(POOLED_TRAINING_ASSETS)에 쓰기 위해 전 자산 데이터를 먼저 로드
    loaded = {
        key: DataLoader.get_stock_data(key, use_yfinance=use_yfinance)
        for key in TrainingConfig.PRESET_ASSETS
    }

    for asset_key, info in TrainingConfig.PRESET_ASSETS.items():
        print(f"\n🚀 [{info['name']} ({asset_key})] 데이터 로드 및 피처 엔지니어링 중...")
        raw_df, asset_name, ticker = loaded[asset_key]
        aux_raw_dfs = {
            aux_key: loaded[aux_key][0]
            for aux_key in TrainingConfig.POOLED_TRAINING_ASSETS.get(asset_key, [])
            if aux_key in loaded
        }

        trainer = ModelTrainer.train(
            asset_key=asset_key,
            raw_df=raw_df,
            window_size=TrainingConfig.WINDOW_SIZE,
            threshold=TrainingConfig.THRESHOLD,
            train_split=TrainingConfig.TRAIN_SPLIT,
            fast_mode=fast_mode,
            save_artifacts=True,
            aux_raw_dfs=aux_raw_dfs,
        )

        feat_engine = FeatureEngine(
            window_size=TrainingConfig.WINDOW_SIZE,
            threshold=TrainingConfig.THRESHOLD,
        )
        processed_df = feat_engine.compute_technical_indicators(raw_df)

        bt_20 = Backtester.evaluate(trainer, lookback_days=20, processed_df=processed_df)
        bt_60 = Backtester.evaluate(trainer, lookback_days=60, processed_df=processed_df)
        next_pred = trainer.predict_next_day(processed_df)
        top_features = trainer.get_feature_importances(model_name="XGB", top_k=5)
        feature_top5_map[asset_name] = top_features

        print(f" - 총 거래일 레코드: {trainer.total_records:,}건 | 사용 피처 수: {len(trainer.features)}개")
        pooled_label = f" (합동 학습: {', '.join(trainer.pooled_assets)})" if trainer.pooled_assets else ""
        print(f" - 학습 행 수: {trainer.train_rows:,}건{pooled_label}")
        print(
            f" - 최근 20거래일 적중률: {bt_20['hit_ratio_pct']:.1f}% ({bt_20['hit_count']}/{bt_20['total_days']})"
        )
        print(
            f" - 최근 60거래일 적중률: {bt_60['hit_ratio_pct']:.1f}% ({bt_60['hit_count']}/{bt_60['total_days']})"
        )
        print(
            f" - 최신 예측 ({next_pred['base_date']} -> {next_pred['target_date']}): "
            f"{next_pred['overall_direction']} (Ensemble 확률: {next_pred['avg_probability']*100:.2f}%)"
        )

        baseline = trainer.baseline_metrics
        majority = baseline["majority_class"]
        completed_targets = processed_df["target"].iloc[:-1]
        print(
            f" - 기준선(항상 '{'상승' if majority == 1 else '하락/보합'}' 예측) Test Accuracy: "
            f"{baseline['accuracy']:.4f} (Test 상승 비율 {baseline['test_positive_rate']*100:.1f}%)"
        )

        for model_name, metrics in trainer.eval_metrics.items():
            summary_rows.append(
                {
                    "asset": asset_name,
                    "model": model_name,
                    "accuracy": metrics["accuracy"],
                    "acc_delta": metrics["accuracy"] - baseline["accuracy"],
                    "f1_score": metrics["f1_score"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "roc_auc": metrics["roc_auc"],
                    "brier": metrics["brier"],
                    "threshold": metrics["best_threshold"],
                    "hit_20d": bt_20["hit_ratio_pct"] if model_name == "Ensemble" else None,
                    "hit_60d": bt_60["hit_ratio_pct"] if model_name == "Ensemble" else None,
                    "quality": metrics,
                }
            )

        summary_rows.append(
            {
                "asset": asset_name,
                "model": f"Baseline (항상 {majority})",
                "accuracy": baseline["accuracy"],
                "acc_delta": None,
                "f1_score": baseline["f1_score"],
                "balanced_accuracy": baseline["balanced_accuracy"],
                "roc_auc": baseline["roc_auc"],
                "brier": baseline["brier"],
                "threshold": None,
                "hit_20d": _baseline_hit_ratio(completed_targets, majority, 20),
                "hit_60d": _baseline_hit_ratio(completed_targets, majority, 60),
                "quality": baseline,
            }
        )

    # PR 첨부용 Markdown 리포트 출력
    print("\n" + "=" * 72)
    print("📋 [PR 본문 복사/붙여넣기용 벤치마크 리포트 (Markdown)]")
    print("=" * 72 + "\n")

    print("### 📊 벤치마크 성능 요약 (Out-of-Sample Test Set)")
    print(
        f"- **실험 설정**: `WINDOW_SIZE={TrainingConfig.WINDOW_SIZE}`, "
        f"`THRESHOLD={TrainingConfig.THRESHOLD}`, `TRAIN_SPLIT={TrainingConfig.TRAIN_SPLIT}`, "
        f"`TRAIN_WINDOW_ROWS={TrainingConfig.TRAIN_WINDOW_ROWS}`, "
        f"`POOLED_TRAINING_ASSETS={TrainingConfig.POOLED_TRAINING_ASSETS}`, "
        f"`BALANCE_CLASSES={TrainingConfig.BALANCE_CLASSES}`, "
        f"`총 피처 수={len(trainer.features)}개`\n"
    )
    print(
        "> 기준선(Baseline)은 Train 다수 클래스를 Test 전 기간 동일하게 예측한 결과입니다. "
        "`Δ Acc`가 음수면 해당 모델은 '항상 같은 답'보다 정확도가 낮습니다. "
        "`Brier`는 확률 정확도(낮을수록 좋음)이며, 기준선 행의 값은 항상 Train 상승 비율을 확률로 답한 경우입니다.\n"
    )
    print(
        "| 지수 (Asset) | 모델 (Model) | Accuracy | Δ Acc vs 기준선 | Macro F1 | Balanced Acc | ROC-AUC | Brier "
        "| 최적 Threshold | 최근 20일 적중률 | 최근 60일 적중률 |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in summary_rows:
        h20 = f"**{r['hit_20d']:.1f}%**" if r["hit_20d"] is not None else "-"
        h60 = f"**{r['hit_60d']:.1f}%**" if r["hit_60d"] is not None else "-"
        m_label = f"**{r['model']}**" if r["model"] == "Ensemble" else r["model"]
        if r["model"].startswith("Baseline"):
            m_label = f"_{r['model']}_"
        delta = f"{r['acc_delta']:+.4f}" if r["acc_delta"] is not None else "-"
        auc = f"{r['roc_auc']:.4f}" if r["roc_auc"] is not None else "-"
        th = f"{r['threshold']:.4f}" if r["threshold"] is not None else "-"
        brier = f"{r['brier']:.4f}" if r["brier"] is not None else "-"
        print(
            f"| {r['asset']} | {m_label} | {r['accuracy']:.4f} | {delta} | {r['f1_score']:.4f} "
            f"| {r['balanced_accuracy']:.4f} | {auc} | {brier} | {th} | {h20} | {h60} |"
        )

    below = [f"{r['asset']} {r['model']}" for r in summary_rows if r["acc_delta"] is not None and r["acc_delta"] < 0]
    if below:
        print(f"\n⚠️ 기준선보다 Accuracy가 낮은 모델: {', '.join(below)}")

    _print_signal_quality_table(summary_rows)

    print("\n### 🔍 상위 5개 핵심 피처 중요도 (XGBoost 기준)")
    for asset_name, feats in feature_top5_map.items():
        feat_str = ", ".join([f"`{f['feature']}` ({f['importance']*100:.1f}%)" for f in feats])
        print(f"- **{asset_name}**: {feat_str}")

    print(f"\n💾 학습된 가중치(.pkl) 저장 경로: `{SAVED_MODELS_DIR}`")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StockPred-ML 학습 및 벤치마크 리포트 생성기")
    parser.add_argument(
        "--yfinance",
        action="store_true",
        help="Yahoo Finance에서 최신 실시간 시세를 다운로드하여 병합합니다 (기본값: 로컬 시드 CSV 사용)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="빠른 실험을 위해 트리 개수(n_estimators=100)를 축소한 고속 모드로 학습합니다",
    )
    args = parser.parse_args()
    run_benchmark(use_yfinance=args.yfinance, fast_mode=args.fast)
