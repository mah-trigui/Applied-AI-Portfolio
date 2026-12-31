"""Reproducible pipeline: simulate the business, train models, evaluate.

    python -m telconova.build            # build what is missing
    python -m telconova.build --force    # rebuild everything
"""
import argparse
import json
import time

import joblib

from .evals.suite import evaluate_abstention, evaluate_guard, evaluate_retrieval
from .ml import churn, forecast, quality, uplift
from .ml.features import FEATURES, load_features
from .platform import Platform
from .world import build_warehouse


def build(platform: Platform, force: bool = False, log=print) -> dict:
    if platform.ready and not force:
        return platform.artifacts["report"]
    started = time.time()
    if force or not platform.settings.db_path.exists():
        log("Simulating the business (3 years of accounts, tickets, incidents, campaigns)")
        build_warehouse(platform.settings.db_path, platform.settings.world_seed)
    df = load_features(platform.warehouse)

    log("Training churn models on a time-based split")
    risk = churn.train_churn(df)
    log("Training uplift models on randomised campaigns")
    lift = uplift.train_uplift(df, platform.warehouse)
    log("Backtesting demand forecasts")
    demand = forecast.forecast_all(platform.warehouse)
    log("Indexing documents and evaluating retrieval")
    retriever = platform.retriever
    text = None
    if not retriever.degraded:
        log("Testing whether ticket-text embeddings add signal")
        text = churn.ablation(df, platform.warehouse, retriever.models.embed)
    docs = platform.warehouse.query("SELECT * FROM documents")
    reference = df[(df.month >= "2025-01-01") & (df.month <= "2025-12-01")]
    drift = quality.drift_report(reference, df[df.month == df.month.max()])

    report = {
        "churn": {"champion": risk["champion"], "test": risk["metrics"], "comparison": risk["comparison"],
                  "calibration": risk["calibration"], "text_ablation": text},
        "uplift": {k: v for k, v in lift.items() if k != "learners"},
        "forecast": {r: {"champion": v["champion"], "stats": v["stats"], "coverage": v["coverage"]}
                     for r, v in demand.items()},
        "retrieval": evaluate_retrieval(retriever, docs),
        "abstention": evaluate_abstention(platform.answerer),
        "sql_guard": evaluate_guard(platform.warehouse.tables),
        "drift": drift.to_dict("records"),
        "retrieval_degraded": retriever.degraded,
        "build_seconds": round(time.time() - started, 1),
    }
    artifacts = {"churn": {k: risk[k] for k in ("model", "reference")},
                 "uplift": {k: lift[k] for k in ("learners", "average_effect")},
                 "forecast": demand, "features": FEATURES, "report": report}
    joblib.dump(artifacts, platform.settings.var_dir / "artifacts.joblib")
    (platform.settings.var_dir / "report.json").write_text(json.dumps(report, indent=2, default=str),
                                                          encoding="utf-8")
    for name in ("artifacts", "features", "scored", "options"):
        platform.__dict__.pop(name, None)
    log(f"Done in {report['build_seconds']} s")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    result = build(Platform(), parser.parse_args().force)
    print(json.dumps({k: result[k] for k in ("retrieval", "abstention", "sql_guard")}, indent=2))
    print("churn test:", {k: round(v, 3) for k, v in result["churn"]["test"].items()})
