import pandas as pd

from telconova.ml import uplift
from telconova.ml.features import load_features
from telconova.ml.quality import psi, site_findings


def test_documents_agree_with_warehouse(warehouse):
    churn = warehouse.query("SELECT 100 * AVG(churned::INT) c FROM monthly WHERE month = '2026-09-01'").c[0]
    body = warehouse.query("SELECT body FROM documents WHERE doc_id = 'RPT-2026-09'").body[0]
    assert f"Logo churn was {churn:.2f}%" in body


def test_features_use_no_future_information(warehouse):
    full = load_features(warehouse)
    row = full[full.month == "2026-03-01"].iloc[0]
    history = warehouse.query("SELECT SUM(tickets) t FROM monthly WHERE account_id = ? AND "
                              "month BETWEEN '2026-01-01' AND '2026-03-01'", [row.account_id])
    assert row.tickets_3m == history.t[0]
    assert full[full.month > "2026-09-01"].churn_3m.isna().all()
    assert not {"churn_month", "churned"} & set(full.columns)


def test_churn_beats_chance_on_a_later_period(built_platform):
    test = built_platform.artifacts["report"]["churn"]["test"]
    assert test["roc_auc"] > 0.6 and test["lift_top10"] > 1.4


def test_budget_and_contact_policy_are_respected(built_platform):
    plan = built_platform.plan(10_000)
    assert 0 < plan.cost.sum() <= 10_000 and (plan.expected_value > 0).all()
    chosen = built_platform.scored.set_index("account_id").loc[plan.account_id]
    assert (chosen.max_severity_3m < 3).all() and (chosen.late_6m < 2).all()


def test_qini_is_zero_for_no_effect():
    y = [1, 1, 0, 0] * 50
    treated = [True, False] * 100
    curve = uplift.qini_curve(y, treated, pd.Series(range(200)).to_numpy())
    assert abs(curve.gain.iloc[-1]) <= 1


def test_forecast_report_and_quality_rules(built_platform, warehouse):
    for region, result in built_platform.artifacts["forecast"].items():
        champion = result["champion"]
        assert result["stats"][champion]["mase"] == min(s["mase"] for s in result["stats"].values()), region
        assert (result["forecast"].low < result["forecast"].forecast).all()
    findings = site_findings(warehouse.query("SELECT * FROM sites"))
    assert set(findings.rule) == {"duplicate site id", "missing coordinates", "swapped coordinates",
                                  "install date in future", "used ports exceed capacity"}
    assert (findings.rule == "swapped coordinates").sum() == 4
    assert psi(range(1000), range(1000)) < 0.01
