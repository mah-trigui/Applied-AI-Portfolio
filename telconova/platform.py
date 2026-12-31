"""Application container shared by the UI, the API, the MCP server and tests."""
import joblib
import pandas as pd
from functools import cached_property

from .config import get_settings
from .llm import Gateway, Tracer
from .ml import churn, uplift
from .ml.features import load_features
from .rag.answer import Answerer
from .rag.retriever import Models, Retriever
from .world import Warehouse
from .world.simulate import OFFERS


class Platform:
    def __init__(self, settings=None, models="default", llm_client_factory=None):
        self.settings = settings or get_settings()
        self.tracer = Tracer(self.settings.var_dir / "traces.sqlite")
        self.gateway = Gateway(self.settings, self.tracer, llm_client_factory)
        self.warehouse = Warehouse(self.settings.db_path)
        self.models = Models(self.settings.embed_model, self.settings.rerank_model) \
            if models == "default" else models

    @property
    def ready(self) -> bool:
        return self.settings.db_path.exists() and (self.settings.var_dir / "artifacts.joblib").exists()

    @cached_property
    def schema(self) -> str:
        return self.warehouse.schema()

    @cached_property
    def retriever(self) -> Retriever:
        docs = self.warehouse.query("SELECT * FROM documents")
        return Retriever(docs, self.models, self.settings.var_dir)

    @cached_property
    def answerer(self) -> Answerer:
        return Answerer(self.retriever, self.gateway)

    @cached_property
    def artifacts(self) -> dict:
        return joblib.load(self.settings.var_dir / "artifacts.joblib")

    @cached_property
    def features(self) -> pd.DataFrame:
        return load_features(self.warehouse)

    @cached_property
    def scored(self) -> pd.DataFrame:
        """Active accounts in the latest month with churn risk."""
        current = self.features[self.features.month == self.features.month.max()].reset_index(drop=True)
        current["risk"] = self.artifacts["churn"]["model"].predict_proba(current[self.artifacts["features"]])[:, 1]
        names = self.warehouse.query("SELECT account_id, name FROM accounts")
        return current.merge(names, on="account_id", how="left")

    @cached_property
    def options(self) -> pd.DataFrame:
        costs = {offer: cost for offer, (_, cost) in OFFERS.items()}
        return uplift.recommend(self.scored, self.artifacts["uplift"], costs)

    def filter_accounts(self, frame, segment=None, region=None):
        if segment:
            frame = frame[frame.segment == segment]
        if region:
            frame = frame[frame.region == region]
        return frame

    def plan(self, budget: float, segment=None, region=None) -> pd.DataFrame:
        keep = self.filter_accounts(self.scored, segment, region).account_id
        chosen = uplift.optimise_budget(self.options[self.options.account_id.isin(keep)], budget)
        info = self.scored[["account_id", "name", "segment", "region", "mrr", "risk"]]
        return chosen.merge(info, on="account_id", how="left")

    def account_profile(self, account: str) -> dict:
        match = self.scored[(self.scored.account_id == account.upper())
                            | self.scored.name.str.contains(account, case=False, regex=False)]
        if match.empty:
            return {"error": f"no active account matches {account!r}"}
        row = match.head(1)
        item = row.iloc[0]
        tickets = self.warehouse.query(
            "SELECT created, category, severity, text FROM tickets WHERE account_id = ? "
            "ORDER BY created DESC LIMIT 5", [item.account_id])
        offer = self.options[self.options.account_id == item.account_id]
        blocked = ("recent severity 3+ ticket" if item.max_severity_3m >= 3 else
                   "repeated late payments" if item.late_6m >= 2 else None)
        return {
            "account_id": item.account_id, "name": item["name"], "segment": str(item.segment),
            "region": str(item.region), "mrr_eur": round(float(item.mrr), 2),
            "churn_risk_3m": round(float(item.risk), 3),
            "portfolio_average_risk": round(float(self.scored.risk.mean()), 3),
            "drivers": [{"factor": f, "risk_points": round(100 * v, 1)}
                        for f, v in churn.drivers(self.artifacts["churn"], row)[0]],
            "offer_blocked_by_policy": blocked,
            "recommended_offer": None if offer.empty else {
                "offer": offer.iloc[0].offer, "expected_value_eur": round(float(offer.iloc[0].expected_value))},
            "tickets": [{"date": str(t.created)[:10], "category": t.category, "severity": int(t.severity),
                         "text": t.text} for t in tickets.itertuples()],
        }
