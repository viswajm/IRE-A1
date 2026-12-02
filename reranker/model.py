"""LightGBM LambdaRank wrapper for ClickRank two-stage re-ranking.

Optimizes ranking metrics (nDCG@5, nDCG@10) on behavioral feature matrices.
"""

from pathlib import Path
from typing import Dict, List, Optional, Union, Any
import numpy as np
import lightgbm as lgb


class ReRanker:
    """GBDT Re-Ranker utilizing LightGBM's LambdaRank objective."""

    DEFAULT_PARAMS = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [5, 10],
        "learning_rate": 0.05,
        "num_leaves": 63,
        "n_estimators": 300,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
    }

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        **custom_params: Any,
    ):
        self.params = self.DEFAULT_PARAMS.copy()
        self.params.update(custom_params)
        self.feature_names: Optional[List[str]] = None
        self.model: Optional[lgb.LGBMRanker] = None
        self.booster_: Optional[lgb.Booster] = None

        if model_path is not None:
            self.load(model_path)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        groups_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        groups_val: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        early_stopping_rounds: int = 30,
        **extra_params: Any,
    ) -> "ReRanker":
        """Train LightGBM LambdaRank model on feature matrix."""
        fit_params = self.params.copy()
        fit_params.update(extra_params)
        self.feature_names = feature_names

        self.model = lgb.LGBMRanker(**fit_params)

        eval_set = None
        eval_group = None
        callbacks = []

        if X_val is not None and y_val is not None and groups_val is not None:
            eval_set = [(X_val, y_val)]
            eval_group = [groups_val]
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False))

        self.model.fit(
            X_train,
            y_train,
            group=groups_train,
            eval_set=eval_set,
            eval_group=eval_group,
            feature_name=feature_names or "auto",
            callbacks=callbacks,
        )

        self.booster_ = self.model.booster_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict ranking scores for candidate feature rows."""
        if self.booster_ is None and self.model is not None:
            self.booster_ = getattr(self.model, "booster_", None)

        if self.booster_ is None:
            raise ValueError("ReRanker is not trained or loaded.")
        if len(X) == 0:
            return np.zeros(0, dtype=np.float32)

        scores = self.booster_.predict(X)
        return np.asarray(scores, dtype=np.float32)

    def save(self, path: Union[str, Path]) -> None:
        """Save trained LightGBM model to file."""
        if self.booster_ is None:
            raise ValueError("Cannot save an untrained model.")
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.booster_.save_model(str(save_path))
        print(f"ReRanker model successfully saved to {save_path}")

    def load(self, path: Union[str, Path]) -> "ReRanker":
        """Load trained LightGBM booster from file."""
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Model file not found at {load_path}")
        self.booster_ = lgb.Booster(model_file=str(load_path))
        self.feature_names = self.booster_.feature_name()
        return self

    def feature_importance(self, importance_type: str = "gain") -> Dict[str, float]:
        """Compute relative importance for each feature."""
        if self.booster_ is None:
            return {}

        importances = self.booster_.feature_importance(importance_type=importance_type)
        total = float(np.sum(importances)) if np.sum(importances) > 0 else 1.0

        names = self.feature_names or [f"feature_{i}" for i in range(len(importances))]
        imp_dict = {name: float(imp) / total for name, imp in zip(names, importances)}
        return dict(sorted(imp_dict.items(), key=lambda x: x[1], reverse=True))
