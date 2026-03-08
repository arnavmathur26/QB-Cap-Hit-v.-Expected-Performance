import pandas as pd
import numpy as np

from dataclasses import dataclass
from typing import List, Optional

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score

@dataclass
class QBValuePipeline:
    feature_cols: List[str]
    target_cols: str
    cap_cols: str
    id_cols: Optional[List[str]] = None
    perf_alpha: float = 1.0
    pay_curve_degree: int = 1

    perf_model: Optional[Pipeline] = None
    pay_model: Optional[Pipeline] = None

    def column_checker(self, df: pd.DataFrame, cols: List[str], name: str):
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns for {name}: {missing}")

    def fit(self, df:pd.DataFrame):
        needed = list(set(self.feature_cols + [self.target_cols, self.cap_cols]))
        self.column_checker(df, needed, "fit()")

        d = df.dropna(subset=needed).copy()

        X = d[self.feature_cols]
        y = pd.to_numeric(d[self.target_cols], errors="coerce")

        self.perf_model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=self.perf_alpha))
        ])
        self.perf_model.fit(X,y)

        d['pred_success_rate'] = self.perf_model.predict(X)

        self.pay_model = Pipeline([
            ("poly", PolynomialFeatures(degree=self.pay_curve_degree, include_bias=False)),
            ("model", LinearRegression())
        ])

        X_pay = d[[self.cap_cols]].astype(float)
        y_pay = d["pred_success_rate"].astype(float)
        self.pay_model.fit(X_pay, y_pay)

        return self
    

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score df with the fitted pipeline. Returns a new DataFrame with score columns."""
        if self.perf_model is None or self.pay_model is None:
            raise RuntimeError("Pipeline is not fitted. Call fit(df) first.")

        needed = list(set(self.feature_cols + [self.cap_cols]))
        self.column_checker(df, needed, "transform()")

        d = df.copy()

    
        X = d[self.feature_cols]
        d["pred_success_rate"] = self.perf_model.predict(X)


        X_pay = d[[self.cap_cols]].astype(float)
        d["expected_success_given_cap"] = self.pay_model.predict(X_pay)


        d["value_over_pay"] = d["pred_success_rate"] - d["expected_success_given_cap"]


        v = d["value_over_pay"].astype(float)
        vmin, vmax = np.nanmin(v), np.nanmax(v)
        if np.isfinite(vmin) and np.isfinite(vmax) and vmax != vmin:
            d["value_score_100"] = (v - vmin) / (vmax - vmin) * 100.0
        else:
            d["value_score_100"] = 50.0 

  
        d["value_rank"] = d["value_over_pay"].rank(ascending=False, method="min").astype(int)

        return d

    

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convenience: fit + transform on the same dataframe."""
        self.fit(df)
        print("perf_model_:", self.perf_model is not None, "pay_model_:", self.pay_model is not None)

        return self.transform(df)

    def diagnostics(self, df: pd.DataFrame) -> dict:
        """
        Quick sanity checks:
          - R^2 for QB performance model predicting target_col
          - Slope/intercept of linear pay curve (if degree=1)
        """
        if self.perf_model is None or self.pay_model is None:
            raise RuntimeError("Pipeline is not fitted. Call fit(df) first.")

        needed = list(set(self.feature_cols + [self.target_cols, self.cap_cols]))
        self.column_checker(df, needed, "diagnostics()")

        d = df.dropna(subset=needed).copy()
        X = d[self.feature_cols]
        y = d[self.target_cols].astype(float)
        yhat = self.perf_model.predict(X)

        out = {"perf_r2": float(r2_score(y, yhat))}


        if self.pay_curve_degree == 1:
            lr = self.pay_model.named_steps["model"]
            out["pay_curve_slope"] = float(lr.coef_[0])
            out["pay_curve_intercept"] = float(lr.intercept_)
        else:
            out["pay_curve_degree"] = self.pay_curve_degree

        return out

    def top_value(self, scored_df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
        """Return top N value QBs (highest value_over_pay)."""
        cols = []
        if self.id_cols:
            cols += [c for c in self.id_cols if c in scored_df.columns]
        cols += [
            self.cap_cols, "pred_success_rate", "expected_success_given_cap",
            "value_over_pay", "value_score_100", "value_rank"
        ]
        cols = [c for c in cols if c in scored_df.columns]
        return scored_df.sort_values("value_over_pay", ascending=False)[cols].head(n)



    