import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm",
]

WIND_DIR_COLS = ["WindGustDir", "WindDir9am", "WindDir3pm"]

COMPASS_TO_DEG = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}

CONTINUOUS_COLS = [
    "MinTemp", "MaxTemp", "Sunshine",
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm",
    "Log1p_Rainfall", "Log1p_Evaporation",
    "Diurnal_Temp_Range", "Temp_diff", "Humidity_diff", "Pressure_diff",
]

CYCLICAL_COLS = [
    "DayOfYear_sin", "DayOfYear_cos",
    "WindGustDir_sin", "WindGustDir_cos",
    "WindDir9am_sin", "WindDir9am_cos",
    "WindDir3pm_sin", "WindDir3pm_cos",
]

CAT_COLS = ["Location", "RainToday"]


class WeatherDomainCleanerAndImputer(BaseEstimator, TransformerMixin):
    """Cap Cloud oktas to [0, 8] and fit train-only station -> global median imputation."""

    def __init__(self, num_cols=None):
        self.num_cols = num_cols

    def _cap_cloud_oktas(self, df):
        for cloud_col in ("Cloud9am", "Cloud3pm"):
            if cloud_col in df.columns:
                df[cloud_col] = df[cloud_col].clip(lower=0.0, upper=8.0)
        return df

    def fit(self, X, y=None):
        cols = self.num_cols if self.num_cols is not None else NUM_COLS
        self.num_cols_ = list(cols)

        df = self._cap_cloud_oktas(X.copy())
        self.station_medians_ = df.groupby("Location")[self.num_cols_].median()
        self.global_medians_ = df[self.num_cols_].median()
        return self

    def transform(self, X):
        df = self._cap_cloud_oktas(X.copy())
        for col in self.num_cols_:
            station_fill = df["Location"].map(self.station_medians_[col])
            df[col] = df[col].fillna(station_fill).fillna(self.global_medians_[col])
        return df


class WeatherFeatureEngineer(BaseEstimator, TransformerMixin):
    """Post-imputation log1p replacement, intra-day trajectories, cyclical angles & explicit RainToday."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        # 1. Replace severely right-skewed raw sensors with log1p transforms
        df["Log1p_Rainfall"] = np.log1p(np.clip(df["Rainfall"], 0.0, None))
        df["Log1p_Evaporation"] = np.log1p(np.clip(df["Evaporation"], 0.0, None))

        # 2. Intra-day trajectories & diurnal temperature range (computed after imputation)
        df["Diurnal_Temp_Range"] = df["MaxTemp"] - df["MinTemp"]
        df["Temp_diff"] = df["Temp3pm"] - df["Temp9am"]
        df["Humidity_diff"] = df["Humidity3pm"] - df["Humidity9am"]
        df["Pressure_diff"] = df["Pressure3pm"] - df["Pressure9am"]

        # 3. Cyclical DayOfYear seasonality
        dates = pd.to_datetime(df["Date"])
        day_of_year = dates.dt.dayofyear
        df["DayOfYear_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
        df["DayOfYear_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)

        # 4. Cyclical wind directions (missing -> (0.0, 0.0) center of unit circle)
        for col in WIND_DIR_COLS:
            radians = np.deg2rad(df[col].map(COMPASS_TO_DEG))
            df[f"{col}_sin"] = np.sin(radians).fillna(0.0)
            df[f"{col}_cos"] = np.cos(radians).fillna(0.0)

        # 5. Explicit informative missingness category for RainToday
        df["RainToday"] = df["RainToday"].fillna("Missing").astype(str)

        # 6. Drop raw replaced / decomposed columns
        drop_cols = ["Rainfall", "Evaporation", "Date"] + WIND_DIR_COLS
        df = df.drop(columns=drop_cols)
        return df


def build_weather_preprocessor():
    column_transformer = ColumnTransformer(
        transformers=[
            ("num_scale", StandardScaler(), CONTINUOUS_COLS),
            ("cyc_pass", "passthrough", CYCLICAL_COLS),
            (
                "cat_ohe",
                OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
                CAT_COLS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    column_transformer.set_output(transform="pandas")

    return Pipeline(
        steps=[
            ("cleaner_imputer", WeatherDomainCleanerAndImputer(num_cols=NUM_COLS)),
            ("feature_engineer", WeatherFeatureEngineer()),
            ("encoder_scaler", column_transformer),
        ]
    )