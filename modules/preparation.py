import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42


def read_raw(path):
    return pd.read_csv(path, sep=";", encoding="utf-8", dtype="string", keep_default_na=False)

NUMERIC = ["year_built", "floors_total", "floor", "total_area", "living_area",
           "kitchen_area", "ceiling_height", "balcony", "metro_distance_m",
           "distance_to_center_km", "photos_count", "owner_rating", "max_tenants"]


def as_number(series):
    text = series.astype("string").str.replace(r"\s+", "", regex=True)
    return pd.to_numeric(text.str.replace(",", ".", regex=False), errors="coerce").astype(float)


def parse_fields(frame):
    x = frame.drop(columns="listing_id").copy()
    for col in NUMERIC:
        x[col] = as_number(x[col])
    dates = pd.to_datetime(x.pop("publication_date"), format="%d.%m.%Y", errors="coerce")
    x["days_since_sep_1"] = (dates - pd.Timestamp("2026-09-01")).dt.days.astype(float)
    for col in x.columns.difference(NUMERIC + ["days_since_sep_1"]):
        values = x[col].astype("string").str.strip().replace("", pd.NA)
        x[col] = values.to_numpy(dtype=object, na_value=np.nan)
    return x


def normalize_districts(frame):
    x = frame.copy()
    names = x["district"].str.lower().str.replace("c", "с", regex=False).str.removesuffix(" р-н")
    x["district"] = names.replace({
        "ж/д": "железнодорожный", "ж/д район": "железнодорожный",
        "ленинскийй": "ленинский", "лесной мкр.": "лесной", "пром.": "промышленный",
        "центр.": "центральный", "зареченский": "заречный",
        "перво-майский": "первомайский", "кировскии": "кировский",
    }).str.capitalize()
    return x


def check_values(frame):
    x = frame.copy()
    # При ошибке масштаба в 10 раз жилая площадь занимает 4–8% общей.
    share = x["living_area"] / x["total_area"].where(x["total_area"] > 0)
    wrong_scale = (x["total_area"] > 200) & share.between(0.04, 0.08)
    # Для однокомнатных без жилой площади проверяем долю кухни после деления.
    kitchen_share_after = 10 * x["kitchen_area"] / x["total_area"].where(x["total_area"] > 0)
    kitchen_check = (
        x["rooms"].eq("1") & x["living_area"].isna()
        & x["total_area"].gt(200) & kitchen_share_after.between(0.150, 0.411)
    )
    studio_check = (
        x["rooms"].eq("студия") & x["total_area"].gt(200)
        & x["living_area"].isna() & x["kitchen_area"].isna()
    )
    wrong_scale = wrong_scale | kitchen_check | studio_check
    x.loc[wrong_scale, "total_area"] = x.loc[wrong_scale, "total_area"] / 10
    x.loc[x["metro_distance_m"] == 99999, "metro_distance_m"] = np.nan
    x.loc[x["floor"] > x["floors_total"], "floor"] = np.nan
    areas = x[["living_area", "kitchen_area", "total_area"]]
    conflict = (areas.living_area + areas.kitchen_area).round(2) > areas.total_area
    x["area_conflict"] = conflict.astype(float).where(areas.notna().all(axis=1))
    return x


def numeric_branch():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])


def categorical_branch():
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="не указано")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])


def select_features(frame, selected):
    optional = ["days_since_sep_1", "area_conflict"]
    return frame.drop(columns=[col for col in optional if col not in selected])


class RoomArea(TransformerMixin, BaseEstimator):
    def __init__(self, mode="relative"):
        self.mode = mode

    def fit(self, X, y=None):
        groups = X.groupby("rooms")["total_area"]
        self.medians_ = groups.median()
        self.global_median_ = X["total_area"].median()
        q1 = groups.quantile(0.25)
        q3 = groups.quantile(0.75)
        self.upper_ = q3 + 3 * (q3 - q1)
        return self

    def replacement_mask(self, X):
        return X["living_area"].isna() & (X["total_area"] > X["rooms"].map(self.upper_))

    def transform(self, X):
        x = X.copy()
        median = x["rooms"].map(self.medians_).fillna(self.global_median_)
        if self.mode == "relative":
            x["area_relative_to_rooms"] = x["total_area"] / median
        elif self.mode == "replace":
            mask = self.replacement_mask(x)
            x.loc[mask, "total_area"] = median[mask]
            x["area_replaced"] = mask.astype(float)
        else:
            raise ValueError(f"unknown area mode: {self.mode}")
        return x


class RentInteractions(TransformerMixin, BaseEstimator):
    categories = ["district", "renovation", "furniture"]

    def fit(self, X, y=None):
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.encoder_.fit(X[self.categories].fillna("не указано"))
        self.area_median_ = X["total_area"].median()
        return self

    def transform(self, X):
        categories = self.encoder_.transform(X[self.categories].fillna("не указано"))
        area = X["total_area"].fillna(self.area_median_).to_numpy() / 50
        designer = X["renovation"].eq("дизайнерский")
        central = X["district"].eq("Центральный") & designer
        october = X["district"].eq("Октябрьский") & designer
        return np.column_stack([categories * area[:, None], central, october])

    def get_feature_names_out(self, input_features=None):
        names = self.encoder_.get_feature_names_out(self.categories)
        return np.array([*("area_x_" + names), "central_designer", "october_designer"])


def make_preprocessor(selected=(), room_area="base"):
    columns = ColumnTransformer([
        ("numeric", numeric_branch(), make_column_selector(dtype_include=np.number)),
        ("category", categorical_branch(), make_column_selector(dtype_exclude=np.number)),
    ], verbose_feature_names_out=False)
    return Pipeline([
        ("types", FunctionTransformer(parse_fields)),
        ("districts", FunctionTransformer(normalize_districts)),
        ("values", FunctionTransformer(check_values)),
        ("features", FunctionTransformer(select_features, kw_args={"selected": selected})),
        ("room_area", "passthrough" if room_area == "base" else RoomArea(room_area)),
        ("columns", columns),
    ])
