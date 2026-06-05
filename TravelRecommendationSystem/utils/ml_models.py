"""
ML Models: Regression, Classification, Recommendation
Tourism Experience Analytics
"""

import pandas as pd
import numpy as np
import os
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             mean_squared_error, r2_score, f1_score)
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import csr_matrix
import pickle, warnings
warnings.filterwarnings("ignore")

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Canonical feature list — CityId is the city column name kept from the raw merge
FEATURE_COLS = ["VisitYear", "VisitMonth", "AttractionId", "AttractionTypeId",
                "ContinentId", "RegionId", "CountryId", "CityId"]


def prepare_features(df):
    """Extract feature matrix X and targets from master df."""
    needed = FEATURE_COLS + ["VisitMode", "Rating"]
    avail = [c for c in needed if c in df.columns]
    sub = df[avail].dropna()

    feat_cols = [c for c in FEATURE_COLS if c in sub.columns]
    X        = sub[feat_cols].copy()
    y_rating = sub["Rating"]
    y_mode   = sub["VisitMode"]
    return X, y_rating, y_mode, feat_cols


# ── REGRESSION ────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def train_regression_model(df):
    model_path = os.path.join(MODELS_DIR, "regression_rf.pkl")
    X, y_rating, _, feat_cols = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_rating, test_size=0.2, random_state=42)

    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    else:
        model = RandomForestRegressor(n_estimators=100, max_depth=12,
                                       random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

    y_pred = model.predict(X_test)
    mse  = mean_squared_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    rmse = np.sqrt(mse)
    fi   = pd.Series(model.feature_importances_, index=feat_cols).sort_values(ascending=False)
    return model, {"MSE": round(mse,4), "RMSE": round(rmse,4), "R2": round(r2,4)}, fi, feat_cols


def predict_rating(model, feature_cols, visit_year, visit_month,
                   attraction_id, attraction_type_id,
                   continent_id, region_id, country_id, city_id):
    """Build input row using only the columns the model was trained on."""
    all_vals = {
        "VisitYear":        visit_year,
        "VisitMonth":       visit_month,
        "AttractionId":     attraction_id,
        "AttractionTypeId": attraction_type_id,
        "ContinentId":      continent_id,
        "RegionId":         region_id,
        "CountryId":        country_id,
        "CityId":           city_id,
    }
    # Only include columns the model actually saw during training
    row = {c: all_vals[c] for c in feature_cols if c in all_vals}
    inp  = pd.DataFrame([row])[feature_cols]
    pred = model.predict(inp)[0]
    return round(float(np.clip(pred, 1, 5)), 2)


# ── CLASSIFICATION ────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def train_classification_model(df):
    rf_path = os.path.join(MODELS_DIR, "classification_rf.pkl")
    gb_path = os.path.join(MODELS_DIR, "classification_gb.pkl")

    X, _, y_mode, feat_cols = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_mode, test_size=0.2, random_state=42, stratify=y_mode)

    if os.path.exists(rf_path):
        with open(rf_path, "rb") as f: rf = pickle.load(f)
    else:
        rf = RandomForestClassifier(n_estimators=150, max_depth=15,
                                     random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        with open(rf_path, "wb") as f: pickle.dump(rf, f)

    if os.path.exists(gb_path):
        with open(gb_path, "rb") as f: gb = pickle.load(f)
    else:
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=6, random_state=42)
        gb.fit(X_train, y_train)
        with open(gb_path, "wb") as f: pickle.dump(gb, f)

    rf_pred = rf.predict(X_test)
    gb_pred = gb.predict(X_test)
    rf_acc  = accuracy_score(y_test, rf_pred)
    gb_acc  = accuracy_score(y_test, gb_pred)
    rf_f1   = f1_score(y_test, rf_pred, average="weighted")
    gb_f1   = f1_score(y_test, gb_pred, average="weighted")

    best      = rf if rf_acc >= gb_acc else gb
    best_pred = rf_pred if rf_acc >= gb_acc else gb_pred

    report     = classification_report(y_test, best_pred, output_dict=True)
    comparison = pd.DataFrame({
        "Model":    ["Random Forest", "Gradient Boosting"],
        "Accuracy": [round(rf_acc,4), round(gb_acc,4)],
        "F1-Score": [round(rf_f1,4),  round(gb_f1,4)],
    })
    fi = pd.Series(best.feature_importances_, index=feat_cols).sort_values(ascending=False)
    return best, report, comparison, fi, feat_cols


def predict_visit_mode(model, feature_cols, mode_df,
                        visit_year, visit_month, attraction_id,
                        attraction_type_id, continent_id,
                        region_id, country_id, city_id):
    all_vals = {
        "VisitYear":        visit_year,
        "VisitMonth":       visit_month,
        "AttractionId":     attraction_id,
        "AttractionTypeId": attraction_type_id,
        "ContinentId":      continent_id,
        "RegionId":         region_id,
        "CountryId":        country_id,
        "CityId":           city_id,
    }
    row  = {c: all_vals[c] for c in feature_cols if c in all_vals}
    inp  = pd.DataFrame([row])[feature_cols]

    pred_id  = model.predict(inp)[0]
    proba    = model.predict_proba(inp)[0]
    classes  = model.classes_

    mode_map  = dict(zip(mode_df["VisitModeId"], mode_df["VisitMode"]))
    pred_name = mode_map.get(pred_id, str(pred_id))
    proba_df  = pd.DataFrame({
        "VisitMode":   [mode_map.get(c, str(c)) for c in classes],
        "Probability": proba,
    }).sort_values("Probability", ascending=False)
    return pred_name, proba_df


# ── RECOMMENDATION ────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def build_recommendation_model(df, n_components=50):
    matrix        = df.pivot_table(index="UserId", columns="AttractionId",
                                    values="Rating", aggfunc="mean")
    matrix_filled = matrix.fillna(0)
    sparse        = csr_matrix(matrix_filled.values)
    svd           = TruncatedSVD(n_components=min(n_components, sparse.shape[1]-1),
                                  random_state=42)
    user_factors  = svd.fit_transform(sparse)
    item_factors  = svd.components_
    return {
        "matrix":        matrix,
        "matrix_filled": matrix_filled,
        "user_factors":  user_factors,
        "item_factors":  item_factors,
        "svd":           svd,
        "user_ids":      matrix_filled.index.tolist(),
        "attraction_ids":matrix_filled.columns.tolist(),
    }


def recommend_for_user(rec_model, item_df, user_id, top_n=10,
                        filter_type=None, filter_country=None):
    user_ids      = rec_model["user_ids"]
    attraction_ids= rec_model["attraction_ids"]
    matrix        = rec_model["matrix"]
    user_factors  = rec_model["user_factors"]
    item_factors  = rec_model["item_factors"]

    if user_id not in user_ids:
        return None, "User not found in history."

    user_idx         = user_ids.index(user_id)
    scores           = user_factors[user_idx] @ item_factors
    already_visited  = matrix.loc[user_id].dropna().index.tolist()

    recs = pd.DataFrame({"AttractionId": attraction_ids, "PredictedScore": scores})
    recs = recs[~recs["AttractionId"].isin(already_visited)]
    recs = recs.merge(item_df, on="AttractionId", how="left")

    if filter_type:
        recs = recs[recs["AttractionType"] == filter_type]
    if filter_country:
        recs = recs[recs["AttractionCountry"] == filter_country]

    return recs.sort_values("PredictedScore", ascending=False).head(top_n), None


def recommend_content_based(item_df, df, attraction_id, top_n=10):
    target = item_df[item_df["AttractionId"] == attraction_id]
    if target.empty:
        return None
    target_type  = target["AttractionTypeId"].values[0]
    avg_ratings  = df.groupby("AttractionId")["Rating"].mean().reset_index()
    avg_ratings.columns = ["AttractionId","AvgRating"]
    visit_counts = df.groupby("AttractionId")["TransactionId"].count().reset_index()
    visit_counts.columns = ["AttractionId","VisitCount"]

    candidates = item_df[
        (item_df["AttractionTypeId"] == target_type) &
        (item_df["AttractionId"] != attraction_id)
    ].copy()
    candidates = candidates.merge(avg_ratings, on="AttractionId", how="left")
    candidates = candidates.merge(visit_counts, on="AttractionId", how="left")
    candidates["Score"] = (
        candidates["AvgRating"].fillna(3) * 0.6 +
        candidates["VisitCount"].fillna(0).rank(pct=True) * 0.4
    )
    return candidates.sort_values("Score", ascending=False).head(top_n)


def get_popular_attractions(df, item_df, top_n=10, filter_type=None,
                             filter_country=None, min_visits=5):
    agg = df.groupby("AttractionId").agg(
        VisitCount=("TransactionId","count"),
        AvgRating=("Rating","mean"),
    ).reset_index()
    agg = agg[agg["VisitCount"] >= min_visits]
    agg["PopularityScore"] = (
        agg["VisitCount"].rank(pct=True) * 0.5 +
        agg["AvgRating"].rank(pct=True) * 0.5
    )
    result = agg.merge(item_df, on="AttractionId", how="left")
    if filter_type:
        result = result[result["AttractionType"] == filter_type]
    if filter_country:
        result = result[result["AttractionCountry"] == filter_country]
    return result.sort_values("PopularityScore", ascending=False).head(top_n)
