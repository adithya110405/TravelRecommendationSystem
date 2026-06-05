# Trained Models

This folder stores cached/serialized ML models after first run.

## Models Used

| Model | Task | Algorithm |
|---|---|---|
| Rating Predictor | Regression | Random Forest Regressor (100 trees, depth 12) |
| Visit Mode Classifier | Classification | Random Forest + Gradient Boosting (best selected) |
| Recommendation Engine | Collaborative Filtering | TruncatedSVD (50 components) |
| Content Recommender | Content-Based | Type + Popularity Scoring |

Models are trained live on app startup and cached via `@st.cache_resource`.
To persist models to disk, run: `python utils/save_models.py`
