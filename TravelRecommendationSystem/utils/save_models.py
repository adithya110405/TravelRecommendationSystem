"""
Save trained ML models to disk for faster reloads.
Run once: python utils/save_models.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pickle
from utils.data_loader import get_master_df
from utils.ml_models import (train_regression_model, train_classification_model,
                               build_recommendation_model)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

print("Loading data...")
import streamlit as st

# Bypass streamlit cache for standalone run
import pandas as pd
import numpy as np

base = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

transaction = pd.read_excel(os.path.join(base, "Transaction.xlsx"))
user        = pd.read_excel(os.path.join(base, "User.xlsx"))
city        = pd.read_excel(os.path.join(base, "City.xlsx"))
country     = pd.read_excel(os.path.join(base, "Country.xlsx"))
region      = pd.read_excel(os.path.join(base, "Region.xlsx"))
continent   = pd.read_excel(os.path.join(base, "Continent.xlsx"))
atype       = pd.read_excel(os.path.join(base, "Type.xlsx"))
mode        = pd.read_excel(os.path.join(base, "Mode.xlsx"))
item        = pd.read_excel(os.path.join(base, "Updated_Item.xlsx"))

city      = city[city["CityId"] != 0]
country   = country[country["CountryId"] != 0]
region    = region[region["RegionId"] != 0]
continent = continent[continent["ContinentId"] != 0]
mode      = mode[mode["VisitModeId"] != 0]
user.fillna(0, inplace=True); user = user.astype(int)
transaction = transaction[(transaction["VisitMode"] != 0) & (transaction["Rating"] > 0)]

df = transaction.copy()
df = df.merge(mode.rename(columns={"VisitModeId":"VisitMode","VisitMode":"VisitModeName"}), on="VisitMode", how="left")
df = df.merge(user, on="UserId", how="left")
city2 = city.rename(columns={"CityName":"UserCityName","CountryId":"UserCountryId"})
df = df.merge(city2, left_on="CityId", right_on="CityId", how="left")
country2 = country.rename(columns={"CountryId":"UserCountryId","Country":"UserCountry","RegionId":"UserRegionId"})
df = df.merge(country2, on="UserCountryId", how="left")
region2 = region.rename(columns={"RegionId":"UserRegionId","Region":"UserRegion","ContinentId":"UserContinentId"})
df = df.merge(region2, on="UserRegionId", how="left")
continent2 = continent.rename(columns={"ContinentId":"UserContinentId","Continent":"UserContinent"})
df = df.merge(continent2, on="UserContinentId", how="left")
ac = city.rename(columns={"CityId":"AttractionCityId","CityName":"AttractionCity","CountryId":"AttractionCountryId"})
item2 = item.merge(ac, on="AttractionCityId", how="left")
acnt = country.rename(columns={"CountryId":"AttractionCountryId","Country":"AttractionCountry","RegionId":"AttractionRegionId"})
item2 = item2.merge(acnt, on="AttractionCountryId", how="left")
item2 = item2.merge(atype, on="AttractionTypeId", how="left")
df = df.merge(item2, on="AttractionId", how="left")
df.rename(columns={"CityId":"UserCityId"}, inplace=True)

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
import warnings; warnings.filterwarnings("ignore")

cols = ["VisitYear","VisitMonth","AttractionId","AttractionTypeId","ContinentId","RegionId","CountryId","UserCityId","VisitMode","Rating"]
avail = [c for c in cols if c in df.columns]
sub = df[avail].dropna()
X = sub[["VisitYear","VisitMonth","AttractionId","AttractionTypeId","ContinentId","RegionId","CountryId","UserCityId"]]
y_rating = sub["Rating"]
y_mode   = sub["VisitMode"]

print("Training regression model...")
X_tr, X_te, yr_tr, yr_te = train_test_split(X, y_rating, test_size=0.2, random_state=42)
reg = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
reg.fit(X_tr, yr_tr)
y_pred = reg.predict(X_te)
import numpy as np
print(f"  R2={r2_score(yr_te,y_pred):.4f}  RMSE={np.sqrt(mean_squared_error(yr_te,y_pred)):.4f}")
with open(os.path.join(MODELS_DIR, "regression_model.pkl"), "wb") as f:
    pickle.dump(reg, f)

print("Training classification model...")
X_tr2, X_te2, ym_tr, ym_te = train_test_split(X, y_mode, test_size=0.2, random_state=42, stratify=y_mode)
clf = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
clf.fit(X_tr2, ym_tr)
print(f"  Accuracy={accuracy_score(ym_te, clf.predict(X_te2)):.4f}")
with open(os.path.join(MODELS_DIR, "classification_model.pkl"), "wb") as f:
    pickle.dump(clf, f)

print("✅ Models saved to models/ folder!")
print("Files:", os.listdir(MODELS_DIR))
