"""
Data Loader & Preprocessing Utility
Tourism Experience Analytics
"""

import pandas as pd
import numpy as np
import os
import streamlit as st

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


@st.cache_data(show_spinner=False)
def load_all_data():
    """Load and merge all datasets into a master DataFrame."""
    transaction = pd.read_excel(os.path.join(DATA_DIR, "Transaction.xlsx"))
    user        = pd.read_excel(os.path.join(DATA_DIR, "User.xlsx"))
    city        = pd.read_excel(os.path.join(DATA_DIR, "City.xlsx"))
    country     = pd.read_excel(os.path.join(DATA_DIR, "Country.xlsx"))
    region      = pd.read_excel(os.path.join(DATA_DIR, "Region.xlsx"))
    continent   = pd.read_excel(os.path.join(DATA_DIR, "Continent.xlsx"))
    atype       = pd.read_excel(os.path.join(DATA_DIR, "Type.xlsx"))
    mode        = pd.read_excel(os.path.join(DATA_DIR, "Mode.xlsx"))
    item        = pd.read_excel(os.path.join(DATA_DIR, "Updated_Item.xlsx"))

    # --- Clean ---
    city      = city[city["CityId"] != 0]
    country   = country[country["CountryId"] != 0]
    region    = region[region["RegionId"] != 0]
    continent = continent[continent["ContinentId"] != 0]
    mode      = mode[mode["VisitModeId"] != 0]

    user.fillna(0, inplace=True)
    user = user.astype(int)

    transaction = transaction[transaction["VisitMode"] != 0]
    transaction = transaction[transaction["Rating"] > 0]

    # --- Merge ---
    df = transaction.copy()
    df = df.merge(
        mode.rename(columns={"VisitModeId": "VisitMode", "VisitMode": "VisitModeName"}),
        on="VisitMode", how="left")

    df = df.merge(user, on="UserId", how="left")

    # Merge city — keep original CityId column intact for ML features
    city_for_user = city.rename(columns={
        "CityName": "UserCityName",
        "CountryId": "UserCountryId"
    })
    df = df.merge(city_for_user, on="CityId", how="left")

    df = df.merge(
        country.rename(columns={"CountryId": "UserCountryId", "Country": "UserCountry", "RegionId": "UserRegionId"}),
        on="UserCountryId", how="left")
    df = df.merge(
        region.rename(columns={"RegionId": "UserRegionId", "Region": "UserRegion", "ContinentId": "UserContinentId"}),
        on="UserRegionId", how="left")
    df = df.merge(
        continent.rename(columns={"ContinentId": "UserContinentId", "Continent": "UserContinent"}),
        on="UserContinentId", how="left")

    # Merge attraction info
    attraction_city = city.rename(columns={
        "CityId": "AttractionCityId",
        "CityName": "AttractionCity",
        "CountryId": "AttractionCountryId"
    })
    item2 = item.merge(attraction_city, on="AttractionCityId", how="left")
    attraction_country = country.rename(columns={
        "CountryId": "AttractionCountryId",
        "Country": "AttractionCountry",
        "RegionId": "AttractionRegionId"
    })
    item2 = item2.merge(attraction_country, on="AttractionCountryId", how="left")
    item2 = item2.merge(atype, on="AttractionTypeId", how="left")

    df = df.merge(item2, on="AttractionId", how="left")

    # CityId is still present and is used by ML models as a numeric user feature
    # Also expose it as UserCityId for display convenience
    if "CityId" in df.columns:
        df["UserCityId"] = df["CityId"]

    return df, item2, mode, atype, continent, region, country, city, user, transaction


@st.cache_data(show_spinner=False)
def get_master_df():
    return load_all_data()[0]


@st.cache_data(show_spinner=False)
def get_lookup_tables():
    _, item, mode, atype, continent, region, country, city, user, transaction = load_all_data()
    return {
        "item": item,
        "mode": mode,
        "atype": atype,
        "continent": continent,
        "region": region,
        "country": country,
        "city": city,
        "user": user,
        "transaction": transaction,
    }
