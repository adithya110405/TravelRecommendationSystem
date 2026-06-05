"""
🗄️ Data Explorer Page – Browse & Download Dataset
"""

import streamlit as st
import pandas as pd
from utils.data_loader import get_master_df, get_lookup_tables
import io


def render():
    st.markdown("## 🗄️ Data Explorer")
    st.markdown("Browse, filter, and download the tourism dataset.")

    with st.spinner("Loading data..."):
        df = get_master_df()
        tables = get_lookup_tables()

    tab1, tab2 = st.tabs(["📋 Master Dataset", "📚 Lookup Tables"])

    with tab1:
        st.subheader("Master Dataset")
        st.info(f"Shape: **{df.shape[0]:,} rows × {df.shape[1]} columns**")

        col1, col2, col3, col4 = st.columns(4)
        filter_year = col1.multiselect("Year", sorted(df["VisitYear"].dropna().unique()))
        filter_mode = col2.multiselect("Visit Mode",
                                       sorted(df["VisitModeName"].dropna().unique()) if "VisitModeName" in df.columns else [])
        filter_type = col3.multiselect("Attraction Type",
                                       sorted(df["AttractionType"].dropna().unique()) if "AttractionType" in df.columns else [])
        filter_rating = col4.slider("Min Rating", 1.0, 5.0, 1.0, 0.5)

        filt = df.copy()
        if filter_year: filt = filt[filt["VisitYear"].isin(filter_year)]
        if filter_mode: filt = filt[filt["VisitModeName"].isin(filter_mode)]
        if filter_type: filt = filt[filt["AttractionType"].isin(filter_type)]
        filt = filt[filt["Rating"] >= filter_rating]

        st.info(f"Filtered: **{len(filt):,} rows**")

        display_cols = [c for c in ["TransactionId","UserId","VisitYear","VisitMonth",
                                     "VisitModeName","Attraction","AttractionType",
                                     "AttractionCity","AttractionCountry",
                                     "UserCountry","UserContinent","Rating"] if c in filt.columns]
        st.dataframe(filt[display_cols].head(500), use_container_width=True)

        # Download
        csv = filt[display_cols].to_csv(index=False)
        st.download_button("⬇️ Download Filtered Data (CSV)", csv,
                           "tourism_filtered.csv", "text/csv", use_container_width=True)

    with tab2:
        table_names = {
            "Transactions": tables["transaction"],
            "Users": tables["user"],
            "Attractions (Items)": tables["item"],
            "Visit Modes": tables["mode"],
            "Attraction Types": tables["atype"],
            "Continents": tables["continent"],
            "Regions": tables["region"],
            "Countries": tables["country"],
            "Cities": tables["city"],
        }
        sel = st.selectbox("Select Table", list(table_names.keys()))
        tbl = table_names[sel]
        st.info(f"Shape: **{tbl.shape[0]:,} rows × {tbl.shape[1]} columns**")
        st.dataframe(tbl, use_container_width=True)

        csv2 = tbl.to_csv(index=False)
        st.download_button(f"⬇️ Download {sel} (CSV)", csv2,
                           f"{sel.replace(' ','_')}.csv", "text/csv", use_container_width=True)
