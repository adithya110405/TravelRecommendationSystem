"""
📊 Exploratory Data Analysis Page
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from utils.data_loader import get_master_df, get_lookup_tables
from utils.charts import (rating_by_mode, attraction_type_analysis,
                           top_attractions_bar, TEMPLATE, PALETTE)
from utils.ml_models import get_popular_attractions


def render():
    st.markdown("## 📊 Exploratory Data Analysis")
    st.markdown("Deep-dive into tourism patterns, user demographics, and attraction insights.")

    with st.spinner("Loading data..."):
        df = get_master_df()
        tables = get_lookup_tables()

    item_df = tables["item"]
    mode_df = tables["mode"]

    # ── Filters ──────────────────────────────────────────────
    with st.expander("🔍 Filter Data", expanded=False):
        col1, col2, col3 = st.columns(3)
        years = sorted(df["VisitYear"].dropna().unique())
        sel_years = col1.multiselect("Year", years, default=years[-3:] if len(years) >= 3 else years)
        all_types = sorted(df["AttractionType"].dropna().unique()) if "AttractionType" in df.columns else []
        sel_types = col2.multiselect("Attraction Type", all_types, default=[])
        all_cont = sorted(df["UserContinent"].dropna().unique()) if "UserContinent" in df.columns else []
        sel_cont = col3.multiselect("Continent (Users)", all_cont, default=[])

    filt = df.copy()
    if sel_years:
        filt = filt[filt["VisitYear"].isin(sel_years)]
    if sel_types:
        filt = filt[filt["AttractionType"].isin(sel_types)]
    if sel_cont:
        filt = filt[filt["UserContinent"].isin(sel_cont)]

    st.info(f"📌 Showing **{len(filt):,}** records after filters")

    # ── Tab layout ────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🌍 Demographics", "🏛️ Attractions", "📅 Time Trends",
        "⭐ Ratings", "🔗 Correlations"
    ])

    with tab1:
        st.subheader("User Geographic Distribution")
        c1, c2 = st.columns(2)
        with c1:
            if "UserContinent" in filt.columns:
                vc = filt["UserContinent"].value_counts().reset_index()
                vc.columns = ["Continent","Count"]
                fig = px.bar(vc, x="Continent", y="Count", color="Continent",
                             color_discrete_sequence=PALETTE,
                             title="Users by Continent", template=TEMPLATE)
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            if "UserCountry" in filt.columns:
                vc = filt["UserCountry"].value_counts().head(15).reset_index()
                vc.columns = ["Country","Count"]
                fig = px.bar(vc, x="Count", y="Country", orientation="h",
                             color="Count", color_continuous_scale="Viridis",
                             title="Top 15 User Countries", template=TEMPLATE)
                st.plotly_chart(fig, use_container_width=True)

        if "UserRegion" in filt.columns:
            vc = filt["UserRegion"].value_counts().head(20).reset_index()
            vc.columns = ["Region","Count"]
            fig = px.treemap(vc, path=["Region"], values="Count",
                             color="Count", color_continuous_scale="RdBu",
                             title="User Distribution by Region")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Attraction Insights")
        top_n = st.slider("Top N Attractions", 5, 30, 15)
        popular = get_popular_attractions(filt, item_df, top_n=top_n)
        st.plotly_chart(top_attractions_bar(popular, top_n), use_container_width=True)

        st.markdown("---")
        fig2 = attraction_type_analysis(filt, item_df)
        if fig2:
            st.plotly_chart(fig2, use_container_width=True)

        if "AttractionCountry" in filt.columns:
            st.subheader("Top Destination Countries")
            vc = filt["AttractionCountry"].value_counts().head(20).reset_index()
            vc.columns = ["Country","Visits"]
            fig = px.bar(vc, x="Country", y="Visits", color="Visits",
                         color_continuous_scale="Sunset",
                         title="Top 20 Destination Countries", template=TEMPLATE)
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Temporal Analysis")
        c1, c2 = st.columns(2)
        with c1:
            year_agg = filt.groupby("VisitYear").agg(
                Visits=("TransactionId","count"),
                AvgRating=("Rating","mean")
            ).reset_index()
            fig = px.line(year_agg, x="VisitYear", y="Visits", markers=True,
                          title="Visits per Year", template=TEMPLATE,
                          color_discrete_sequence=["#6C63FF"])
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            month_map = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                         7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
            month_agg = filt.groupby("VisitMonth").size().reset_index(name="Visits")
            month_agg["Month"] = month_agg["VisitMonth"].map(month_map)
            fig = px.bar(month_agg, x="Month", y="Visits", color="Visits",
                         color_continuous_scale="Plasma",
                         title="Visits by Month", template=TEMPLATE)
            st.plotly_chart(fig, use_container_width=True)

        # Heatmap: Year x Month
        hm = filt.groupby(["VisitYear","VisitMonth"]).size().unstack(fill_value=0)
        hm.columns = [month_map.get(c,c) for c in hm.columns]
        fig = px.imshow(hm, color_continuous_scale="Viridis",
                        title="Heatmap: Visits by Year & Month", template=TEMPLATE,
                        labels=dict(color="Visits"))
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.subheader("Rating Analysis")
        c1, c2 = st.columns(2)
        with c1:
            fig = rating_by_mode(filt, mode_df)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            if "AttractionType" in filt.columns:
                agg = filt.groupby("AttractionType")["Rating"].mean().sort_values(ascending=False).reset_index()
                agg.columns = ["AttractionType","AvgRating"]
                fig = px.bar(agg, x="AvgRating", y="AttractionType", orientation="h",
                             color="AvgRating", color_continuous_scale="RdYlGn",
                             title="Avg Rating by Attraction Type", template=TEMPLATE)
                st.plotly_chart(fig, use_container_width=True)

        if "UserCountry" in filt.columns:
            top10c = filt["UserCountry"].value_counts().head(10).index
            agg2 = filt[filt["UserCountry"].isin(top10c)].groupby("UserCountry")["Rating"].mean().reset_index()
            agg2.columns = ["Country","AvgRating"]
            fig = px.bar(agg2.sort_values("AvgRating", ascending=False),
                         x="Country", y="AvgRating", color="AvgRating",
                         color_continuous_scale="Blues",
                         title="Avg Rating by Top User Countries", template=TEMPLATE)
            st.plotly_chart(fig, use_container_width=True)

    with tab5:
        st.subheader("Correlation Analysis")
        num_cols = ["VisitYear", "VisitMonth", "VisitMode", "AttractionId",
                    "AttractionTypeId", "ContinentId", "RegionId", "CountryId", "Rating"]
        avail = [c for c in num_cols if c in filt.columns]
        corr = filt[avail].corr()
        fig = px.imshow(corr, color_continuous_scale="RdBu_r",
                        title="Feature Correlation Matrix", template=TEMPLATE,
                        zmin=-1, zmax=1, text_auto=True)
        st.plotly_chart(fig, use_container_width=True)
