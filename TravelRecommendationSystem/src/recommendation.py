"""
🌟 Recommendation System Page
"""

import streamlit as st
import pandas as pd
from utils.data_loader import get_master_df, get_lookup_tables
from utils.ml_models import (build_recommendation_model, recommend_for_user,
                              recommend_content_based, get_popular_attractions)
from utils.charts import recommendation_card_html, top_attractions_bar, TEMPLATE
import plotly.express as px


def render():
    st.markdown("## 🌟 Personalized Travel Recommendations")
    st.markdown("Discover attractions tailored to your preferences using AI-powered collaborative and content-based filtering.")

    with st.spinner("Building recommendation engine..."):
        df = get_master_df()
        tables = get_lookup_tables()
        rec_model = build_recommendation_model(df)

    item_df = tables["item"]
    atype_df = tables["atype"]

    # ── Tab Navigation ────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "🤝 Collaborative Filtering",
        "🏷️ Content-Based Filtering",
        "🔥 Popular Attractions",
    ])

    # ── TAB 1: Collaborative Filtering ───────────────────────
    with tab1:
        st.subheader("🤝 Personalized Recommendations for a User")
        st.markdown("Get recommendations based on what similar users liked.")

        col1, col2, col3 = st.columns([2, 1, 1])

        user_ids_in_model = rec_model["user_ids"]
        sample_users = user_ids_in_model[:500]

        with col1:
            user_id = st.selectbox("Select User ID", sample_users,
                                    help="Choose a user from the dataset")
        with col2:
            top_n = st.slider("# Recommendations", 5, 20, 10)
        with col3:
            all_types = sorted(item_df["AttractionType"].dropna().unique()) if "AttractionType" in item_df.columns else []
            filter_type = st.selectbox("Filter by Type", ["All"] + all_types)
            filter_type = None if filter_type == "All" else filter_type

        all_countries = sorted(item_df["AttractionCountry"].dropna().unique()) if "AttractionCountry" in item_df.columns else []
        filter_country = st.selectbox("Filter by Country", ["All"] + all_countries)
        filter_country = None if filter_country == "All" else filter_country

        if st.button("🚀 Get Recommendations", type="primary", use_container_width=True):
            recs, err = recommend_for_user(rec_model, item_df, user_id,
                                           top_n=top_n, filter_type=filter_type,
                                           filter_country=filter_country)
            if err:
                st.error(err)
            elif recs is None or recs.empty:
                st.warning("No recommendations found for this user with the selected filters.")
            else:
                # Show visited history
                # df already has attraction columns from master merge — no need to re-merge
                user_hist = df[df["UserId"] == user_id].copy()
                if not user_hist.empty:
                    # Build display cols from whatever is available
                    hist_cols = [c for c in ["Attraction","AttractionType",
                                             "AttractionCity","AttractionCountry","Rating"]
                                 if c in user_hist.columns]
                    # Fallback: join item_df only if columns are missing
                    if len(hist_cols) < 3:
                        user_hist = user_hist.merge(
                            item_df[["AttractionId","Attraction","AttractionType",
                                     "AttractionCity","AttractionCountry"]],
                            on="AttractionId", how="left")
                        hist_cols = [c for c in ["Attraction","AttractionType",
                                                 "AttractionCity","AttractionCountry","Rating"]
                                     if c in user_hist.columns]
                    with st.expander(f"📜 User {user_id}'s Visit History ({len(user_hist)} visits)"):
                        st.dataframe(user_hist[hist_cols].drop_duplicates().head(20),
                                     use_container_width=True)

                st.markdown(f"### 🎯 Top {len(recs)} Recommendations for User {user_id}")

                # Avg rating lookup
                avg_r = df.groupby("AttractionId")["Rating"].mean()
                visit_c = df.groupby("AttractionId")["TransactionId"].count()
                recs = recs.copy()
                recs["AvgRating"] = recs["AttractionId"].map(avg_r)
                recs["VisitCount"] = recs["AttractionId"].map(visit_c)

                for _, row in recs.iterrows():
                    st.markdown(recommendation_card_html(row), unsafe_allow_html=True)

                # Scatter: recommendations
                if "AttractionType" in recs.columns:
                    fig = px.scatter(recs, x="PredictedScore", y="AvgRating",
                                     color="AttractionType", size="VisitCount",
                                     hover_name="Attraction", text="Attraction",
                                     title="Recommended Attractions: Score vs Avg Rating",
                                     template=TEMPLATE)
                    st.plotly_chart(fig, use_container_width=True)

    # ── TAB 2: Content-Based ──────────────────────────────────
    with tab2:
        st.subheader("🏷️ Similar Attractions (Content-Based)")
        st.markdown("Find attractions similar to one you've already visited, based on type and popularity.")

        if "AttractionType" in item_df.columns:
            type_filter_cb = st.selectbox("Browse by Attraction Type",
                                           sorted(item_df["AttractionType"].dropna().unique()),
                                           key="cb_type")
            filtered_cb = item_df[item_df["AttractionType"] == type_filter_cb]
        else:
            filtered_cb = item_df

        attr_opts_cb = dict(zip(filtered_cb["Attraction"], filtered_cb["AttractionId"]))
        sel_attr_cb = st.selectbox("Select an Attraction", list(attr_opts_cb.keys()))
        attr_id_cb = attr_opts_cb[sel_attr_cb]

        top_n_cb = st.slider("# Similar Attractions", 5, 20, 10, key="cb_n")

        if st.button("🔍 Find Similar Attractions", type="primary", use_container_width=True):
            similar = recommend_content_based(item_df, df, attr_id_cb, top_n=top_n_cb)

            if similar is None or similar.empty:
                st.warning("No similar attractions found.")
            else:
                st.markdown(f"### 🌍 Attractions Similar to **{sel_attr_cb}**")
                for _, row in similar.iterrows():
                    st.markdown(recommendation_card_html(row), unsafe_allow_html=True)

                # Bar chart
                fig = px.bar(similar.head(10), x="Score", y="Attraction",
                             orientation="h", color="Score",
                             color_continuous_scale="Viridis",
                             title="Similarity Scores", template=TEMPLATE)
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, use_container_width=True)

    # ── TAB 3: Popular ────────────────────────────────────────
    with tab3:
        st.subheader("🔥 Trending & Popular Attractions")
        st.markdown("Top attractions by visit count and average rating.")

        c1, c2, c3 = st.columns(3)
        pop_n = c1.slider("# Attractions", 5, 30, 15, key="pop_n")

        all_types_p = sorted(item_df["AttractionType"].dropna().unique()) if "AttractionType" in item_df.columns else []
        pop_type = c2.selectbox("Attraction Type", ["All"] + all_types_p, key="pop_type")
        pop_type = None if pop_type == "All" else pop_type

        all_countries_p = sorted(item_df["AttractionCountry"].dropna().unique()) if "AttractionCountry" in item_df.columns else []
        pop_country = c3.selectbox("Country", ["All"] + all_countries_p, key="pop_ctry")
        pop_country = None if pop_country == "All" else pop_country

        popular = get_popular_attractions(df, item_df, top_n=pop_n,
                                          filter_type=pop_type, filter_country=pop_country)

        if popular.empty:
            st.warning("No attractions found with the selected filters.")
        else:
            st.plotly_chart(top_attractions_bar(popular, pop_n), use_container_width=True)

            # Cards
            st.markdown("### 🏆 Top Attractions")
            avg_r = df.groupby("AttractionId")["Rating"].mean()
            popular = popular.copy()
            popular["AvgRating"] = popular["AttractionId"].map(avg_r)

            cols = st.columns(2)
            for i, (_, row) in enumerate(popular.head(10).iterrows()):
                with cols[i % 2]:
                    st.markdown(recommendation_card_html(row), unsafe_allow_html=True)
