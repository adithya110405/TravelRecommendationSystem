"""
Visualization helpers – Plotly charts for Tourism Analytics
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


PALETTE = px.colors.qualitative.Bold
TEMPLATE = "plotly_dark"


def rating_distribution(df):
    counts = df["Rating"].value_counts().sort_index().reset_index()
    counts.columns = ["Rating", "Count"]
    fig = px.bar(counts, x="Rating", y="Count",
                 color="Rating", color_continuous_scale="Viridis",
                 title="Rating Distribution", template=TEMPLATE)
    fig.update_layout(showlegend=False)
    return fig


def visit_mode_pie(df, mode_df):
    mode_map = dict(zip(mode_df["VisitModeId"], mode_df["VisitMode"]))
    vc = df["VisitMode"].map(mode_map).value_counts().reset_index()
    vc.columns = ["VisitMode", "Count"]
    fig = px.pie(vc, names="VisitMode", values="Count",
                 title="Visit Mode Distribution", template=TEMPLATE,
                 color_discrete_sequence=PALETTE, hole=0.4)
    return fig


def top_attractions_bar(popular_df, top_n=10):
    top = popular_df.head(top_n).copy()
    fig = px.bar(top, x="VisitCount", y="Attraction",
                 orientation="h", color="AvgRating",
                 color_continuous_scale="Turbo",
                 title=f"Top {top_n} Most Visited Attractions",
                 template=TEMPLATE)
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig


def continent_visits(df, cont_df):
    if "UserContinent" not in df.columns:
        return None
    vc = df["UserContinent"].value_counts().reset_index()
    vc.columns = ["Continent", "Visits"]
    vc = vc[vc["Continent"].notna()]
    fig = px.bar(vc, x="Continent", y="Visits", color="Continent",
                 color_discrete_sequence=PALETTE,
                 title="Visits by Continent", template=TEMPLATE)
    fig.update_layout(showlegend=False)
    return fig


def monthly_trend(df):
    month_map = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                 7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    trend = df.groupby("VisitMonth").agg(
        Visits=("TransactionId","count"),
        AvgRating=("Rating","mean")
    ).reset_index()
    trend["Month"] = trend["VisitMonth"].map(month_map)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=trend["Month"], y=trend["Visits"],
                         name="Visits", marker_color="#6C63FF"), secondary_y=False)
    fig.add_trace(go.Scatter(x=trend["Month"], y=trend["AvgRating"],
                             name="Avg Rating", mode="lines+markers",
                             line=dict(color="#FF6584", width=3)), secondary_y=True)
    fig.update_layout(title="Monthly Tourism Trend", template=TEMPLATE,
                      legend=dict(orientation="h"))
    fig.update_yaxes(title_text="Visits", secondary_y=False)
    fig.update_yaxes(title_text="Avg Rating", secondary_y=True)
    return fig


def attraction_type_analysis(df, item_df):
    if "AttractionType" not in df.columns:
        return None
    agg = df.groupby("AttractionType").agg(
        Visits=("TransactionId","count"),
        AvgRating=("Rating","mean")
    ).dropna().reset_index()
    fig = px.scatter(agg, x="Visits", y="AvgRating", size="Visits",
                     color="AttractionType", text="AttractionType",
                     title="Attraction Type: Visits vs Avg Rating",
                     template=TEMPLATE, color_discrete_sequence=PALETTE)
    fig.update_traces(textposition="top center")
    return fig


def yearly_trend(df):
    trend = df.groupby("VisitYear").agg(
        Visits=("TransactionId","count"),
        AvgRating=("Rating","mean")
    ).reset_index()
    fig = px.line(trend, x="VisitYear", y="Visits", markers=True,
                  title="Year-on-Year Visits", template=TEMPLATE,
                  color_discrete_sequence=["#6C63FF"])
    return fig


def rating_by_mode(df, mode_df):
    mode_map = dict(zip(mode_df["VisitModeId"], mode_df["VisitMode"]))
    df2 = df.copy()
    df2["VisitModeName"] = df2["VisitMode"].map(mode_map)
    fig = px.box(df2, x="VisitModeName", y="Rating", color="VisitModeName",
                 title="Rating Distribution by Visit Mode",
                 template=TEMPLATE, color_discrete_sequence=PALETTE)
    fig.update_layout(showlegend=False)
    return fig


def country_visit_map(df):
    if "AttractionCountry" not in df.columns:
        return None
    vc = df["AttractionCountry"].value_counts().reset_index()
    vc.columns = ["Country", "Visits"]
    vc = vc[vc["Country"].notna()]
    fig = px.choropleth(vc, locations="Country", locationmode="country names",
                        color="Visits", color_continuous_scale="Viridis",
                        title="Attraction Visits by Country",
                        template=TEMPLATE)
    return fig


def feature_importance_chart(fi_series, title="Feature Importance"):
    fi_df = fi_series.reset_index()
    fi_df.columns = ["Feature", "Importance"]
    fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                 color="Importance", color_continuous_scale="Teal",
                 title=title, template=TEMPLATE)
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
    return fig


def proba_bar(proba_df):
    fig = px.bar(proba_df, x="VisitMode", y="Probability",
                 color="Probability", color_continuous_scale="Plasma",
                 title="Visit Mode Probability", template=TEMPLATE)
    fig.update_layout(showlegend=False)
    return fig


def model_comparison_chart(comparison_df):
    fig = go.Figure()
    for metric in ["Accuracy", "F1-Score"]:
        fig.add_trace(go.Bar(
            name=metric, x=comparison_df["Model"],
            y=comparison_df[metric], text=comparison_df[metric].round(3),
            textposition="auto"
        ))
    fig.update_layout(barmode="group", title="Model Comparison",
                      template=TEMPLATE, legend=dict(orientation="h"))
    return fig


def recommendation_card_html(row):
    name = row.get("Attraction", "Unknown")
    atype = row.get("AttractionType", "N/A")
    city = row.get("AttractionCity", "N/A")
    country = row.get("AttractionCountry", "N/A")
    score = row.get("PredictedScore", row.get("Score", row.get("PopularityScore", 0)))
    avg_r = row.get("AvgRating", None)
    visits = row.get("VisitCount", None)

    stars = "⭐" * int(round(avg_r)) if avg_r else ""
    rating_str = f"{stars} {avg_r:.2f}" if avg_r else ""
    visits_str = f"👥 {int(visits):,} visits" if visits else ""

    TYPE_EMOJI = {
        "Beach": "🏖️", "Museum": "🏛️", "Park": "🌳",
        "Ancient Ruins": "🏺", "Zoo": "🦁", "Garden": "🌸",
        "Art Gallery": "🎨", "Theatre": "🎭", "Church": "⛪",
        "Castle": "🏰", "Aquarium": "🐠", "Spa": "💆",
    }
    emoji = TYPE_EMOJI.get(atype, "📍")

    return f"""
    <div style="background:linear-gradient(135deg,#1e1e2e,#2a2a3e);
                border-radius:12px;padding:16px;margin-bottom:12px;
                border-left:4px solid #6C63FF;box-shadow:0 4px 15px rgba(0,0,0,0.3);">
      <div style="font-size:22px;font-weight:700;color:#fff;">{emoji} {name}</div>
      <div style="color:#a0a0c0;margin-top:4px;">🏷️ {atype} &nbsp;|&nbsp; 📍 {city}, {country}</div>
      <div style="margin-top:8px;display:flex;gap:16px;flex-wrap:wrap;">
        {"<span style='color:#FFD700;'>"+rating_str+"</span>" if rating_str else ""}
        {"<span style='color:#88d8b0;'>"+visits_str+"</span>" if visits_str else ""}
        <span style='color:#9b8fd9;'>🎯 Score: {score:.3f}</span>
      </div>
    </div>
    """
