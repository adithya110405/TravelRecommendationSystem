# ✈️ Tourism Experience Analytics
### Classification, Prediction & Recommendation System

A full-featured, industry-level Streamlit application for tourism data analytics, built on real tourist visit data.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the App
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📋 Features

| Page | Description |
|---|---|
| 🏠 **Overview Dashboard** | KPI cards, distribution charts, world map, trend analysis |
| 📊 **Exploratory Analysis** | Demographics, attractions, time trends, ratings, correlations |
| 📈 **Predict Rating** | Random Forest regression to predict attraction rating (1-5) |
| 🎯 **Predict Visit Mode** | RF + Gradient Boosting classifier for Business/Family/Couples/Friends/Solo |
| 🌟 **Recommendations** | SVD Collaborative Filtering + Content-Based Filtering |
| 💡 **Business Insights** | Customer segmentation, hotspots, seasonality, loyalty analysis |
| 🗄️ **Data Explorer** | Browse, filter, and download all dataset tables |

---

## 🗂️ Project Structure

```
TravelRecommendationSystem/
│
├── app.py                    # Main Streamlit entry point
├── requirements.txt          # Python dependencies
├── README.md
│
├── data/                     # Raw Excel datasets
│   ├── Transaction.xlsx
│   ├── User.xlsx
│   ├── Item.xlsx
│   ├── Updated_Item.xlsx
│   ├── City.xlsx
│   ├── Country.xlsx
│   ├── Region.xlsx
│   ├── Continent.xlsx
│   ├── Type.xlsx
│   └── Mode.xlsx
│
├── pages/                    # One file per app page
│   ├── home.py
│   ├── eda.py
│   ├── regression.py
│   ├── classification.py
│   ├── recommendation.py
│   ├── insights.py
│   └── data_explorer.py
│
└── utils/                    # Shared utilities
    ├── data_loader.py        # Load & merge all datasets
    ├── ml_models.py          # All ML models & prediction functions
    └── charts.py             # Plotly chart helpers
```

---

## 📊 Dataset

| Table | Records | Description |
|---|---|---|
| Transaction | 52,930 | User visits, ratings, visit mode |
| User | 33,530 | User demographics (continent, country, city) |
| Attractions (Item) | 1,698 | Attraction name, type, city, address |
| Types | 17 | Attraction categories (Beach, Museum, etc.) |
| Visit Modes | 5 | Business, Couples, Family, Friends, Solo |
| City | ~3,500 | City names and countries |
| Country | ~160 | Countries and regions |
| Region | ~30 | Geographic regions |
| Continent | 6 | Continents |

---

## 🤖 Models

### Regression (Rating Prediction)
- **Algorithm**: Random Forest Regressor (100 trees, depth 12)
- **Target**: Attraction rating (1–5 scale)
- **Features**: User demographics, attraction type, visit month/year

### Classification (Visit Mode Prediction)
- **Algorithms**: Random Forest + Gradient Boosting (compared)
- **Target**: Visit mode (Business / Couples / Family / Friends / Solo)
- **Evaluation**: Accuracy, Precision, Recall, F1-Score

### Recommendation System
- **Collaborative Filtering**: SVD matrix factorization (TruncatedSVD)
- **Content-Based**: Attraction type + popularity scoring
- **Output**: Ranked list of personalized attractions

---

## 🛠️ Tech Stack

- **Framework**: Streamlit
- **Data**: Pandas, NumPy, OpenPyXL
- **ML**: Scikit-learn (RF, GBM, SVD), SciPy
- **Visualization**: Plotly Express & Graph Objects

---

## 📝 Notes

- All models are trained and cached on first load (takes ~30 seconds)
- Subsequent navigation is fast due to `@st.cache_data` and `@st.cache_resource`
- The app works fully offline — no external API calls required
