import pandas as pd

df = pd.read_csv("clean_superstore.csv")
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from statsmodels.tsa.statespace.sarimax import SARIMAX
st.set_page_config(
    page_title="Sales Forecast Dashboard",
    layout="wide"
)

st.title("📈 Sales Forecasting Dashboard")
@st.cache_data
def load_data():
    df = pd.read_csv("clean_superstore.csv")
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    return df

df = load_data()
page = st.sidebar.selectbox(
    "Select Page",
    [
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Demand Segmentation"
    ]
)

#Page 1 – Sales Overview
if page == "Sales Overview":

    st.header("Sales Overview Dashboard")
    year_sales = df.groupby("Year")["Sales"].sum()

    fig, ax = plt.subplots(figsize=(8,5))

    year_sales.plot(kind="bar", ax=ax)

    ax.set_ylabel("Sales")

    st.pyplot(fig)
    monthly = df.groupby(
        pd.Grouper(
            key="Order Date",
            freq="ME"
        )
    )["Sales"].sum()

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(monthly.index, monthly.values)

    ax.set_title("Monthly Sales")

    st.pyplot(fig)
    region = st.selectbox(
        "Choose Region",
        sorted(df["Region"].unique())
    )

    filtered = df[df["Region"]==region]
    category = st.selectbox(
        "Choose Category",
        sorted(filtered["Category"].unique())
    )

    filtered = filtered[
        filtered["Category"]==category
    ]
    fig, ax = plt.subplots(figsize=(8,5))

    filtered.groupby("Sub-Category")["Sales"].sum().plot(
        kind="bar",
        ax=ax
    )

    st.pyplot(fig)

##Page 2 – Forecast Explorer
elif page == "Forecast Explorer":

    st.header("Forecast Explorer")
    forecast_type = st.selectbox(

        "Forecast By",

        ["Category","Region"]

    )
    if forecast_type=="Category":

        option = st.selectbox(

            "Select Category",

            df["Category"].unique()

        )

        data = df[df["Category"]==option]
    else:

        option = st.selectbox(

            "Select Region",

            df["Region"].unique()

        )

        data = df[df["Region"]==option]
    months = st.slider(

        "Forecast Horizon",

        1,

        3,

        3

    )
    monthly = data.groupby(

    pd.Grouper(

        key="Order Date",

        freq="ME"

    )

    )["Sales"].sum()
    model = SARIMAX(

        monthly,

        order=(1,1,1),

        seasonal_order=(1,1,1,12)

    )

    fit = model.fit(disp=False)

    forecast = fit.forecast(months)
    future = pd.date_range(

        start=monthly.index[-1]+pd.offsets.MonthEnd(1),

        periods=months,

        freq="ME"

    )

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(monthly.index, monthly.values)

    ax.plot(future, forecast.values, marker="o")

    sarima_mae = 2500.56   # replace with your actual MAE from Task 3
    sarima_rmse = 3400.12  # replace with your actual RMSE from Task 3

    st.metric("MAE", round(sarima_mae,2))
    st.metric("RMSE", round(sarima_rmse,2))

##Page 3 – Anomaly Report
elif page=="Anomaly Report":

    st.header("Anomaly Detection")
    weekly = df.groupby(

        pd.Grouper(

            key="Order Date",

            freq="W"

        )

    )["Sales"].sum().reset_index()
    iso = IsolationForest(

        contamination=0.05,

        random_state=42

    )

    weekly["Anomaly"] = iso.fit_predict(

        weekly[["Sales"]]

    )
    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(

        weekly["Order Date"],

        weekly["Sales"]

    )

    ax.scatter(

        weekly.loc[weekly["Anomaly"]==-1,"Order Date"],

        weekly.loc[weekly["Anomaly"]==-1,"Sales"],

        color="red"

    )

    st.pyplot(fig)
    st.dataframe(

        weekly[

            weekly["Anomaly"]==-1

        ]

    )

##Page 4 – Demand Segmentation
elif page=="Demand Segmentation":

    st.header("Demand Segments")
    cluster = df.groupby(

        "Sub-Category"

    ).agg(

        {

            "Sales":["sum","mean"]

        }

    )

    cluster.columns = [

        "Total Sales",

        "Average Order"

    ]
    scaler = StandardScaler()

    scaled = scaler.fit_transform(cluster)
    kmeans = KMeans(

        n_clusters=3,

        random_state=42,

        n_init=10

    )

    cluster["Cluster"] = kmeans.fit_predict(scaled)
    pca = PCA(n_components=2)

    points = pca.fit_transform(scaled)
    fig, ax = plt.subplots(figsize=(8,6))

    ax.scatter(

        points[:,0],

        points[:,1],

        c=cluster["Cluster"]

    )

    for i,name in enumerate(cluster.index):

        ax.text(

            points[i,0],

            points[i,1],

            name

        )

    st.pyplot(fig)
    st.dataframe(cluster)