import streamlit as st
import pandas as pd
import joblib
import gdown
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- DOWNLOAD MODELS FIRST ---------------- #
rating_url = "https://drive.google.com/uc?id=1U1KHretmtaC_Eie01xV2w7dMeADhFeiy"
visit_url = "https://drive.google.com/uc?id=13yMEasUKftH0iLnDEklWmS-70vJI0RTt"

gdown.download(rating_url, "rating_model.pkl", quiet=False)
gdown.download(visit_url, "visitmode_model.pkl", quiet=False)

# ---------------- LOAD MODELS AFTER DOWNLOAD ---------------- #
reg_model = joblib.load("rating_model.pkl")
clf_model = joblib.load("visitmode_model.pkl")

# ---------------- LOAD DATA ---------------- #
df = pd.read_csv("data/tourism_master.csv")


st.title("🌍 Tourism Experience Analytics System")

# ---------------- SIDEBAR INPUTS ---------------- #
st.sidebar.header("Enter Travel Details")

visit_year = st.sidebar.selectbox("Visit Year", sorted(df["VisitYear"].unique()))
visit_month = st.sidebar.selectbox("Visit Month", sorted(df["VisitMonth"].unique()))
attraction_type = st.sidebar.selectbox("Attraction Type", sorted(df["AttractionType"].unique()))
country = st.sidebar.selectbox("Country", sorted(df["Country"].unique()))
region = st.sidebar.selectbox("Region", sorted(df["Region"].unique()))
continent = st.sidebar.selectbox("Continent", sorted(df["Continent"].unique()))

# ---------------- ENCODING MAPS ---------------- #
attraction_map = {v: i for i, v in enumerate(sorted(df["AttractionType"].unique()))}
country_map = {v: i for i, v in enumerate(sorted(df["Country"].unique()))}
region_map = {v: i for i, v in enumerate(sorted(df["Region"].unique()))}
continent_map = {v: i for i, v in enumerate(sorted(df["Continent"].unique()))}

# ---------------- MODEL INPUT ---------------- #
input_data = pd.DataFrame([[
    visit_year,
    visit_month,
    attraction_map[attraction_type],
    country_map[country],
    region_map[region],
    continent_map[continent]
]], columns=["VisitYear", "VisitMonth", "AttractionType", "Country", "Region", "Continent"])

# ---------------- PREDICTION ---------------- #
if st.button("🔮 Predict"):
    rating_pred = reg_model.predict(input_data)[0]
    visit_mode_pred = clf_model.predict(input_data)[0]

    st.subheader("Prediction Results")
    st.write(f"⭐ Expected Rating: **{round(rating_pred,2)}**")
    st.write(f"🧳 Likely Visit Mode: **{visit_mode_pred}**")

# ---------------- RECOMMENDATION SYSTEM (MEMORY SAFE) ---------------- #
st.subheader("🎯 Recommended Attractions")

user_id = st.selectbox("Select User ID", sorted(df["UserId"].unique()))

if st.button("Show Recommendations"):

    # Create user-item matrix
    user_item = df.pivot_table(index='UserId', columns='Attraction', values='Rating').fillna(0)

    # Selected user vector
    target_user = user_item.loc[user_id].values.reshape(1, -1)

    # Compute similarity only for selected user
    similarities = cosine_similarity(target_user, user_item)[0]

    sim_df = pd.DataFrame({
        "UserId": user_item.index,
        "Similarity": similarities
    }).sort_values("Similarity", ascending=False)

    similar_users = sim_df.iloc[1:6]["UserId"]

    recs = df[df["UserId"].isin(similar_users)]["Attraction"].value_counts().head(5)

    st.write(recs)
