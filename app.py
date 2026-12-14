import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Ar-Ge Hibe Kabul Tahmini", layout="centered")
st.title("Ar-Ge Proje Hibe Kabul Durumu Tahmin Uygulaması")
st.caption("En Başarılı Model: LDA (1 Bileşen) + Gaussian Naive Bayes")

scaler = joblib.load("scaler.joblib")
lda = joblib.load("lda_1comp.joblib")
model = joblib.load("nb_lda_model.joblib")
feature_cols = joblib.load("feature_columns.joblib")

st.subheader("Proje ve Ekip Bilgileri")
col1, col2 = st.columns(2)

with col1:
    budget = st.number_input("Toplam Bütçe (Budget)", min_value=1000.0, value=400000.0, step=10000.0)
    team_size = st.number_input("Ekip Büyüklüğü (Team_Size)", min_value=1, max_value=50, value=4)
    past_grants = st.number_input("Geçmiş Başarılı Hibe (Past_Grants)", min_value=0, max_value=50, value=2)
    pub_count = st.number_input("Yayın Sayısı (Pub_Count)", min_value=0, max_value=500, value=15)

with col2:
    duration_months = st.selectbox("Proje Süresi - Ay (Duration_Months)", options=[12, 24, 36], index=1)
    collaboration_industry = st.selectbox(
        "Sanayi İş Birliği (Collaboration_Industry)",
        options=[0, 1],
        format_func=lambda x: "Var (1)" if x == 1 else "Yok (0)"
    )
    research_field = st.selectbox(
        "Araştırma Alanı (Research_Field)",
        options=["AI", "Biotech", "Energy", "Materials"]
    )

budget_per_month = budget / duration_months
pub_per_researcher = pub_count / team_size

input_dict = {
    "Budget": budget,
    "Team_Size": team_size,
    "Past_Grants": past_grants,
    "Pub_Count": pub_count,
    "Duration_Months": duration_months,
    "Budget_Per_Month": budget_per_month,
    "Pub_Per_Researcher": pub_per_researcher,
    "Collaboration_Industry": collaboration_industry,
    "Research_Field_Biotech": 1 if research_field == "Biotech" else 0,
    "Research_Field_Energy": 1 if research_field == "Energy" else 0,
    "Research_Field_Materials": 1 if research_field == "Materials" else 0,
}

input_df = pd.DataFrame([input_dict])
for col in feature_cols:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[feature_cols]

if st.button("Hibe Durumunu Tahmin Et", type="primary"):
    x_scaled = scaler.transform(input_df)
    x_lda = lda.transform(x_scaled)

    pred = int(model.predict(x_lda)[0])
    prob_accept = float(model.predict_proba(x_lda)[0][1])

    st.divider()
    if pred == 1:
        st.success("Tahmin Sonucu: **KABUL (1)**")
    else:
        st.warning("Tahmin Sonucu: **RED (0)**")

    st.metric("Kabul Olasılığı", f"%{prob_accept * 100:.2f}")
    st.caption(f"LDA Dönüşümü Sonrası Bileşen (LD1) Değeri: {x_lda[0][0]:.4f}")
