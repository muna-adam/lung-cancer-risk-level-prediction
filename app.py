import streamlit as st
import pandas as pd
import joblib

# ==========================
# Load Model and Scaler
# ==========================
model = joblib.load("models/best_model.pkl")
# scaler = joblib.load("models/scaler.pkl")

# ==========================
# Page Configuration
# ==========================
st.set_page_config(page_title="Pulmonary Disease Prediction", page_icon="🫁")

st.title("🫁 Pulmonary Disease Prediction")

st.write("Enter the patient's health information below to predict pulmonary disease.")



age = st.number_input(
    "Age (Immisa jir ayaad tahay?)",
    min_value=1,
    max_value=120,
    value=30
)

gender = st.selectbox(
    "Gender (Rag iyo dumar midkaad tahay dooro?)",
    ["Male", "Female"]
)

smoking = st.selectbox(
    "Smoking (Ma cabtaa sigaarka?)",
    ["No", "Yes"]
)

finger = st.selectbox(
    "Finger Discoloration (Midabka farahaagu ma is badalaan?)",
    ["No", "Yes"]
)

stress = st.selectbox(
    "Mental Stress (Ma dareentaa walbahaar badan?)",
    ["No", "Yes"]
)

pollution = st.selectbox(
    "Exposure to Pollution (Ma la kulantaa hawo wasakhaysan?)",
    ["No", "Yes"]
)

illness = st.selectbox(
    "Long Term Illness (Ma qabtaa xanuun qaatay waqti dheer?)",
    ["No", "Yes"]
)

energy = st.number_input(
    "Energy Level (Heerka tamartaada intee ayuu le'eg yahay?)",
    min_value=0.0,
    max_value=100.0,
    value=50.0
)

immune = st.selectbox(
    "Immune Weakness (Difaaca jirkaagu daciif ma yahay?)",
    ["No", "Yes"]
)

breathing = st.selectbox(
    "Breathing Issue (Ma ku dhibtaa neefsashadu?)",
    ["No", "Yes"]
)

alcohol = st.selectbox(
    "Alcohol Consumption (Ma cabtaa khamri?)",
    ["No", "Yes"]
)

throat = st.selectbox(
    "Throat Discomfort (Ma dareentaa xanuun dhanka cunaha ah?)",
    ["No", "Yes"]
)

oxygen = st.number_input(
    "Oxygen Saturation (Heerka ogsijiinta dhiiggaagu waa imisa?)",
    min_value=0.0,
    max_value=100.0,
    value=98.0
)

chest = st.selectbox(
    "Chest Tightness (cadaadis maka dareentaa laabta?)",
    ["No", "Yes"]
)

family = st.selectbox(
    "Family History (Qoyskaaga ma ku jiraa qof qaba cudurka sambabada?)",
    ["No", "Yes"]
)

smoking_family = st.selectbox(
    "Smoking Family History (Qoyskaaga ma ku jiraan dad sigaarka caba?)",
    ["No", "Yes"]
)

stress_immune = st.selectbox(
    "Stress Immune (Walbahaarku ma saameeyay difaaca jirkaaga?)",
    ["No", "Yes"]
)

# ==========================
# Convert Inputs
# ==========================

gender = 1 if gender == "Male" else 0
smoking = 1 if smoking == "Yes" else 0
finger = 1 if finger == "Yes" else 0
stress = 1 if stress == "Yes" else 0
pollution = 1 if pollution == "Yes" else 0
illness = 1 if illness == "Yes" else 0
immune = 1 if immune == "Yes" else 0
breathing = 1 if breathing == "Yes" else 0
alcohol = 1 if alcohol == "Yes" else 0
throat = 1 if throat == "Yes" else 0
chest = 1 if chest == "Yes" else 0
family = 1 if family == "Yes" else 0
smoking_family = 1 if smoking_family == "Yes" else 0
stress_immune = 1 if stress_immune == "Yes" else 0



# ==========================
# Predict Button
# ==========================

if st.button("Predict"):

    data = pd.DataFrame({

        "AGE":[age],
        "GENDER":[gender],
        "SMOKING":[smoking],
        "FINGER_DISCOLORATION":[finger],
        "MENTAL_STRESS":[stress],
        "EXPOSURE_TO_POLLUTION":[pollution],
        "LONG_TERM_ILLNESS":[illness],
        "ENERGY_LEVEL":[energy],
        "IMMUNE_WEAKNESS":[immune],
        "BREATHING_ISSUE":[breathing],
        "ALCOHOL_CONSUMPTION":[alcohol],
        "THROAT_DISCOMFORT":[throat],
        "OXYGEN_SATURATION":[oxygen],
        "CHEST_TIGHTNESS":[chest],
        "FAMILY_HISTORY":[family],
        "SMOKING_FAMILY_HISTORY":[smoking_family],
        "STRESS_IMMUNE":[stress_immune]

    })

    prediction = model.predict(data)
    probability = model.predict_proba(data)

    pred = int(prediction[0])

    confidence = probability[0][pred] * 100

    label = "Pulmonary Disease" if pred == 1 else "No Pulmonary Disease"

    st.subheader("Prediction Result")

    if pred == 1:
        st.error("🫁 Patient is At Risk of Pulmonary Disease")
    else:
        st.success("✅ Patient is Not At Risk of Pulmonary Disease")

    # st.write(f"**Prediction:** {label}")
    st.write(f"**Prediction Confidence:** {confidence:.2f}%")

    st.write("### Class Probabilities")

    prob_df = pd.DataFrame({
        "Class": ["No", "Yes"],
        "Probability": probability[0]
    })

    st.dataframe(prob_df)
    
    # st.write("Probability:", probability)
    # st.write("Input Data:")
    # st.dataframe(data)

    st.subheader("Debug Information")

    # st.write("Model Type:")
    # st.write(type(model))

    # st.write("Input Data:")
    # st.dataframe(data)

    # st.write("Prediction Probability:")
    # st.write(probability)
    # st.write(data)

    