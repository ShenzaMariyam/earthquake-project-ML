
import os
import streamlit as st, joblib, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "..", "models") + os.sep
if not os.path.exists(B + "magnitude_model.pkl"):
    B = os.path.join(HERE, "models") + os.sep

reg = joblib.load(B + "magnitude_model.pkl")
clf = joblib.load(B + "risk_model.pkl")
sc  = joblib.load(B + "scaler.pkl")
le  = joblib.load(B + "label_encoder.pkl")

st.set_page_config(page_title="Earthquake Estimator", page_icon="🌍")
st.title("🌍 Earthquake Magnitude & Risk Estimator")
st.write("Enter a location and depth to get an estimated magnitude and risk level.")

col1, col2 = st.columns(2)
lat = col1.number_input("Latitude", -90.0, 90.0, 11.75)
lon = col2.number_input("Longitude", -180.0, 180.0, 75.5)
depth = st.slider("Depth (km)", 0.0, 700.0, 10.0)

if st.button("Predict"):
    x = sc.transform(pd.DataFrame([[lat, lon, depth]],
                                  columns=["latitude", "longitude", "depth"]))
    mag = reg.predict(x)[0]
    risk = le.inverse_transform(clf.predict(x))[0]

    st.subheader("Result")
    st.metric("Estimated magnitude", f"{mag:.2f}")
    if risk == "High":
        st.error("Risk level: High")
    elif risk == "Medium":
        st.warning("Risk level: Medium")
    else:
        st.success("Risk level: Low")

    st.write("Model confidence for each risk class:")
    probs = pd.Series(clf.predict_proba(x)[0], index=le.inverse_transform(clf.classes_))
    st.bar_chart(probs)

    st.write("Location on map:")
    st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}))

st.caption("Educational model. Earthquakes cannot be predicted in advance.")
