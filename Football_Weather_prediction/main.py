import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Football Play Predictor", page_icon="⚽")

MODEL_PATH = "football.pkl"
FEATURES = ["Outlook", "Temperature", "Humidity", "Wind"]


@st.cache_resource
def load_model():
    """Load the saved model. Returns None if the file is missing or not a model."""
    try:
        model = joblib.load(MODEL_PATH)
    except Exception:
        return None
    return model if hasattr(model, "predict") else None


@st.cache_data
def load_data():
    return pd.read_csv(r"C:\Users\Admin\Downloads\Deploy_Project_Streamlit")


st.title("⚽ Will we play football today?")
st.write("Select the weather conditions and the model will predict the result.")

model = load_model()
if model is None:
    st.error(
        "`football.pkl` is not a valid trained model. "
        "Run `python train_model.py` once to create it, then refresh this page."
    )
    st.stop()

df = load_data()

col1, col2 = st.columns(2)
with col1:
    outlook = st.selectbox("Outlook", sorted(df["Outlook"].unique()))
    humidity = st.selectbox("Humidity", sorted(df["Humidity"].unique()))
with col2:
    temperature = st.selectbox("Temperature", sorted(df["Temperature"].unique()))
    wind = st.selectbox("Wind", sorted(df["Wind"].unique()))

if st.button("Predict", type="primary"):
    X_new = pd.DataFrame(
        [[outlook, temperature, humidity, wind]], columns=FEATURES
    )
    pred = model.predict(X_new)[0]

    if pred == "Yes":
        st.success("✅ Yes, play football!")
    else:
        st.error("❌ No, don't play today.")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_new)[0]
        st.bar_chart(pd.Series(probs, index=model.classes_, name="Probability"))

with st.expander("View dataset"):
    st.dataframe(df, use_container_width=True)