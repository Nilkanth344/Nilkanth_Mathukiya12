#python
import streamlit as st
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Flight Price Prediction",
    page_icon="✈️",
    layout="wide"
)


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("✈️ Flight Booking Price Prediction")
st.write("Enter flight details below to predict the ticket price.")


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(r'C:\Users\Admin\Downloads\my_projects\datasets\Flight_Booking.csv')
    return df


df = load_data()


# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(df):

    data = df.copy()

    # Drop unnecessary column if it exists
    if "Unnamed: 0" in data.columns:
        data = data.drop("Unnamed: 0", axis=1)

    # Label Encoders
    encoders = {}

    categorical_columns = [
        "airline",
        "source_city",
        "departure_time",
        "stops",
        "arrival_time",
        "destination_city",
        "class"
    ]

    for column in categorical_columns:
        le = LabelEncoder()
        data[column] = le.fit_transform(data[column])
        encoders[column] = le

    # Features and Target
    X = data.drop(["price", "flight"], axis=1)
    y = data["price"]

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Standardization
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Random Forest Model
    model = RandomForestRegressor(
        random_state=42
    )

    model.fit(X_train, y_train)

    return model, scaler, encoders


model, scaler, encoders = train_model(df)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Flight Details")

airline = st.sidebar.selectbox(
    "Airline",
    sorted(df["airline"].unique())
)

source_city = st.sidebar.selectbox(
    "Source City",
    sorted(df["source_city"].unique())
)

destination_city = st.sidebar.selectbox(
    "Destination City",
    sorted(df["destination_city"].unique())
)

departure_time = st.sidebar.selectbox(
    "Departure Time",
    sorted(df["departure_time"].unique())
)

arrival_time = st.sidebar.selectbox(
    "Arrival Time",
    sorted(df["arrival_time"].unique())
)

stops = st.sidebar.selectbox(
    "Number of Stops",
    sorted(df["stops"].unique())
)

flight_class = st.sidebar.selectbox(
    "Class",
    sorted(df["class"].unique())
)

duration = st.sidebar.number_input(
    "Duration (hours)",
    min_value=0.0,
    max_value=50.0,
    value=2.0,
    step=0.1
)

days_left = st.sidebar.number_input(
    "Days Left",
    min_value=1,
    max_value=365,
    value=10,
    step=1
)


# --------------------------------------------------
# DISPLAY INPUT
# --------------------------------------------------

st.subheader("Selected Flight Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.write("**Airline:**", airline)
    st.write("**Source:**", source_city)
    st.write("**Destination:**", destination_city)

with col2:
    st.write("**Departure:**", departure_time)
    st.write("**Arrival:**", arrival_time)
    st.write("**Stops:**", stops)

with col3:
    st.write("**Class:**", flight_class)
    st.write("**Duration:**", duration)
    st.write("**Days Left:**", days_left)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("🔮 Predict Flight Price"):

    # Convert categorical values using
    # the same LabelEncoders used during training

    input_data = pd.DataFrame({
        "airline": [encoders["airline"].transform([airline])[0]],
        "source_city": [encoders["source_city"].transform([source_city])[0]],
        "departure_time": [
            encoders["departure_time"].transform([departure_time])[0]
        ],
        "stops": [encoders["stops"].transform([stops])[0]],
        "arrival_time": [
            encoders["arrival_time"].transform([arrival_time])[0]
        ],
        "destination_city": [
            encoders["destination_city"].transform([destination_city])[0]
        ],
        "class": [
            encoders["class"].transform([flight_class])[0]
        ],
        "duration": [duration],
        "days_left": [days_left]
    })

    # Standardization
    input_scaled = scaler.transform(input_data)


    # Prediction
    prediction = model.predict(input_scaled)


    # Result
    predicted_price = prediction[0]

    st.success(
        f"✈️ Predicted Flight Price: ₹{predicted_price:,.2f}"
    )