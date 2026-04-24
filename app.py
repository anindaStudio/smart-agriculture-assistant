import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Smart Crop System", page_icon="🌱", layout="centered")

# ---------------- FUNCTIONS ----------------
def get_crop_requirements(df, crop_name):
    crop_data = df[df['label'] == crop_name]

    return {
        'N': (crop_data['N'].min(), crop_data['N'].max()),
        'P': (crop_data['P'].min(), crop_data['P'].max()),
        'K': (crop_data['K'].min(), crop_data['K'].max()),
        'temperature': (crop_data['temperature'].min(), crop_data['temperature'].max()),
        'humidity': (crop_data['humidity'].min(), crop_data['humidity'].max()),
        'ph': (crop_data['ph'].min(), crop_data['ph'].max()),
        'rainfall': (crop_data['rainfall'].min(), crop_data['rainfall'].max())
    }

def smart_advice(input_data, requirements):
    advice = []

    for key in requirements:
        low, high = requirements[key]
        value = input_data[key]

        if value < low:
            if key == 'N':
                advice.append("🌿 Nitrogen কম → Urea সার ব্যবহার করো")
            elif key == 'P':
                advice.append("🌱 Phosphorus কম → DAP সার দাও")
            elif key == 'K':
                advice.append("🍃 Potassium কম → Potash দাও")
            elif key == 'humidity':
                advice.append("💧 জমিতে পানি দাও")
            elif key == 'rainfall':
                advice.append("🌧️ সেচ দাও")
            elif key == 'ph':
                advice.append("⚗️ Lime ব্যবহার করো")

        elif value > high:
            if key == 'humidity':
                advice.append("💦 পানি বেশি → drainage করো")
            elif key == 'rainfall':
                advice.append("🌊 পানি বের করার ব্যবস্থা করো")
            elif key == 'ph':
                advice.append("⚗️ Sulfur ব্যবহার করো")

        else:
            advice.append(f"✅ {key} ঠিক আছে")

    return advice

# ---------------- LOAD MODEL (CACHED) ----------------
@st.cache_resource
def load_model():
    df = pd.read_csv("Crop_recommendation.csv")
    X = df.drop('label', axis=1)
    y = df['label']

    model = RandomForestClassifier(n_estimators=20)
    model.fit(X, y)

    return model, df

model, df = load_model()

# ---------------- UI DESIGN ----------------
st.title("🌱 Smart Crop Prediction System")
st.write("AI-based crop recommendation + smart farming advice")

# ---------------- INPUT ----------------
st.subheader("📥 Enter Soil & Weather Data")

col1, col2 = st.columns(2)

with col1:
    N = st.slider("Nitrogen (N)", 0, 140, 50)
    P = st.slider("Phosphorus (P)", 0, 140, 50)
    K = st.slider("Potassium (K)", 0, 140, 50)

with col2:
    temperature = st.slider("Temperature (°C)", 0.0, 50.0, 25.0)
    humidity = st.slider("Humidity (%)", 0.0, 100.0, 50.0)
    ph = st.slider("pH Value", 0.0, 14.0, 6.5)
    rainfall = st.slider("Rainfall (mm)", 0.0, 300.0, 100.0)

# ---------------- CROP CHOICE ----------------
st.subheader("🌾 Choose Your Desired Crop")
crop_choice = st.selectbox("Select crop", df['label'].unique())

# ---------------- BUTTON ----------------
if st.button("🚀 Predict & Get Advice"):

    input_df = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    )

    # Prediction
    prediction = model.predict(input_df)[0]

    st.success(f"🌱 Recommended Crop: {prediction}")

    # Advice
    input_dict = {
        'N': N,
        'P': P,
        'K': K,
        'temperature': temperature,
        'humidity': humidity,
        'ph': ph,
        'rainfall': rainfall
    }

    requirements = get_crop_requirements(df, crop_choice)
    advice_list = smart_advice(input_dict, requirements)

    st.subheader(f"📊 {crop_choice} চাষ করতে হলে করণীয়:")

    for adv in advice_list:
        st.write("👉", adv)

# ---------------- FOOTER ----------------
st.markdown("---")
