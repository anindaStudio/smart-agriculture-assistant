import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("Crop_recommendation.csv")

print("First 5 rows:")
print(df.head())

# Features and label
X = df.drop('label', axis=1)
y = df['label']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# -------- Custom Input --------
print("\nEnter values to predict crop:")

N = float(input("Nitrogen (N): "))
P = float(input("Phosphorus (P): "))
K = float(input("Potassium (K): "))
temperature = float(input("Temperature: "))
humidity = float(input("Humidity: "))
ph = float(input("pH value: "))
rainfall = float(input("Rainfall: "))

input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                          columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])

prediction = model.predict(input_data)

print("\n🌱 Recommended Crop:", prediction[0])

# ---------------- FARMER CHOICE ----------------
crop_choice = input("\n🌾 Which crop do you want to grow: ")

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
                advice.append("🌿 Urea সার ব্যবহার করো")
            elif key == 'P':
                advice.append("🌱 DAP সার দাও")
            elif key == 'K':
                advice.append("🍃 Potash দাও")
            elif key == 'humidity':
                advice.append("💧 জমিতে পানি দাও")
            elif key == 'rainfall':
                advice.append("🌧️ সেচ দাও")
            elif key == 'ph':
                advice.append("⚗️ Lime ব্যবহার করো")

        elif value > high:
            if key == 'humidity':
                advice.append("💦 পানি কমাও / drainage করো")
            elif key == 'rainfall':
                advice.append("🌊 পানি বের করার ব্যবস্থা করো")
            elif key == 'ph':
                advice.append("⚗️ Sulfur ব্যবহার করো")

        else:
            advice.append(f"✅ {key} ঠিক আছে")

    return advice


# ---------------- INPUT DICT ----------------
input_dict = {
    'N': N,
    'P': P,
    'K': K,
    'temperature': temperature,
    'humidity': humidity,
    'ph': ph,
    'rainfall': rainfall
}

# ---------------- GET ADVICE ----------------
requirements = get_crop_requirements(df, crop_choice)
advice_list = smart_advice(input_dict, requirements)

print(f"\n📊 {crop_choice} চাষ করতে হলে করণীয়:")

for adv in advice_list:
    print("👉", adv)