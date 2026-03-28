from pyod.models.auto_encoder import AutoEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd

# Load dataset
df = pd.read_csv("creditcard.csv")

# Prepare data
X = df.drop("Class", axis=1)
y = df["Class"]

# Scale features
scaler = StandardScaler()
X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train AutoEncoder
model = AutoEncoder(
    hidden_neuron_list=[64, 32],
    epoch_num=30,
    batch_size=64,
    dropout_rate=0.2,
    lr=0.001,
    contamination=0.0017
)

model.fit(X_train)

# Predict anomalies (fraud detection)
y_pred = model.predict(X_test)

print("Fraud predictions:", y_pred[:10])