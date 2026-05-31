import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

# Sample dataset
# glucose, haemoglobin, cholesterol
# output:
# 0 = Healthy
# 1 = Diabetes Risk
# 2 = Anemia Risk
# 3 = Heart Disease Risk

data = {
    'glucose': [80, 150, 90, 100, 170, 95, 110, 85],
    'haemoglobin': [14, 13, 8, 15, 12, 7, 14, 13],
    'cholesterol': [180, 190, 170, 260, 280, 160, 240, 175],
    'result': [0, 1, 2, 3, 1, 2, 3, 0]
}

# Create DataFrame

df = pd.DataFrame(data)

X = df[['glucose', 'haemoglobin', 'cholesterol']]
y = df['result']

# Train model

model = DecisionTreeClassifier()
model.fit(X, y)

# Save model

joblib.dump(model, 'health_model.pkl')

print("Model trained successfully!")