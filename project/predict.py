import joblib
import pandas as pd

# Load the trained model
model = joblib.load('career_model.pkl')

# Sample student input (you can modify these values)
sample_input = {
    'interaction': 0.5,
    'cognitive': 0.6,
    'decision': 0.7,
    'execution': 0.8,
    'stability': 0.9,
    'math': 85,
    'logic': 90,
    'verbal': 75,
    'creativity': 80,
    'stage': 11
}

# Convert to DataFrame for prediction
input_df = pd.DataFrame([sample_input])

# Make prediction
prediction = model.predict(input_df)

# Print the predicted career
print(f'Predicted Career Path: {prediction[0]}')