import pickle
import numpy as np

# Load the trained model
with open('career_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Create a sample student feature vector
# Features: interaction, cognitive, decision, execution, stability, math, logic, verbal, creativity, stage
sample = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 85, 90, 75, 80, 11])

# Reshape the vector for prediction
sample_reshaped = sample.reshape(1, -1)

# Predict the career category
prediction = model.predict(sample_reshaped)

# Print the predicted career
print(f'Predicted Career: {prediction[0]}')