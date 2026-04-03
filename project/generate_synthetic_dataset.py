import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Number of samples
n = 1000

# Generate synthetic data
data = {
    'interaction': np.random.uniform(-1, 1, n),
    'cognitive': np.random.uniform(-1, 1, n),
    'decision': np.random.uniform(-1, 1, n),
    'execution': np.random.uniform(-1, 1, n),
    'stability': np.random.uniform(-1, 1, n),
    'math': np.random.randint(40, 101, n),
    'logic': np.random.randint(40, 101, n),
    'verbal': np.random.randint(40, 101, n),
    'creativity': np.random.randint(40, 101, n),
    'stage': np.random.randint(9, 13, n)
}

df = pd.DataFrame(data)

# Function to assign career based on rules
def assign_career(row):
    if row['math'] > 80 and row['logic'] > 80:
        return 'engineering'
    elif row['verbal'] > 85:
        return 'law'
    elif row['creativity'] > 85:
        return 'design'
    elif row['stability'] > 0.5:
        return 'business'
    else:
        return 'data_science'

df['career'] = df.apply(assign_career, axis=1)

# Save to CSV
df.to_csv('dataset.csv', index=False)

print("Synthetic dataset generated and saved as dataset.csv")