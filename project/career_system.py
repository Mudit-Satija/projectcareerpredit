import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

class CareerRecommendationSystem:
    def __init__(self):
        self.model = None

    def generate_dataset(self, n=1000):
        """Generate synthetic student data"""
        np.random.seed(42)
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
        df.to_csv('dataset.csv', index=False)
        print("Dataset generated and saved as dataset.csv")
        return df

    def train_model(self, df=None):
        """Train the RandomForestClassifier model"""
        if df is None:
            df = pd.read_csv('dataset.csv')

        X = df.drop('career', axis=1)
        y = df['career']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        self.model = RandomForestClassifier(n_estimators=200, random_state=42)
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f'Model Accuracy: {accuracy:.4f}')

        with open('career_model.pkl', 'wb') as f:
            pickle.dump(self.model, f)
        print("Model saved as career_model.pkl")

    def predict_career(self, features):
        """Predict career for given features"""
        if self.model is None:
            with open('career_model.pkl', 'rb') as f:
                self.model = pickle.load(f)

        features_array = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features_array)
        print(f'Predicted Career: {prediction[0]}')
        return prediction[0]

# Example usage
if __name__ == "__main__":
    system = CareerRecommendationSystem()

    # Generate dataset
    df = system.generate_dataset()

    # Train model
    system.train_model(df)

    # Test with different inputs
    test_inputs = [
        [0.5, 0.7, 0.2, 0.1, 0.3, 45, 65, 95, 50, 12]  # High verbal -> law  
    ]

    for i, features in enumerate(test_inputs, 1):
        print(f"\nTest Case {i}: {features}")
        system.predict_career(features)