import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
import pickle

df = pd.read_csv("Employers_data.csv.csv")
X = df[['Job Title', 'Experience_Years', 'Education_Level', 'Location']]
y = df['Salary']
categorical_features = ['Job Title', 'Education_Level', 'Location']
numerical_features = ['Experience_Years']
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough' 
)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
gb = GradientBoostingRegressor(n_estimators=100, random_state=42)

voting_model = VotingRegressor(estimators=[
    ('rf', rf),
    ('gb', gb)
])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', voting_model)
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model.fit(X_train, y_train)

with open('salary_predictor.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained and saved to salary_predictor.pkl")
