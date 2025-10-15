import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.neural_network import MLPRegressor

with open('training_set.json', 'r', encoding='utf-8') as file:
  data = json.load(file)

# 2. Preprocess and Structure the Data
features = []
labels = []

for item in data:
    feature_row = [
        item["works_count"],
        item["cited_by_count"],
        item["relevance_score"],
        item["summary_stats"]["2yr_mean_citedness"],
        item["summary_stats"]["h_index"],
        item["summary_stats"]["i10_index"],
        item["primary_title"]
    ]
    features.append(feature_row)
    labels.append(item["bts"])

# Convert to a format that scikit-learn can work with
# We create a list of lists for features and a list for labels
X = features
y = labels

# 3. Split the Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

# Define column indices for preprocessing
# Based on the structure created in step 2
numerical_indices = list(range(6)) # Columns 0 through 5
categorical_indices = [6]          # Column 6

# 4. Create a Preprocessing and Modeling Pipeline
# Define preprocessing steps
numerical_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# Create a preprocessor with ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_indices),
        ('cat', categorical_transformer, categorical_indices)
    ])

# Define the model
# RandomForestRegressor is a strong choice for tabular data.
model = RandomForestRegressor(n_estimators=100, random_state=42)
""" model = MLPRegressor(
        hidden_layer_sizes=(64, 32),  # Defines the network: 2 hidden layers with 64 and 32 neurons.
        activation='relu',             # The activation function for the hidden layers.
        solver='adam',                 # The optimizer. 'adam' is a great default.
        max_iter=500,                  # The number of epochs (passes over the data).
        random_state=42,               # For reproducibility.
        early_stopping=True,           # Stops training when validation score is not improving.
        verbose=True                  # Set to True to see loss after each iteration.
    ) """

# Create the full pipeline that first preprocesses the data, then fits the model
pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', model)])

# 5. Train the Model
print("--- Starting Model Training ---")
# The pipeline handles both preprocessing and model fitting
pipeline.fit(X_train, y_train)
print("--- Model Training Complete ---\n")

# 6. Evaluate the Model
print("--- Evaluating Model Performance on Test Data ---")
predictions = pipeline.predict(X_test)

mse = mean_squared_error(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print(f"Test Data - Loss (Mean Squared Error): {mse:.4f}")
print(f"Test Data - Mean Absolute Error: {mae:.4f}\n")

# 8. Display Feature Importances
print("--- Feature Importances ---")
# Get the trained regressor model from the pipeline
regressor = pipeline.named_steps['regressor']
# Get the preprocessor from the pipeline
preprocessor = pipeline.named_steps['preprocessor']

# Get feature importances from the regressor
importances = regressor.feature_importances_

# Get feature names from the preprocessor
# Numerical features are passed through directly (after scaling)
numerical_features = [
    "works_count",
    "cited_by_count",
    "relevance_score",
    "2yr_mean_citedness",
    "h_index",
    "i10_index"
]
# For categorical features, OneHotEncoder creates new feature names
categorical_features = preprocessor.named_transformers_['cat'].get_feature_names_out(['primary_title'])

# Combine all feature names in the correct order
all_feature_names = numerical_features + list(categorical_features)

# Create a list of (feature_name, importance) tuples
feature_importances = sorted(zip(all_feature_names, importances), key=lambda x: x[1], reverse=True)

# Print the feature importances
for feature, importance in feature_importances:
    print(f"{feature}: {importance:.4f}")
print("-" * 20 + "\n")

# 7. Make Predictions
print("--- Making Predictions ---")
for i in range(len(predictions)):
    print(f"Original Data Features: {X_test[i]}")
    print(f"Predicted 'bts' Score: {predictions[i]:.4f}")
    print(f"Actual 'bts' Score:    {y_test[i]:.4f}")
    print("-" * 20)

