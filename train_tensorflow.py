import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from keras.callbacks import EarlyStopping
import json

with open('training_set.json', 'r', encoding='utf-8') as file:
  data = json.load(file)
  
# Assuming 'data' is a list of your JSON records
# Flatten nested fields into a DataFrame
rows = []
for item in data:
    row = {
        "works_count": item["works_count"],
        "cited_by_count": item["cited_by_count"],
        "relevance_score": item["relevance_score"],
        "2yr_mean_citedness": item["summary_stats"]["2yr_mean_citedness"],
        "h_index": item["summary_stats"]["h_index"],
        "i10_index": item["summary_stats"]["i10_index"],
        "primary_title": item["primary_title"],
        "bts": item["bts"],
    }
    rows.append(row)

df = pd.DataFrame(rows)

# Split features and target
X = df.drop(columns=["bts"])
y = df["bts"]

# Define preprocessing: numeric and categorical
numeric_features = ["works_count", "cited_by_count", "relevance_score",
                    "2yr_mean_citedness", "h_index", "i10_index"]
categorical_features = ["primary_title"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ])

# Fit and transform the features
X_processed = preprocessor.fit_transform(X)

# Build TensorFlow neural network model for regression
""" tf.keras.layers.InputLayer(input_shape=(X_processed.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1)  # Output layer """
    
""" tf.keras.layers.InputLayer(input_shape=(X_processed.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1) """
model = tf.keras.Sequential([
    tf.keras.layers.InputLayer(input_shape=(X_processed.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1)  # Output layer
    
])

optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])

early_stop = EarlyStopping(
    monitor='val_loss',    # Watch validation loss
    patience=15,           # Stop if no improvement for 15 epochs
    restore_best_weights=True  # Keep the best model weights
)

# Then train the model, e.g.
model.fit(X_processed, y, epochs=50, batch_size=16, validation_split=0.2, callbacks=[early_stop])
