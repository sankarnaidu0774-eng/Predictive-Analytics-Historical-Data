import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error, mean_squared_error

import pandas as pd
df = pd.read_csv('historical_data.csv')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load and Preprocess Data
# (Replace 'historical_data.csv' with your actual dataset)
df = pd.read_csv('historical_data.csv')

# Handle missing values by dropping them (or you can fill them)
df = df.dropna() 

# Define your Features (X) and Target (y)
# Example: predicting 'Revenue' based on 'Marketing_Spend' and 'Store_Traffic'
X = df[['Marketing_Spend', 'Store_Traffic']] 
y = df['Revenue']

# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Build and Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
predictions = model.predict(X_test)

# 3. Evaluate Model Accuracy
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, predictions):.2f}")
print(f"R-squared Score: {r2_score(y_test, predictions):.2f}")

# 4. Visualize Predictions
plt.figure(figsize=(10, 6))
plt.scatter(y_test, predictions, color='blue', alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2) # Line of perfect prediction
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Actual vs. Predicted Trends')
plt.show()