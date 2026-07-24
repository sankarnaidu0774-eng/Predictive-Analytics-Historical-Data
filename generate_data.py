import pandas as pd
from sklearn.datasets import make_regression

# 1. Generate 1,000 rows of artificial data
# n_samples = rows, n_features = columns (Marketing and Traffic), noise = randomness
X, y = make_regression(n_samples=1000, n_features=2, noise=20, random_state=42)

# 2. Convert the raw numbers into a Pandas DataFrame
df = pd.DataFrame(X, columns=['Marketing_Spend', 'Store_Traffic'])

# 3. Add the target column (Revenue)
df['Revenue'] = y

# 4. Save it as your CSV file (this will overwrite your old 8-row file)
df.to_csv('historical_data.csv', index=False)
print("Successfully generated 1,000 rows of new data in historical_data.csv!")