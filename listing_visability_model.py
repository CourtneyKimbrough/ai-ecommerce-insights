import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from datetime import datetime

# ----------------------------
# 1️⃣ Load listings
# ----------------------------
df = pd.read_csv('digital_listings_with_normalized_score.csv', encoding='utf-8')
print(f"Loaded {len(df)} listings\n")

# ----------------------------
# 2️⃣ Preprocess date_listed
# ----------------------------
if 'date_listed' in df.columns:
    df['date_listed'] = pd.to_datetime(df['date_listed'], errors='coerce')
    today = pd.to_datetime('today')
    df['days_since_listed'] = (today - df['date_listed']).dt.days
else:
    df['days_since_listed'] = 0

# Fill missing numeric values with 0
for col in ['num_favorers', 'featured_rank', 'normalized_keyword_score', 'days_since_listed']:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# ----------------------------
# 3️⃣ Prepare text features (TF-IDF)
# ----------------------------
text_cols = ['title', 'tags', 'description']
df['all_text'] = df[text_cols].astype(str).agg(' '.join, axis=1)

vectorizer = TfidfVectorizer(max_features=200, stop_words='english')
X_text = vectorizer.fit_transform(df['all_text'])

# ----------------------------
# 4️⃣ Prepare numeric features
# ----------------------------
numeric_cols = ['normalized_keyword_score', 'num_favorers', 'featured_rank', 'days_since_listed']
X_numeric = df[numeric_cols].values

# Combine numeric and text features
X = hstack([X_numeric, X_text])
y = df['views']

# ----------------------------
# 5️⃣ Train/test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# 6️⃣ Fit Random Forest Regressor
# ----------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ----------------------------
# 7️⃣ Make predictions
# ----------------------------
y_pred = model.predict(X_test)

# ----------------------------
# 8️⃣ Evaluate model
# ----------------------------
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("Model Evaluation:")
print(f"R^2 score: {r2:.4f}")
print(f"Mean Absolute Error: {mae:.2f}\n")

# ----------------------------
# 9️⃣ Save predictions
# ----------------------------
df_predictions = pd.DataFrame(X_test[:, :len(numeric_cols)].toarray(), columns=numeric_cols)
df_predictions['actual_views'] = y_test.values
df_predictions['predicted_views'] = y_pred
df_predictions.to_csv('listing_visibility_predictions_fast.csv', index=False)
print("Predictions saved to 'listing_visibility_predictions_fast.csv'")
