import os
import re
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

import nltk
from nltk.corpus import stopwords

# Load NLTK stopwords
nltk_data_dir = os.path.join(os.path.dirname(__file__), 'nltk_data')
nltk.data.path.append(nltk_data_dir)
stop_words = set(stopwords.words('english'))

# Load listings
df = pd.read_csv('digital_listings_with_normalized_score.csv', encoding='utf-8')
print(f"Loaded {len(df)} listings\n")

# Process date_listed
if 'date_listed' in df.columns:
    df['date_listed'] = pd.to_datetime(df['date_listed'], errors='coerce')
    today = pd.to_datetime('today')
    df['days_since_listed'] = (today - df['date_listed']).dt.days
else:
    df['days_since_listed'] = 0

for col in ['num_favorers', 'featured_rank', 'normalized_keyword_score', 'days_since_listed']:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# Extract text features using only stopwords
def extract_text_features(row):
    text = ' '.join([str(row.get(col, '')) for col in ['title', 'tags', 'description']])
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\d+', '', text)
    tokens = [t for t in text.split() if t not in stop_words]

    return pd.Series({
        'word_count': len(tokens),
        'unique_word_count': len(set(tokens)),
        'avg_word_length': np.mean([len(t) for t in tokens]) if tokens else 0
    })

nlp_features = df.apply(extract_text_features, axis=1)
df = pd.concat([df, nlp_features], axis=1)

# Compute visibility score out of 100
if 'views' not in df.columns:
    raise ValueError("Column 'views' is required to calculate visibility score.")

df['raw_score'] = df['views'] + df.get('num_favorers', 0)
min_score = df['raw_score'].min()
max_score = df['raw_score'].max()
df['visibility_score'] = (
    100 * (df['raw_score'] - min_score) / (max_score - min_score)
    if max_score - min_score > 0 else 0
)

feature_cols = [
    'normalized_keyword_score',
    'num_favorers',
    'featured_rank',
    'days_since_listed',
    'word_count',
    'unique_word_count',
    'avg_word_length'
]
X = df[feature_cols]
y = df['visibility_score']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

# 5-fold cross-validation
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')

# Hyperparameter tuning
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=0
)
grid_search.fit(X_train, y_train)


best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)

r2_best = r2_score(y_test, y_pred_best)
mae_best = mean_absolute_error(y_test, y_pred_best)

print("Final Model Evaluation:")
print(f"R^2 score: {r2_best:.4f}")
print(f"Mean Absolute Error: {mae_best:.2f}")

# Save predictions
df_predictions = X_test.copy()
df_predictions['actual_visibility'] = y_test
df_predictions['predicted_visibility'] = y_pred_best
df_predictions.to_csv('listing_visibility_predictions_tuned.csv', index=False)
