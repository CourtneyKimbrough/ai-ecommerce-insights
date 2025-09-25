import os
import re
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer

# Load NLTK data
nltk_data_dir = os.path.join(os.path.dirname(__file__), 'nltk_data')
nltk.data.path.append(nltk_data_dir)

# Load stopwords
stop_words = set(stopwords.words('english'))
tokenizer = RegexpTokenizer(r'\w+')  # Only letters, numbers ignored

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

# Extract text
def extract_text_features(row):
    text = ' '.join([str(row.get(col, '')) for col in ['title', 'tags', 'description']])
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\d+', '', text)
    tokens = tokenizer.tokenize(text)
    tokens = [t for t in tokens if t not in stop_words]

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

# Splits the data into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Creates a Random Forest regression model with 100 trees
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# Cross-validation (5-fold) on the training data
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
print(f"5-fold CV R² scores: {cv_scores}")
print(f"Mean CV R² score: {cv_scores.mean():.4f}\n")

# Predicts visibility scores for test set
y_pred = model.predict(X_test)

# Computes model performance metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("Step 4 complete: Model evaluation")
print(f"R^2 score: {r2:.4f}")
print(f"Mean Absolute Error: {mae:.2f} (percentage points)\n")

# Saves predictions
df_predictions = X_test.copy()
df_predictions['actual_visibility'] = y_test
df_predictions['predicted_visibility'] = y_pred
df_predictions.to_csv('listing_visibility_predictions.csv', index=False)
print("Predictions saved to 'listing_visibility_predictions.csv'")
