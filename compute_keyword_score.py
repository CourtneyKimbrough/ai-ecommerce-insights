import pandas as pd
import re
from collections import defaultdict
import nltk
from nltk.corpus import stopwords
import os

nltk_data_dir = os.path.join(os.path.dirname(__file__), 'nltk_data')
nltk.data.path.append(nltk_data_dir)

# Load stopwords
stop_words = set(stopwords.words('english'))

# Load listings
df = pd.read_csv('digital_listings_cleaned.csv', encoding='utf-8')
print(f"Loaded {len(df)} listings\n")

def tokenize(text):
    """Lowercase, remove punctuation/numbers, and split words"""
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)  # remove URLs
    text = re.sub(r'\d+', '', text)                     # remove numbers
    text = re.sub(r'[^\w\s]', '', text)                # remove punctuation
    tokens = text.split()
    return tokens

def extract_keywords(text):
    tokens = tokenize(text)
    keywords = [t for t in tokens if t not in stop_words and len(t) > 1]
    return keywords

# Compute weighted visibility score
keyword_scores = defaultdict(float)

for idx, row in df.iterrows():
    score = row['views'] + 10 * row['num_favorers']  # weighted score
    all_text = ' '.join([str(row[col]) for col in ['title','tags','description'] if col in df.columns])
    keywords = extract_keywords(all_text)
    
    for kw in keywords:
        keyword_scores[kw] += score

# Save keywords to CSV
sorted_keywords = sorted(keyword_scores.items(), key=lambda x: x[1], reverse=True)
keywords_df = pd.DataFrame(sorted_keywords, columns=['keyword', 'weighted_visibility'])
keywords_df.to_csv('all_keywords_weighted_score.csv', index=False)
print(f"Saved {len(keywords_df)} keywords with weighted visibility scores to 'all_keywords_weighted_score.csv'.")
