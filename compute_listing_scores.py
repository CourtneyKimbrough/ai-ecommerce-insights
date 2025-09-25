import pandas as pd
import re
from scipy.stats import pearsonr

# Load digital_listings_cleaned.csv and all_keywords_weighted_visibility.csv
df_listings = pd.read_csv('digital_listings_cleaned.csv', encoding='utf-8')
df_keywords = pd.read_csv('all_keywords_weighted_score.csv', encoding='utf-8')
print(f"Loaded {len(df_listings)} listings")
print(f"Loaded {len(df_keywords)} keyword scores\n")

# Convert keyword scores to a dict
keyword_score_dict = dict(zip(df_keywords['keyword'], df_keywords['weighted_visibility']))


def tokenize(text):
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.split()

normalized_scores = []

for idx, row in df_listings.iterrows():
    all_text = ' '.join([str(row[col]) for col in ['title','tags','description'] if col in df_listings.columns])
    tokens = tokenize(all_text)
    matched_scores = [keyword_score_dict[t] for t in tokens if t in keyword_score_dict]
    normalized_score = sum(matched_scores) / len(matched_scores) if matched_scores else 0
    normalized_scores.append(normalized_score)

df_listings['normalized_keyword_score'] = normalized_scores

# Save updated listings
df_listings.to_csv('digital_listings_with_normalized_score.csv', index=False)
print("Listings saved with normalized keyword scores.\n")
