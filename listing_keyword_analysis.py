# filename suggestion: listing_keyword_analysis.py

import pandas as pd
import re
from scipy.stats import pearsonr

# ----------------------------
# 1️⃣ Load data
# ----------------------------
df_listings = pd.read_csv('digital_listings_cleaned.csv', encoding='utf-8')
df_keywords = pd.read_csv('all_keywords_weighted_visibility.csv', encoding='utf-8')
print(f"Loaded {len(df_listings)} listings")
print(f"Loaded {len(df_keywords)} keyword scores\n")

# Convert keyword scores to a dict
keyword_score_dict = dict(zip(df_keywords['keyword'], df_keywords['weighted_visibility']))

# ----------------------------
# 2️⃣ Helper functions
# ----------------------------
def tokenize(text):
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.split()

# ----------------------------
# 3️⃣ Compute normalized keyword score
# ----------------------------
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

# ----------------------------
# 4️⃣ Basic stats
# ----------------------------
print("Normalized Keyword Score Stats:")
print(df_listings['normalized_keyword_score'].describe(), "\n")

# ----------------------------
# 5️⃣ Optional manual check
# ----------------------------
sample_listing = df_listings.iloc[0]
text_to_check = " ".join([str(sample_listing[col]) for col in ['title','tags','description'] if col in df_listings.columns])
tokens = [t for t in tokenize(text_to_check) if t in keyword_score_dict]

if tokens:
    manual_score = sum([keyword_score_dict[t] for t in tokens]) / len(tokens)
    print("Sample Listing Manual Check:")
    print(f"Title: {sample_listing['title']}")
    print(f"Tokens found: {tokens}")
    print(f"Manual normalized score: {manual_score}")
    print(f"Score in CSV: {sample_listing['normalized_keyword_score']}\n")
else:
    print("No keywords found in sample listing for manual check.\n")

# ----------------------------
# 6️⃣ Correlation with views
# ----------------------------
if 'views' in df_listings.columns:
    corr_views, _ = pearsonr(df_listings['normalized_keyword_score'], df_listings['views'])
    print(f"Correlation between normalized keyword score and views: {corr_views:.4f}\n")

# ----------------------------
# 7️⃣ Top listings
# ----------------------------
print("Top 5 listings by normalized keyword score:")
print(df_listings[['title','normalized_keyword_score']].sort_values(by='normalized_keyword_score', ascending=False).head())
