import pandas as pd
import re
from collections import defaultdict

# ----------------------------
# Load cleaned dataset
# ----------------------------
df = pd.read_csv('digital_listings_cleaned.csv', encoding='utf-8')
print(f"Loaded {len(df)} listings\n")

# ----------------------------
# Define helper functions
# ----------------------------
def tokenize(text):
    """Lowercase, remove punctuation/numbers, and split words"""
    if not isinstance(text, str):
        return []
    text = text.lower()
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    tokens = text.split()
    return tokens

# Custom stop words
stop_words = set([
    'the', 'and', 'or', 'if', 'in', 'on', 'of', 'to', 'for', 'with', 
    'this', 'it', 'be', 'our', 'we', 'you', 'your', 'no', 'only',
    'https', 'com', 'www', 'shop', 'here', 'from', 'all', 'is',
    'will','are','can','any','please','as','at','that','an','how',
    'have','has','do','does','its','by','so','may', 'use','not','these',
    'after','us','do'
])

def extract_keywords(text):
    tokens = tokenize(text)
    keywords = [t for t in tokens if t not in stop_words and len(t) > 1]
    return keywords

# ----------------------------
# Compute weighted visibility score
# ----------------------------
keyword_scores = defaultdict(float)

for idx, row in df.iterrows():
    # Weighted score: more weight to favorites
    score = row['views'] + 10 * row['num_favorers']
    all_text = ' '.join([str(row[col]) for col in ['title','tags','description'] if col in df.columns])
    keywords = extract_keywords(all_text)
    
    for kw in keywords:
        keyword_scores[kw] += score

# ----------------------------
# Save all keywords and their scores to CSV
# ----------------------------
sorted_keywords = sorted(keyword_scores.items(), key=lambda x: x[1], reverse=True)
keywords_df = pd.DataFrame(sorted_keywords, columns=['keyword', 'weighted_visibility'])
keywords_df.to_csv('all_keywords_weighted_visibility.csv', index=False)
print(f"Saved {len(keywords_df)} keywords with weighted visibility scores to 'all_keywords_weighted_visibility.csv'.")
