import pandas as pd
import re

# Load CSV
df = pd.read_csv("etsy_listings.csv")

# Only take the first 5 rows for testing
df_test = df.head(5)

# Function to clean text
def clean_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Clean title and description on test rows
df_test['title_clean'] = df_test['title'].apply(clean_text)
df_test['description_clean'] = df_test['description'].apply(clean_text)

# Clean tags (assuming tags are lists in the CSV)
def clean_tags(tag_list):
    if pd.isna(tag_list) or tag_list == "[]":
        return ""
    if isinstance(tag_list, str):
        tag_list = eval(tag_list)
    return clean_text(" ".join(tag_list))

df_test['tags_clean'] = df_test['tags'].apply(clean_tags)

# Combine all text
df_test['all_text_clean'] = df_test['title_clean'] + " " + df_test['tags_clean'] + " " + df_test['description_clean']

print(df_test[['title_clean', 'tags_clean', 'description_clean', 'all_text_clean']])
