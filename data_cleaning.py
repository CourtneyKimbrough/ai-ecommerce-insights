import pandas as pd
import re
from unidecode import unidecode
import html

def clean_text(text):
    if not isinstance(text, str):
        return text
    # Step 1: convert fancy Unicode letters to plain ASCII
    text = unidecode(text)
    # Step 2: decode HTML entities
    text = html.unescape(text)
    # Step 3: remove emojis and non-ASCII symbols
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    # Step 4: collapse multiple spaces and newlines
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Load CSV with utf-8 encoding
df = pd.read_csv('digital_listings.csv', encoding='utf-8')

# Columns to clean
columns_to_clean = ['title', 'description', 'tags']  # adjust to your CSV headers
for col in columns_to_clean:
    if col in df.columns:
        df[col] = df[col].apply(clean_text)

# Save cleaned CSV with utf-8 encoding
df.to_csv('digital_listings_cleaned.csv', index=False, encoding='utf-8')

print("✅ All fancy Unicode letters, emojis, and HTML entities removed. Text is now clean ASCII.")
