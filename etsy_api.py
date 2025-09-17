import os
from dotenv import load_dotenv
import requests
import pandas as pd
import time
from datetime import datetime, timedelta

load_dotenv()

API_KEY = os.getenv("ETSY_API_KEY")

import requests

TAXONOMY_BASE_URL = "https://openapi.etsy.com/v3/application/seller-taxonomy/nodes"
LISTING_BASE_URL = "https://openapi.etsy.com/v3/application/listings/active"

# Function to seach for a key word in categories
def search_taxonomy(nodes, query_terms):
    for node in nodes:
        name = node.get("name", "").lower()
        if any(term in name for term in query_terms):
            print(f"Name: {node['name']} | ID: {node['id']}")
        if "children" in node and node["children"]:
            search_taxonomy(node["children"], query_terms)

# Function to call API and return categories that contain keywords
def find_digital_print_taxonomy():
    headers = {"x-api-key": API_KEY}
    response = requests.get(TAXONOMY_BASE_URL, headers=headers)

    if response.status_code != 200:
        print("Error:", response.status_code, response.text)
        return
    
    data = response.json()

    print("Searching taxonomy for 'templates' or 'print'...\n")
    search_taxonomy(data.get("results", []), ["templates", "print"])

# Planner Templates category ID
CATEGORY_IDS = [12476]

# Function to retrieve 100 listings
def fetch_listings(category_id, limit=100, offset=0, months_ago_min=2, months_ago_max=14):
    headers = {"x-api-key": API_KEY}
    params = {
        "taxonomy_id": category_id,
        "limit": limit,
        "offset": offset,
        "language": "en",
    }
    response = requests.get(LISTING_BASE_URL, headers=headers, params=params)
    
    if response.status_code != 200:
        print("Error:", response.status_code, response.text)
        return []
    
    data = response.json()
    now = datetime.now()
    max_date = now - timedelta(days=months_ago_min*30)  # ~2 months ago
    min_date = now - timedelta(days=months_ago_max*30)  # ~14 months ago

    filtered_results = []
    for listing in data.get("results", []):
        created_ts = listing.get("original_creation_timestamp")
        if not created_ts:
            continue
        date_listed = datetime.fromtimestamp(created_ts)
        if min_date <= date_listed <= max_date:
            filtered_results.append(listing)

    return filtered_results  

START_OFFSETS = {12476: 5000}

# Function to retrieve more than 100
def collect_all_listings(target_count=961):
    all_listings = []
    offsets = START_OFFSETS.copy() 
    limit = 100
    
    while len(all_listings) < target_count:
        any_results = False  
        
        for cat_id in CATEGORY_IDS:
            print(f"Fetching listings for category {cat_id}, "
                  f"{offsets[cat_id]} to {offsets[cat_id] + limit}...")
            
            batch = fetch_listings(cat_id, limit=limit, offset=offsets[cat_id])
            
            if batch:
                any_results = True
                all_listings.extend(batch)
                if len(all_listings) >= target_count:
                    break
            
            offsets[cat_id] += limit
            time.sleep(1)
        
        if not any_results: 
            print("No more listings available for any category, stopping.")
            break
    
    return all_listings[:target_count]


# Function to extract relevant fields from listings
def extract_relevant_info(listings):
    data = []

    for listing in listings:
        created_ts = listing.get("original_creation_timestamp")
        if created_ts: 
            date_listed = datetime.fromtimestamp(created_ts) 
        else:
            date_listed = None

        data.append({
            "listing_id": listing.get("listing_id"),
            "date_listed": date_listed,
            "title": listing.get("title"),
            "tags": listing.get("tags"),
            "description": listing.get("description"),
            "featured_rank": listing.get("featured_rank"),
            "views": listing.get("views", 0),
            "num_favorers": listing.get("num_favorers", 0)
        })
    return data

if __name__ == "__main__":
    listings = collect_all_listings()
    clean_data = extract_relevant_info(listings)
    
    df = pd.DataFrame(clean_data)
    csv_file = "digital_listings.csv"
    
    if os.path.isfile(csv_file):
        # Append to existing CSV without writing headers
        df.to_csv(csv_file, mode="a", index=False, header=False)
        print(f"Appended {len(df)} listings to {csv_file}")
    else:
        # Create a new CSV with headers
        df.to_csv(csv_file, index=False)
        print(f"Saved {len(df)} listings to {csv_file}")


