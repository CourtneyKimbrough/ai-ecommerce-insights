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

# Function to call API and return categories that contain "digital" or "print"
def find_digital_print_taxonomy():
    headers = {"x-api-key": API_KEY}
    response = requests.get(TAXONOMY_BASE_URL, headers=headers)

    if response.status_code != 200:
        print("Error:", response.status_code, response.text)
        return
    
    data = response.json()

    print("Searching taxonomy for 'digital' or 'print'...\n")
    search_taxonomy(data.get("results", []), ["digital", "print"])

# Digital Prints category ID
CATEGORY_ID = 2078

# Function to retrieve 100 listings
def fetch_listings(limit=100, offset=0, months_ago_min=2, months_ago_max=3):
    headers = {"x-api-key": API_KEY}
    params = {
        "taxonomy_id": CATEGORY_ID,
        "limit": limit,
        "offset": offset,
        "language": "en",
    }
    response = requests.get(LISTING_BASE_URL, headers=headers, params=params)
    
    if response.status_code != 200:
        print("Error:", response.status_code, response.text)
        return []
    
    data = response.json()
    # calculate timestamps for 2 and 3 months ago
    now = datetime.now()
    max_date = now - timedelta(days=months_ago_min*30)  # ~2 months ago
    min_date = now - timedelta(days=months_ago_max*30)  # ~3 months ago

    filtered_results = []
    for listing in data.get("results", []):  # <- loop over results
        created_ts = listing.get("original_creation_timestamp")
        if not created_ts:
            continue
        date_listed = datetime.fromtimestamp(created_ts)
        if min_date <= date_listed <= max_date:
            filtered_results.append(listing)

    return filtered_results  # <- return filtered listings only


# Function to retrieve more than 100
def collect_all_listings(target_count=100):
    all_listings = []
    offset = 0
    limit = 100
    
    while len(all_listings) < target_count:
        print(f"Fetching listings {offset} to {offset+limit}...")
        batch = fetch_listings(limit=limit, offset=offset)
        if not batch:
            break  # no more listings
        all_listings.extend(batch)
        offset += limit
        time.sleep(1)  # avoid hitting API rate limits
    
    return all_listings[:target_count]

def extract_relevant_info(listings):
    # only keep fields you care about
    data = []

    for listing in listings:
        created_ts = listing.get("original_creation_timestamp")  # get timestamp
        if created_ts:  # check it exists
            date_listed = datetime.fromtimestamp(created_ts)  # convert to datetime
        else:
            date_listed = None

        data.append({
            "listing_id": listing.get("listing_id"),
            "date_listed": date_listed,
            "title": listing.get("title"),
            "tags": listing.get("tags"),
            "description": listing.get("description"),
            "views": listing.get("views", 0),
            "num_favorers": listing.get("num_favorers", 0)
        })
    return data

if __name__ == "__main__":
    listings = collect_all_listings()
    clean_data = extract_relevant_info(listings)
    
    df = pd.DataFrame(clean_data)
    df.to_csv("digital_prints_listings.csv", index=False)
    print(f"Saved {len(df)} listings to digital_prints_listings.csv")

