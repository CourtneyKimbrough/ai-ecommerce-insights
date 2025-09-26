# Machine Learning E-Commerce Insights

## Project Overview
This project predicts the visibility score of digital listings based on features such as keyword relevance, favorites, featured rank, and text-based features. The workflow involves cleaning data, computing keyword scores, calculating listing scores, and training a Random Forest regression model.

## Requirements

### Software
- **Python**: 3.9 or higher  
- **Libraries / Packages** (can be installed via `pip install -r requirements.txt`):
  - pandas
  - numpy
  - scikit-learn
  - nltk
  - unidecode
  - html
- **NLTK Data**: The `nltk_data` folder is included in the repository (stopwords corpus only).

### Hardware
- **RAM**: Minimum 8 GB recommended for running Random Forest training on ~10,000 listings  
- **CPU**: Multi-core processor recommended (cross-validation and hyperparameter tuning benefit from multiple cores)  
- **Disk Space**: At least 1 GB free for datasets, intermediate files, and model outputs


## Running the Project
1. Clone the repository and ensure `nltk_data` is present in the project root.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
3. Run `data_cleaning.py` to clean and preprocess your raw listing data.
4. Run `compute_keyword_scores.py` to compute weighted keyword visibility scores.
5. Run `compute_listing_scores.py` to compute listing-level features including normalized keyword scores.
6. Run `train_model.py` to train the Random Forest regression model, evaluate performance, and optionally tune hyperparameters.
