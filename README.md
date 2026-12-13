# SuperKart Sales Prediction — MLOps Project

## Project Overview

This project develops an end-to-end machine learning solution to predict product-store sales for SuperKart.

The workflow includes:
- Exploratory Data Analysis
- Data preprocessing
- Model comparison
- Hyperparameter tuning
- MLflow experiment tracking
- Model evaluation
- Feature importance analysis
- Model serialization
- Streamlit deployment
- GitHub version control
- Continuous Integration

## Dataset

The dataset contains 8,763 records and 12 columns.

Target variable: `Product_Store_Sales_Total`

`Product_Id` is treated as an identifier and excluded from the machine learning features.

## Final Model

The selected model is a tuned Random Forest Regressor.

### Final Test Performance

| Metric | Result |
|---|---:|
| MAE | 105.47 |
| RMSE | 278.78 |
| R² | 0.9319 |

The model explains approximately 93.19% of the variation in product-store sales.

## Feature Importance

| Feature Group | Importance |
|---|---:|
| Product_MRP | 46% |
| Store_Location_City_Type | 12% |
| Store_Id | 11% |
| Store_Type | 10% |
| Product_Weight | 10% |
| Store_Size | 6% |
| Store_Establishment_Year | 3% |

Product_MRP was the strongest predictor in the final model.

## Model Artifact

The complete preprocessing and prediction pipeline is stored at:

`models/superkart_sales_model.pkl`

The pipeline contains the preprocessing steps and trained model.

## Streamlit Application

The Streamlit application is available in `app.py`.

The application accepts product and store information and returns predicted product-store sales.

## Project Structure

```text
SuperKart_MLOps/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── models/
│   └── superkart_sales_model.pkl
├── .streamlit/
│   └── config.toml
└── .github/
    └── workflows/
        └── ci.yml
```

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Conclusion

The tuned Random Forest model provides strong predictive performance for SuperKart product-store sales.
The complete pipeline was saved, reloaded, verified, and integrated into a Streamlit application.
