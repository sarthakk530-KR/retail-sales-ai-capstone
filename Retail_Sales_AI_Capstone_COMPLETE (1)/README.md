# Retail Sales AI Capstone

## Problem
Build an AI-ready data-engineering and visualization workflow for retail sales analytics.

## Workflow
1. Data acquisition / sample dataset
2. Cleaning and validation
3. Exploratory data analysis
4. Feature engineering
5. Reusable scikit-learn preprocessing + Random Forest pipeline
6. Experiment metrics
7. Streamlit dashboard

## Project structure
- `data/` raw and cleaned datasets
- `src/` cleaning, feature engineering, EDA and model training
- `dashboard/` Streamlit dashboard
- `notebooks/` analysis notebook
- `models/` exported ML pipeline
- `experiments/` metrics
- `reports/` report and charts

## Run
```bash
pip install -r requirements.txt
python src/data_cleaning.py
python src/eda.py
python src/train_model.py
streamlit run dashboard/app.py
```

## Model metrics
- MAE: 6.300
- RMSE: 7.766
- R2: 0.877

The dataset is a representative synthetic retail dataset created for academic demonstration.
