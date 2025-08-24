# Heart Disease Detection Project

This project uses data processing, machine learning techniques, and visualizations to predict heart disease risk. The workflow includes data cleaning, Principal Component Analysis (PCA), feature selection, model training, and performance optimization, along with a Streamlit user interface.

## Requirements
Install the required libraries using:
```bash
pip install -r requirements.txt
```

## How to Run

1. Download the Heart Disease UCI dataset from [UCI Repository](https://archive.ics.uci.edu/ml/datasets/Heart+Disease)
2. Run the analysis notebooks step by step:
   - `01_data_preprocessing.ipynb` - Data cleaning and exploration
   - `02_pca_analysis.ipynb` - PCA analysis and component selection
   - `03_feature_selection.ipynb` - Feature selection techniques
   - `04_supervised_learning.ipynb` - Classification model training
   - `05_unsupervised_learning.ipynb` - Clustering analysis
   - `06_hyperparameter_tuning.ipynb` - Model optimization

3. Run the Streamlit application:
```bash
streamlit run app.py
```

4. [Optional] Use Ngrok to make the app publicly accessible

## Project Structure
```
Heart_Disease_Project/
├── data/
│   ├── processed_heart_disease.csv
│   ├── pca_features.csv
│   └── selected_features.csv
├── models/
│   ├── best_model.pkl
│   └── optimized_model.pkl
├── 01_data_preprocessing.ipynb
├── 02_pca_analysis.ipynb
├── 03_feature_selection.ipynb
├── 04_supervised_learning.ipynb
├── 05_unsupervised_learning.ipynb
├── 06_hyperparameter_tuning.ipynb
├── app.py
├── final_model.pkl
├── README.md
├── requirements.txt
└── .gitignore
```

## Models Used
- **Supervised Learning**: Logistic Regression, Decision Trees, Random Forest, SVM
- **Unsupervised Learning**: K-Means, Hierarchical Clustering
- **Optimization**: GridSearchCV for hyperparameter tuning

## Performance Metrics
- Accuracy, Precision, Recall, F1-score
- ROC Curve & AUC Score
- Clustering evaluation metrics
