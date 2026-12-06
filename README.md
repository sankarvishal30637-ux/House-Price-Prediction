# House Price Prediction System

## Project Overview
The House Price Prediction System is a Machine Learning project that predicts estimated house prices based on property details such as area, number of bedrooms, bathrooms, house age, parking spaces, and location.

This project uses Linear Regression with a Scikit-learn pipeline and provides an interactive interface using Streamlit.

## Features
- Predict estimated house prices
- User-friendly Streamlit interface
- Data preprocessing using Scikit-learn
- Linear Regression model
- Model evaluation using MAE, RMSE, and R² Score
- Save and load the trained model using Joblib

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib

## Project Structure
```text
House-Price-Prediction/
├── data/
│   └── housing.csv
├── model/
│   └── house_price_model.joblib
├── app.py
├── generate_dataset.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Model Performance
- MAE: 366,273.66
- RMSE: 458,916.83
- R² Score: 0.9940

**Note:** The dataset is synthetically generated for educational purposes. These evaluation results do not represent real-world housing market accuracy.

## Installation

Clone the repository:

```bash
git clone https://github.com/sankarvishal30637-ux/House-Price-Prediction.git
cd House-Price-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate the dataset:

```bash
python generate_dataset.py
```

Train the model:

```bash
python train_model.py
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## Application
The application allows users to enter house details and receive an estimated price.

## Disclaimer
This project is developed for learning and educational purposes. It uses synthetic housing data and should not be used as a real estate valuation tool.

## Author
**Vishal**

GitHub: https://github.com/sankarvishal30637-ux