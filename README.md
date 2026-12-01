# earthquake-project-ML
# Earthquake Magnitude & Risk Estimator

Machine Learning Final Project, Academic Year 2026
Name: Shenza Mariyam | Course: Machine Learning | Instructor: Mohammad Haroon
Deployed Link:-https://earthquake-project-ml.streamlit.app/

## Description
Estimates earthquake magnitude (regression) and risk level Low/Medium/High
(classification) from latitude, longitude and depth using Random Forest.
Note: earthquakes cannot be predicted in advance; this is an educational model.

## Dataset
USGS Earthquake Catalog (ComCat): https://earthquake.usgs.gov/earthquakes/search/
14,946 events, magnitude 4.5+, 22 columns. Features used: latitude, longitude, depth.

## Risk levels
Low: magnitude below 5.0 | Medium: 5.0 to 5.99 | High: 6.0 and above

## Results
Magnitude: MAE 0.261, R² 0.049
Risk: accuracy 0.65, macro F1 0.40 (High class is only 1.6% of the data)

## Installation
pip install -r requirements.txt

## Run the application
streamlit run app/app.py

## Project structure
notebook, app/, models/, data/, screenshots/, report/, presentation/
