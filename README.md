# Solar Energy Prediction using Machine Learning

## Project Overview
This project predicts **surface solar radiation (ALLSKY_SFC_SW_DWN)** using NASA POWER dataset (2015–2020).  
The aim is to estimate how much solar energy reaches the ground, which is crucial for renewable energy planning and optimization.

## Input Features
- T2M (Temperature at 2 meters)
- RH2M (Relative Humidity at 2 meters)
- WS2M (Wind Speed at 2 meters)
- PS (Surface Pressure)
- ALLSKY_SFC_SW_DIFF (Diffuse Solar Radiation)
- ALLSKY_SFC_SW_DNI (Direct Solar Radiation)

## Output Variable
- ALLSKY_SFC_SW_DWN (Downward Surface Solar Radiation)

## Models Used
- Linear Regression  
- Random Forest Regression  

## Results
- **Random Forest** achieved **more than 95% accuracy** with significantly lower error rates compared to Linear Regression.
- Performance was evaluated using:
  - Mean Absolute Error (MAE)
  - Mean Squared Error (MSE)
  - R² Score

## Visualizations
- Pairplot of input vs output variables  
- Correlation Heatmap  
- Actual vs Predicted scatter plots for both models  

## Tech Stack
- Python  
- Pandas, NumPy  
- Scikit-Learn  
- Seaborn, Matplotlib  

## How to Run
Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
