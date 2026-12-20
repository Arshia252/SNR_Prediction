# AI-Based SNR Prediction Using Machine Learning

This project explores wireless communication and environmental sensor data, prepares an integrated hourly dataset, and trains machine learning models to predict **Signal-to-Noise Ratio (SNR)**.

The analysis and implementation are provided in the Google Colab notebook:

- `01_SNR_Dataset_Exploration_ipynb.ipynb`

## Project Overview

The notebook combines a network/communication dataset with sensor-transmission data, performs data-quality checks and preprocessing, and builds regression models to estimate SNR from communication and environmental features.

## Workflow

1. **Load the datasets**
   - `combined_hourly_data.csv`
   - `sensors_data.csv`

2. **Explore and inspect the data**
   - Examine dataset structure, timestamps, sampling intervals, and sensor nodes.
   - Identify missing values and duplicate records.
   - Visualize missing-value patterns and sensor transmission counts.

3. **Prepare and integrate the data**
   - Convert timestamps to hourly intervals.
   - Aggregate sensor transmissions by hour and node.
   - Reshape the combined dataset into a long format.
   - Merge the datasets using `hour` and `nodeid`.
   - Remove rows with missing target SNR values and prepare the final modelling dataset.

4. **Perform exploratory analysis**
   - Review SNR statistics and per-node averages.
   - Examine feature correlations.
   - Plot SNR distributions, correlation heatmaps, and per-node SNR distributions.

5. **Train and compare regression models**
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - Gradient Boosting Regressor
   - XGBoost Regressor (if XGBoost is installed)

6. **Evaluate and inspect the best model**
   - Use a chronological 80/20 train-test split based on unique hourly timestamps.
   - Compare models using MAE, MSE, RMSE, and R².
   - Visualize actual versus predicted SNR and model RMSE.
   - Inspect feature importance for the selected Random Forest model.

7. **Build a prediction interface**
   - Save the final trained model.
   - Define a function to predict SNR from input features.
   - Provide an interactive input interface using `ipywidgets` in Colab.

## Input Features and Target

The notebook uses the following input features:

- RSSI
- Temperature (`temp`)
- Humidity (`hum`)
- Pressure (`bar`)
- Rainfall (`rain`)
- Mean soil temperature (`soil_temp_mean`)
- Mean soil humidity (`soil_hum_mean`)
- Mean battery level (`battery_mean`)
- Number of transmissions (`transmission_count`)
- Sensor node ID (`nodeid`)

**Prediction target:** `SNR`

Numeric features are imputed using the median and scaled using `StandardScaler`. The categorical node ID is imputed using the most frequent value and encoded using `OneHotEncoder`.

## Tech Stack

- Python
- Google Colab
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost (optional)
- Joblib
- IPywidgets

## Running the Notebook

1. Open `01_SNR_Dataset_Exploration_ipynb.ipynb` in [Google Colab](https://colab.research.google.com/) or Jupyter Notebook.
2. Make the two input CSV datasets available in your Google Drive:
   - `combined_hourly_data.csv`
   - `sensors_data.csv`
3. If your files are stored in a different location, update the file paths in the notebook.
4. Run the notebook cells in order.
5. Install XGBoost if you want it included in the model comparison:

   ```python
   !pip install xgboost
   ```

   The notebook skips XGBoost if it is not installed.

> **Note:** The notebook currently uses Google Colab's `drive.mount()` and Google Drive paths under `/content/drive/MyDrive/`. For use outside Colab, update the data and output paths accordingly. The CSV input datasets are required to reproduce the analysis; they are not included in this repository unless added separately.

## Generated Outputs

When the relevant notebook cells are run, the project saves:

- `SNR_Final_Dataset.csv` — prepared dataset for machine learning.
- `SNR_Model_Comparison.csv` — model evaluation metrics.
- `SNR_Predictions.csv` — actual and predicted SNR values for the test set.
- `SNR_Feature_Importance.csv` — feature importance values.
- `SNR_Final_Model.pkl` — trained model pipeline.
- `SNR_Project_Results.zip` — packaged results, including result tables, plots, and the trained model.

The notebook also generates visualizations such as the SNR distribution, feature-correlation heatmap, model comparison, feature importance, and actual-versus-predicted plot.

## Repository Structure

```text
.
├── 01_SNR_Dataset_Exploration_ipynb.ipynb
├── README.md
└── data/                         # Optional: add the required CSV datasets here
    ├── combined_hourly_data.csv
    └── sensors_data.csv
```

The `data/` directory is illustrative. The notebook must be updated to read from that directory if you choose to store the datasets there.

## Future Improvements

- Add a reproducible setup and data-loading workflow that does not depend on Google Drive paths.
- Document dataset sources, units, and feature definitions.
- Add saved evaluation results and plots to the repository.
- Deploy the trained prediction pipeline through a web application or API.
