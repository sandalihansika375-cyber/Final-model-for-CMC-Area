
# A Hybrid Mechanistic and Physics-Informed Neural Network Analytics Framework for Climate-Driven Dengue Forecasting

## Overview

This repository contains the Python implementation of a hybrid mechanistic and Physics-Informed Neural Network (PINN) framework developed for dengue forecasting in the Colombo Municipal Council (CMC) area, Sri Lanka.

The proposed framework integrates temporal reconstruction of weekly dengue observations, adaptive climatic lag selection, feature engineering, and physics-informed neural network modelling to generate four-week-ahead dengue forecasts.

The implementation is provided to support the reproducibility, transparency, and further development of the research findings.

## Repository Contents

The repository consists of the following Python scripts:

| File | Description |
|---|---|
| `create.py` | Cleans the original weekly dengue dataset, extracts year and epidemiological week information, filters records from 2008 onward, and generates a structured CSV file. |
| `Weekly dengue cases convert into daily cases.py` | Converts weekly dengue observations into daily estimates using a hybrid reconstruction approach combining PCHIP interpolation, Gamma-distributed variation, Gaussian smoothing, and exact weekly-total preservation. |
| `cmc_pinn_model.py` | Implements the main PINN forecasting framework, including adaptive climatic lag selection, feature construction, model training, physics-informed constraints, 28-day-ahead forecasting, performance evaluation, and visualization. |

## Pipeline Components and File Map

The overall modelling workflow consists of the following stages:

| Pipeline Stage | Script | Main Function / Class |
|---|---|---|
| Data cleaning | `create.py` | Data cleaning and standardization |
| Temporal reconstruction | `Weekly dengue cases convert into daily cases.py` | `weekly_to_daily_hybrid()` |
| Adaptive lag selection | `cmc_pinn_model.py` | `DynamicLagOptimizer` |
| Feature construction | `cmc_pinn_model.py` | `AdaptiveLagFeatureCreator`, `prepare_data()` |
| Model training and evaluation | `cmc_pinn_model.py` | `DenguePINNWithAdaptiveLags`, `AdaptivePhysicsLoss`, `train_model()` |
| Forecasting | `cmc_pinn_model.py` | 28-day-ahead forecasting |

## Methodology

The proposed framework consists of five main components.

### 1. Data Preparation

The original weekly dengue surveillance dataset is cleaned and standardized. Year and epidemiological week information are extracted, and observations from 2008 onward are retained for subsequent analysis.

### 2. Temporal Reconstruction

Weekly dengue observations are reconstructed into daily dengue incidence estimates using a hybrid PCHIP-based temporal reconstruction method.

The reconstruction method combines:

- **PCHIP interpolation:** Estimates a smooth temporal trend while preserving the shape of the observed weekly data.
- **Gamma-distributed variation:** Introduces daily fluctuations within each epidemiological week.
- **Gaussian smoothing:** Reduces artificial discontinuities in the reconstructed daily series.
- **Weekly-total preservation:** Rescales reconstructed daily values to ensure that their sum exactly matches the corresponding observed weekly dengue total.

**Important:** The reconstructed daily dengue values are model-derived estimates and should not be interpreted as independently observed daily dengue cases.

### 3. Adaptive Climatic Lag Selection

The framework incorporates an adaptive climatic lag selection mechanism to identify time-varying relationships between dengue incidence and climatic variables, including:

- Temperature
- Relative humidity
- Rainfall

The adaptive lag mechanism is designed to capture changes in the temporal relationships between climatic conditions and dengue incidence rather than relying exclusively on predefined fixed lag periods.

### 4. Physics-Informed Neural Network Modelling

The PINN framework integrates data-driven learning with mechanistic epidemiological information through an SIR-type modelling structure and physics-informed constraints.

The model incorporates the following components:

- Adaptive climatic lag features.
- Neural network-based temporal learning.
- Mechanistic epidemiological constraints.
- Physics-informed loss functions.
- Data-driven model optimization.

The integration of these components aims to improve the model's ability to represent dengue transmission dynamics and generate reliable forecasts.

### 5. Forecasting and Performance Evaluation

The trained model generates four-week-ahead (28-day) dengue forecasts.

Model performance is evaluated using the following metrics:

- Root Mean Square Error (RMSE)
- Mean Absolute Error (MAE)
- Coefficient of Determination (R²)


COVID-19-affected periods are excluded from the test-period performance evaluation according to the predefined exclusion window in the model configuration.

## Data Preparation and Input Requirements

The original input datasets are not included in this repository.

Users must prepare the required datasets before executing the modelling pipeline.

### Step 1: Data Cleaning

Run `create.py` to clean and standardize the original weekly dengue surveillance dataset.

The script processes the original observations and generates a structured weekly dengue dataset for subsequent temporal reconstruction.

### Step 2: Weekly-to-Daily Temporal Reconstruction

Run:

```bash
python "Weekly dengue cases convert into daily cases.py"
```

This script converts the cleaned weekly dengue observations into daily estimates using the hybrid PCHIP-based reconstruction method.

The reconstruction script outputs only the daily dengue series. It does not generate or include climatic variables.

### Step 3: Integration of Climatic Variables

The daily climatic series must be merged with the reconstructed daily dengue series before executing the main PINN model.

The required climatic variables are:

- Daily temperature
- Daily relative humidity
- Daily rainfall

After merging the datasets, save the resulting file using the following exact filename:

```text
Final daily_dengue_cases in CMC from 2008 to 2024.csv
```

This file must be placed in the working directory containing `cmc_pinn_model.py`.

### Step 4: Run the PINN Model

After preparing the required input file, execute:

```bash
python cmc_pinn_model.py
```

The script performs adaptive climatic lag selection, feature construction, model training, forecasting, and performance evaluation.

## Model Configuration

The principal model settings are defined within the corresponding Python scripts.

| Parameter | Description |
|---|---|
| Study area | Colombo Municipal Council (CMC), Sri Lanka |
| Study period | 2008–2024 |
| Forecast horizon | 28 days (4 weeks) |
| Dengue data frequency | Weekly observations, reconstructed into daily estimates |
| Climatic variables | Temperature, relative humidity, and rainfall |
| Temporal reconstruction | Hybrid PCHIP-based approach |
| Epidemiological framework | IR-type mechanistic structure |
| Forecasting framework | Physics-Informed Neural Network (PINN) |
| Evaluation metrics | RMSE, MAE and R²|
| COVID-19 exclusion | Defined using `COVID_START` and `COVID_END` |

The training-testing configuration, forecast horizon (`FORECAST_HORIZON = 28`), COVID-19 exclusion window (`COVID_START` and `COVID_END`), and other model parameters can be modified within the corresponding scripts.



## Framework Adaptability and Cross-City Application

The proposed framework has been applied to two urban study areas: **Colombo Municipal Council (CMC), Sri Lanka, and Jakarta, Indonesia**. Although the overall modelling pipeline and methodological structure remain consistent across both study areas, certain model components are city- and context-specific and require recalibration when transferring the framework to a different geographical setting.

The main components requiring local adaptation include:

### 1. Vector–Host Transmission Parameters

The vector–host transmission parameter (`beta_v`) is modelled as a time-varying parameter incorporating a seasonal modulation factor.

The function `compute_beta_v_time_varying()` defines the temporal variation of this parameter to represent seasonal influences on dengue transmission dynamics.

The baseline transmission parameter, seasonal modulation, and periodic structure are calibrated separately according to the local epidemiological and climatic characteristics of each study area.

### 2. COVID-19 Exclusion Window

The COVID-19 exclusion period used for model evaluation is defined according to the local context of each study area.

The exclusion dates specified in the current implementation correspond to the Colombo (CMC) study area. These dates should be reviewed and adjusted when applying the framework to Jakarta or other geographical settings to account for differences in the timing and extent of COVID-19-related disruptions.

### 3. Climatic Variables and Adaptive Lag Structure

The climatic variables and their associated temporal lag structures are also context-dependent.

The adaptive lag selection mechanism, implemented through the `DynamicLagOptimizer` class, is used to identify relevant climatic lag relationships for each study area.

The climatic inputs, candidate lag ranges, and resulting seasonal lag patterns should be re-evaluated and calibrated using the corresponding local dengue and climatic datasets when transferring the framework to another city.

### Cross-City Implementation

The overall modelling architecture, temporal reconstruction procedure, adaptive lag selection approach, and physics-informed learning framework can be retained when applying the methodology to other urban settings.

However, city-specific epidemiological parameters, seasonal characteristics, climatic relationships, and evaluation configurations must be appropriately recalibrated to reflect local transmission dynamics.

Therefore, the framework provides an adaptable modelling approach for dengue forecasting across different urban environments rather than a fixed parameter configuration intended for universal application.


## Reproducibility

Fixed random seeds for NumPy and PyTorch are incorporated into the implementation to support reproducibility of the model training process.

However, exact reproduction of the reported results may also depend on:

- The original input datasets and their preprocessing.
- Python and library versions.
- Computational environment and hardware.
- Model initialization and optimization settings.
- Training and testing configurations.

For consistent evaluation, the same input data, preprocessing procedures, model configuration, and evaluation settings should be used.

## Requirements

The implementation uses Python and scientific computing and deep learning libraries.

The required packages should be installed according to the imports in the respective Python scripts.

A typical installation command is:

```bash
pip install numpy pandas scipy scikit-learn matplotlib torch
```

Additional packages may be required depending on the functions and modules used in the implementation.

## Research and Acknowledgement

This repository accompanies the research on dengue forecasting using a hybrid mechanistic and Physics-Informed Neural Network framework in the Colombo Municipal Council area, Sri Lanka.

The code is shared to promote research transparency, methodological reproducibility, and further development of physics-informed approaches for infectious disease forecasting.

## Contact

For questions regarding the implementation or research methodology, please contact the corresponding research team.
