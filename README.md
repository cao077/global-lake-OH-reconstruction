# Global Lake Steady-State Hydroxyl Radical ([•OH]ss) Reconstruction (2004–2024)

This repository contains the core inference and statistical aggregation code for reconstructing global lake steady-state hydroxyl radical concentrations (`[•OH]ss`, in M) across 2004–2024 using a trained 10-predictor XGBoost model.

## Repository Structure

- `reconstruct_global_lake_oh.py`: Main script for annual global lake `[•OH]ss` prediction, one-pass lake-level OLS trend estimation, and balanced 21-year panel aggregation.
- `requirements.txt`: Required Python dependencies.
- `models/`: Directory for the trained model bundle (`OH_XGBoost_Model_Bundle.pkl`).

## Input Predictors

Annual prediction requires finite values for all 10 predictors per lake (`Hylak_id`):
1. `Depth_avg`: Average lake depth (m)
2. `Res_time`: Hydraulic residence time (days)
3. `Cropland_Pct`: Watershed cropland percentage (%)
4. `Forest_Pct`: Watershed forest percentage (%)
5. `GHM_Index`: Global Human Modification index
6. `PET_mm_sum`: Annual potential evapotranspiration (mm)
7. `Precip_mm_sum`: Annual precipitation (mm)
8. `SRAD_Wm2`: Mean downward shortwave radiation (W m⁻²)
9. `lst_mean_annual_c`: Mean annual lake surface water temperature (°C)
10. `DOC_pred_mgL`: Predicted dissolved organic carbon concentration (mg L⁻¹)

## Usage

```bash
pip install -r requirements.txt

python reconstruct_global_lake_oh.py \
  --env-dir data/annual_lake_predictors \
  --doc-dir data/annual_doc_predictions \
  --model-bundle models/OH_XGBoost_Model_Bundle.pkl \
  --output-dir outputs
