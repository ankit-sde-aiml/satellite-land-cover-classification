# Satellite Land Cover Classification

CPU-only classical ML research comparing central-pixel spectral features with spatial-spectral neighborhoods.

## Dataset
UCI Statlog (Landsat Satellite): https://doi.org/10.24432/C55887. Original train/test split: 4435/2000; 36 features, four bands for each of nine pixels. Labels: 1,2,3,4,5,7. Central pixel columns 17–20 (one-based).

## Run
```sh
python -m pip install -r requirements.txt
python -m src.data
python -m src.eda
python -m unittest discover -s tests
```
EDA uses training data only. Test data is reserved for final evaluation. Spatial overlap may exist across the supplied split; geographic generalization cannot be established because coordinates are absent.

## Status
Day 1 scaffold and Day 2 EDA implementation developed with AI assistance. Actual dataset download and real-data EDA pending network access. No model performance claims yet.
