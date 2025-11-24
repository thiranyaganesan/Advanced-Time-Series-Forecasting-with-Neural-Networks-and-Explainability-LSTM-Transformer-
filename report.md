# Project Report — Advanced Time Series Forecasting

## Overview
This corrected submission implements a reproducible pipeline for multi-step time series forecasting using both LSTM and Transformer architectures. It includes robust preprocessing, train/validation/test splitting suitable for sequence models, hyperparameter tuning with Optuna, explainability via SHAP, and benchmarking with a SARIMA baseline.

## Methods
- Data: synthetic series with multiple periodic components + noise.
- Preprocessing: MinMax scaling and careful sequence windowing that preserves temporal order and avoids leakage.
- Models: a production-quality LSTM and a lightweight Transformer encoder for sequence regression.
- Tuning: Optuna study to search over sequence length, hidden size, number of layers, and learning rate.
- Explainability: SHAP KernelExplainer example demonstrates how to attribute predictions to input time steps (requires additional wrapper for PyTorch model to numpy).
- Benchmarking: SARIMA baseline implemented with statsmodels; compare RMSE/MAE.

## Results & Evaluation
Provide a table of RMSE / MAE for trained models vs SARIMA here after running experiments. Use the evaluation utilities included.

## Deployment notes
- Save PyTorch model state_dict and scaler for inference.
- For real-time deployment, use a sliding-window inference service with batching.
- Consider TorchScript or ONNX export for production.

## Reproducibility
- Use the provided `requirements.txt` and set seeds in `generate_synthetic_data` for deterministic results.
