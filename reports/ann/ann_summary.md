# NestWorth — Deep Learning Evaluation Report

## Dataset

- Training samples: 4000
- Original features: 15
- Processed features: 34
- Cross-validation: 5 folds
- Random state: 42

## Methodology

- Median numerical imputation
- Standard scaling
- One-hot encoding
- Regression target scaling
- Fold-wise preprocessing
- Separate early-stopping validation
- Hyperparameter optimization

## Best Regression Model

- Model: REG_Tuned_4
- Mean CV R2: 0.8756
- Mean RMSE: 14.4686
- Mean MAE: 10.4784

## Best Classification Model

- Model: CLS_Tuned_4
- Mean CV ROC-AUC: 0.7318
- Mean accuracy: 0.6727
- Mean F1: 0.6681

## Leaderboard Estimates

- Initial holdout: 64.8736
- Initial CV: 65.7536
- Optimized CV: 66.9608
- Pooled OOF: 66.9673

## Limitations

- Hyperparameters selected using the reported CV folds.
- CV results may contain model-selection optimism.
- Final test performance has not been evaluated.
- ANN preprocessing is separate from the shared pipeline.
- Each CV model uses 2560 fitting samples and
  640 early-stopping samples.