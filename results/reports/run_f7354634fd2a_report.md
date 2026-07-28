# Experiment Report

**Generated:** 2026-07-28 22:28:25.396379+00:00
**Prompt version:** v1
**Confidence:** HIGH

## Winner: logistic_regression

**f1:** 0.7080

## Summary

Logistic regression significantly outperforms the other models with an F1 score of 0.71, compared to 0.58 for the next best option. It also achieves the highest accuracy (72%) and ROC-AUC (0.77). The model trains nearly 15 times faster than random forest, making it both more accurate and efficient. This is a clear winner for deployment.

## Tradeoffs

- Logistic regression is 15x faster than random forest but sacrifices only minimal predictive power (F1: 0.71 vs 0.58)
- Random forest and gradient boosting have similar F1 scores (~0.58) but random forest is slower (0.13s vs 0.06s) without accuracy gains

## Recommendations

- Deploy logistic regression to production immediately—it offers the best balance of accuracy and speed
- Investigate why random forest and gradient boosting underperform; consider feature engineering or hyperparameter tuning to close the 13-point F1 gap
- Monitor logistic regression's recall (0.69) in production; if false negatives become costly, retrain with class weight adjustment to improve sensitivity