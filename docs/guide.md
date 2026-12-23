# Learning regression with Carbo

[Back to README](../README.md)

Carbo uses **supervised learning** to teach a model how to predict a numerical value. This type of prediction is called regression.

## Understand the data

Each row in a dataset represents an example. The **features** are its inputs, and the **target** is the value the model learns to predict.

For example, the production dataset contains the material type, mass and emission factor. Its target is calculated as:

```text
target = mass × emission factor
```

The five draft datasets cover production, factory transport, manufacturing, site transport and construction. Their calculated targets make them suitable for learning how models approximate a formula.

## Train a model

1. Choose a dataset in Carbo.
2. Select a regressor, or choose **Compare all models**.
3. Set the test set to 20% and keep the random seed at 42.
4. Click **Train and evaluate**.

Carbo removes invalid and duplicate rows, then splits the remaining data into a training set (80%) and a test set (20%). The training set teaches the model, while the test set measures performance on unseen examples.

In the training pipeline, category names become numerical indicators through one-hot encoding, and numerical features are scaled. Both transformations are fitted on the training set. Using the same random seed reproduces the split.

## Compare models

| Model | How it learns |
| --- | --- |
| Mean baseline | Predicts the average training target. |
| Linear regression | Fits a linear relationship between inputs and target. |
| K-nearest neighbors | Predicts using the five most similar training examples. |
| Decision tree | Splits data using a series of rules. |
| Random forest | Averages predictions from many decision trees. |
| Gradient boosting | Builds trees that progressively reduce prediction errors. |

The mean baseline provides a starting point for comparison.

## Read the results

| Metric | Meaning | Better value |
| --- | --- | --- |
| MAE | Average absolute prediction error | Lower |
| RMSE | Prediction error with greater emphasis on large mistakes | Lower |
| R² | How well the model explains variation in the target | Higher |

An R² score of 0.9806 indicates that roughly 98% of the variation in the held-out targets is explained by the model.

The prediction table shows a calculated target, the model's prediction and the difference between them.

## Experiment

- Compare all models on the same dataset and split.
- Change the test size or random seed and observe how results change.
- Examine individual prediction errors alongside the overall metrics.
- Try another dataset to see how different features affect performance.

## Evaluation limitations

The draft dataset targets are calculated from the same numeric inputs supplied to the model. Therefore, a high R² on a held-out split measures how well the model approximates those calculated values. Real-world accuracy would require independently measured emissions and validation on representative data.

Each experiment uses one holdout split. Comparing results across several random seeds can show how sensitive the results are to the chosen split.