
# Part B - Stage 3: Neural Network Challenger

## Objective

Develop a PyTorch neural network for cancellation-risk
classification and compare its predictive performance
and business operating cost against the best Stage 2
classification model.

The challenger uses the same original training and
test datasets and the fitted Stage 2 preprocessing
pipeline.

## Task 17 - Neural Network Architecture

The neural network was implemented by subclassing
torch.nn.Module.

### Architecture

| Layer          |   Neurons | Operation                 |
|:---------------|----------:|:--------------------------|
| Input          |        16 | Preprocessed features     |
| Hidden Layer 1 |        64 | Linear + BatchNorm + ReLU |
| Hidden Layer 2 |        32 | Linear + BatchNorm + ReLU |
| Output Layer   |         1 | Linear (raw logits)       |

Batch normalisation is applied before ReLU in both
hidden layers.

The output layer produces a single raw logit without
batch normalisation or ReLU.

He (Kaiming) normal initialisation was applied to
the linear layer weights. Biases were initialised
to zero.

### Parameter Count

| Layer             | Parameter Calculation   |   Trainable Parameters |
|:------------------|:------------------------|-----------------------:|
| Linear Layer 1    | 16 × 64 + 64            |                   1088 |
| BatchNorm Layer 1 | 64 + 64                 |                    128 |
| Linear Layer 2    | 64 × 32 + 32            |                   2080 |
| BatchNorm Layer 2 | 32 + 32                 |                     64 |
| Output Layer      | 32 × 1 + 1              |                     33 |

The number of parameters in a linear layer is:

    input_features * output_features + output_features

Batch normalisation contributes two trainable
parameters per feature: scale and shift.

- Manual parameter count: 3393
- Actual parameter count: 3393
- Parameter count assertion: Passed
- Forward pass verification: Passed
- Sample output shape: (5, 1)

## Task 18 - Loss Function and Optimiser

The training dataset contains an imbalanced
binary cancellation target.

| Parameter | Value |
|---|---:|
| Negative training samples | 7153 |
| Positive training samples | 501 |
| Positive class weight | 14.277445 |
| Loss function | BCEWithLogitsLoss |
| Optimiser | Adam |
| Initial learning rate | 0.001 |

The positive class weight was calculated as the
number of negative samples divided by the number
of positive samples in the neural network training
subset.

BCEWithLogitsLoss combines sigmoid and binary
cross-entropy in a numerically stable operation.

## Task 19 - Mini-Batch Training

The original training dataset was divided into
80 percent training and 20 percent validation
using stratified sampling with random_state=42.

| Dataset | Samples | Features | Batches |
|---|---:|---:|---:|
| Training | 7654 | 16 | 30 |
| Validation | 1914 | 16 | 8 |
| Test | 2392 | 16 | 10 |

Batch size: 256.

Training batches were shuffled. Validation and test
batches were not shuffled.

The training loop performs the following operations
in the required order:

1. optimizer.zero_grad()
2. Forward pass
3. Loss calculation
4. loss.backward()
5. optimizer.step()

The model uses model.train() during training.

Validation uses model.eval() and torch.no_grad()
to disable gradient tracking and prevent updates
to the model parameters and batch normalisation
running statistics.

## Task 20 - Scheduler and Early Stopping

### Training Configuration

| Parameter | Value |
|---|---:|
| Maximum epochs | 60 |
| Early stopping patience | 8 |
| Scheduler | ReduceLROnPlateau |
| Scheduler mode | max |
| Scheduler patience | 3 |
| Reduction factor | 0.5 |
| Minimum learning rate | 0.000001 |
| Monitoring metric | Validation PR-AUC |

### Epoch-wise Training Metrics

|   Epoch |   Training Loss |   Validation Loss |   Validation PR-AUC |   Learning Rate |   Next Learning Rate |   Epochs Without Improvement |
|--------:|----------------:|------------------:|--------------------:|----------------:|---------------------:|-----------------------------:|
|       1 |        1.393197 |          1.151762 |            0.209197 |      0.00100000 |           0.00100000 |                            0 |
|       2 |        1.211487 |          1.118317 |            0.210645 |      0.00100000 |           0.00100000 |                            0 |
|       3 |        1.174027 |          1.117163 |            0.205834 |      0.00100000 |           0.00100000 |                            1 |
|       4 |        1.148678 |          1.111436 |            0.207539 |      0.00100000 |           0.00100000 |                            2 |
|       5 |        1.134295 |          1.118853 |            0.203539 |      0.00100000 |           0.00100000 |                            3 |
|       6 |        1.127161 |          1.111679 |            0.208779 |      0.00100000 |           0.00050000 |                            4 |
|       7 |        1.118256 |          1.113256 |            0.207487 |      0.00050000 |           0.00050000 |                            5 |
|       8 |        1.120002 |          1.117328 |            0.204654 |      0.00050000 |           0.00050000 |                            6 |
|       9 |        1.111123 |          1.114117 |            0.206690 |      0.00050000 |           0.00050000 |                            7 |
|      10 |        1.109894 |          1.115856 |            0.205058 |      0.00050000 |           0.00025000 |                            8 |

### Training Summary

- Total epochs trained: 10
- Best epoch: 2
- Best validation PR-AUC: 0.210645
- Early stopping epoch: 10

The scheduler reduced the learning rate after
epoch 6 from 0.001 to 0.0005.

A second reduction to 0.00025 occurred after
epoch 10, but no further epoch was executed.

Early stopping triggered at epoch 10 after eight
consecutive epochs without improvement following
the best validation PR-AUC at epoch 2.

The training loss decreased, but validation
PR-AUC did not improve beyond epoch 2, suggesting
that further training did not improve generalisation.

### Model Checkpoint and Reload Verification

The best model weights were saved to:

    models/cancel_mlp.pt

A fresh CancelMLP model was constructed and the
saved state dictionary was loaded.

| Verification | Result |
|---|---:|
| Maximum absolute validation logit difference | 0.0000000000 |
| Required tolerance | 0.000001 |
| Reloaded validation PR-AUC | 0.210645 |
| Logit equivalence assertion | Passed |
| Validation performance assertion | Passed |

## Task 21 - Final Model Comparison

### Threshold Optimisation

The neural network threshold was selected using
validation predictions and the same business
cost objective used in Stage 2.

- False negative cost: INR 120
- False positive cost: INR 15
- Threshold range: 0.05 to 0.95
- Threshold increment: 0.01
- Tie-breaking rule: Lower threshold

Business cost:

    Total cost = FN * 120 + FP * 15

    Cost per 1000 = Total cost / Number of orders * 1000

### Top 10 Validation Thresholds

|   Threshold |        TN |       FP |      FN |      TP |   Precision |   Recall |   Total Cost (INR) |   Cost per 1000 Orders (INR) |
|------------:|----------:|---------:|--------:|--------:|------------:|---------:|-------------------:|-----------------------------:|
|      0.5800 | 1539.0000 | 250.0000 | 71.0000 | 54.0000 |      0.1776 |   0.4320 |         12270.0000 |                    6410.6583 |
|      0.6100 | 1593.0000 | 196.0000 | 78.0000 | 47.0000 |      0.1934 |   0.3760 |         12300.0000 |                    6426.3323 |
|      0.5600 | 1510.0000 | 279.0000 | 68.0000 | 57.0000 |      0.1696 |   0.4560 |         12345.0000 |                    6449.8433 |
|      0.6200 | 1611.0000 | 178.0000 | 81.0000 | 44.0000 |      0.1982 |   0.3520 |         12390.0000 |                    6473.3542 |
|      0.5700 | 1519.0000 | 270.0000 | 70.0000 | 55.0000 |      0.1692 |   0.4400 |         12450.0000 |                    6504.7022 |
|      0.6000 | 1574.0000 | 215.0000 | 77.0000 | 48.0000 |      0.1825 |   0.3840 |         12465.0000 |                    6512.5392 |
|      0.6800 | 1676.0000 | 113.0000 | 90.0000 | 35.0000 |      0.2365 |   0.2800 |         12495.0000 |                    6528.2132 |
|      0.6700 | 1668.0000 | 121.0000 | 90.0000 | 35.0000 |      0.2244 |   0.2800 |         12615.0000 |                    6590.9091 |
|      0.6300 | 1619.0000 | 170.0000 | 84.0000 | 41.0000 |      0.1943 |   0.3280 |         12630.0000 |                    6598.7461 |
|      0.6900 | 1687.0000 | 102.0000 | 93.0000 | 32.0000 |      0.2388 |   0.2560 |         12690.0000 |                    6630.0940 |

Selected neural network threshold:
0.58

Saved Stage 2 Logistic Regression threshold:
0.11

Neither threshold was optimised using test labels.

### Final Test Performance

Both models were evaluated on the same
2392 test orders.

| Model                       |   Threshold |   PR-AUC |   Recall |   Precision |   TN |   FP |   FN |   TP |   Total Cost (INR) |   Cost per 1000 Orders (INR) |
|:----------------------------|------------:|---------:|---------:|------------:|-----:|-----:|-----:|-----:|-------------------:|-----------------------------:|
| Default Logistic Regression |      0.1100 |   0.2374 |   0.4841 |      0.2088 | 1947 |  288 |   81 |   76 |              14040 |                    5869.5652 |
| PyTorch Neural Network      |      0.5800 |   0.2004 |   0.4459 |      0.1790 | 1914 |  321 |   87 |   70 |              15255 |                    6377.5084 |

### Business Impact

| Metric | Value |
|---|---:|
| Total cost savings (INR) | 1215.00 |
| Savings per 1000 orders (INR) | 507.94 |
| Cost reduction versus neural network (%) | 7.96 |
| Relative PR-AUC improvement (%) | 18.47 |

### Methodological Limitations

The assignment requires reuse of the fitted Stage 2
preprocessing pipeline. Consequently, preprocessing
statistics were learned from the complete original
training dataset, including records subsequently
assigned to the neural network validation subset.

The neural network was fitted on only 80 percent
of the original training dataset, whereas the
final Stage 2 classifier was fitted on the complete
original training dataset.

These differences should be considered when
interpreting the model comparison.

The test dataset was not used to select neural
network weights or optimise its threshold.

### Deployment Recommendation

Default Logistic Regression is recommended for
production deployment. It achieved a higher test
PR-AUC (0.2374 versus 0.2004), recall (48.41%
versus 44.59%) and precision (20.88% versus
17.90%) than the neural network.

Logistic Regression reduced business cost from
INR 6,377.51 to INR 5,869.57 per 1,000 orders,
representing approximately 7.96 percent savings.

Its coefficients also provide greater
interpretability, supporting debugging, monitoring
and responsible AI assessments. Its simpler
architecture is expected to require fewer
computational resources, although inference
latency was not benchmarked.

The neural network should be retained as an
experimental challenger rather than deployed.
Future evaluation may investigate additional
training data, feature improvements and probability
calibration.

## Saved Artefacts

| Artefact | Purpose |
|---|---|
| models/cancel_mlp.pt | Best neural network weights |
| models/cancel_mlp_threshold.json | Neural network threshold configuration |
| models/cancel_pipeline.joblib | Production cancellation classifier |
| models/cancel_threshold.json | Production classification threshold |

## Final Conclusion

The neural network challenger was successfully
implemented, trained, evaluated and verified.

Default Logistic Regression remains the selected
cancellation-risk model for Part E deployment.
