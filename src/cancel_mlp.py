import pandas as pd 
import numpy as np
import joblib
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split
import torch.nn as nn
import json

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    average_precision_score
)



BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

train = pd.read_csv(DATA_DIR/"train.csv")
test = pd.read_csv(DATA_DIR/"test.csv")

print(train.shape)
print(test.shape)
print(train['cancelled'].value_counts())

# Separate features and target variable

exclude_cols = [
    "order_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min"
]

X_train = train.drop(columns=exclude_cols)
y_train = train["cancelled"]

X_test = test.drop(columns=exclude_cols)
y_test = test["cancelled"]

# Verify shapes
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# Verify target data type
print("Target data type:", y_train.dtype)

# Verify input features
print("Input features:", X_train.columns.tolist())


cancel_pipeline = joblib.load(
    MODEL_DIR / "cancel_pipeline.joblib"
)

print("the model is loaded")
print(cancel_pipeline.named_steps.keys())

feature_transformer = cancel_pipeline.named_steps["features"]

preprocessor = cancel_pipeline.named_steps["preprocessor"]

stage2_model = cancel_pipeline.named_steps["model"]

print("Feature transformer:", type(feature_transformer))

print("Preprocessor:", type(preprocessor))

print("Stage 2 model:", type(stage2_model))

print("Feature engineering function:",
      feature_transformer.func.__name__)

fitted_processing = cancel_pipeline[:-1]
print(fitted_processing.named_steps.keys())

X_train_processed = fitted_processing.transform(X_train)
X_test_processed = fitted_processing.transform(X_test)

print("Processed train shape",X_train_processed.shape)
print("processed test shape ", X_test_processed.shape)

print("Training data type:", type(X_train_processed))
print("Test data type:", type(X_test_processed))
print("Numerical data type:", X_train_processed.dtype)

input_dim = X_train_processed.shape[1]

print("Number of input neurons:", input_dim)

assert X_train_processed.shape[0] == len(y_train)

assert X_test_processed.shape[0] == len(y_test)

assert X_train_processed.shape[1] == X_test_processed.shape[1]

print("Preprocessing shape verification passed.")

X_train_processed = X_train_processed.astype(np.float32)

X_test_processed = X_test_processed.astype(np.float32)

print("Converted data type:", X_train_processed.dtype)

assert np.isfinite(X_train_processed).all()
assert np.isfinite(X_test_processed).all()

print("Numerical data verification passed.")

X_nn_train, X_nn_val, y_nn_train, y_nn_val = train_test_split(
    X_train_processed,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("NN training features:", X_nn_train.shape)
print("NN validation features:", X_nn_val.shape)

print("NN training target:", y_nn_train.shape)
print("NN validation target:", y_nn_val.shape)

print("NN training class distribution:")
print(y_nn_train.value_counts())

print("NN validation class distribution:")
print(y_nn_val.value_counts())

print("NN training cancellation rate:",
      y_nn_train.mean() * 100)

print("NN validation cancellation rate:",
      y_nn_val.mean() * 100)


# Convert input features into tensors

X_train_tensor = torch.from_numpy(X_nn_train)

X_val_tensor = torch.from_numpy(X_nn_val)

X_test_tensor = torch.from_numpy(X_test_processed)

# Convert target variables into tensors

y_train_tensor = torch.from_numpy(
    y_nn_train.to_numpy(dtype=np.float32)
).unsqueeze(1)

y_val_tensor = torch.from_numpy(
    y_nn_val.to_numpy(dtype=np.float32)
).unsqueeze(1)

y_test_tensor = torch.from_numpy(
    y_test.to_numpy(dtype=np.float32)
).unsqueeze(1)

print("Training feature tensor:", X_train_tensor.shape)
print("Training target tensor:", y_train_tensor.shape)

print("Validation feature tensor:", X_val_tensor.shape)
print("Validation target tensor:", y_val_tensor.shape)

print("Test feature tensor:", X_test_tensor.shape)
print("Test target tensor:", y_test_tensor.shape)

print("Feature dtype:", X_train_tensor.dtype)
print("Target dtype:", y_train_tensor.dtype)

assert X_train_tensor.shape[0] == y_train_tensor.shape[0]
assert X_val_tensor.shape[0] == y_val_tensor.shape[0]
assert X_test_tensor.shape[0] == y_test_tensor.shape[0]

assert X_train_tensor.dtype == torch.float32
assert y_train_tensor.dtype == torch.float32

assert y_train_tensor.shape[1] == 1

print("Tensor verification passed.")


class CancelMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        # Define hidden layer 1
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()

        # Hidden layer 2
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()

        # Output layer
        self.fc3 = nn.Linear(32, 1)
   
        
        # He (Kaiming) initialisation
        for layer in self.modules():

            if isinstance(layer, nn.Linear):

                nn.init.kaiming_normal_(
                        layer.weight,
                        mode="fan_in",
                        nonlinearity="relu"
                        )
                nn.init.zeros_(layer.bias)

    def forward(self, x):
    
        # Hidden layer 1
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        # Hidden layer 2
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        # Output layer
        x = self.fc3(x)

        return x



torch.manual_seed(42)

model = CancelMLP(input_dim)

print(model)

print("The model printed sucessfully")
actual_param_count = sum(
    p.numel() for p in model.parameters()
)

print("Actual parameter count:", actual_param_count)

####Calculation of parameter manually

fc1_params = (input_dim * 64) + 64
bn1_params = 2 * 64
fc2_params = (64*32)+32
bn2_params = (2*32)
fc3_params = (32*1)+1
manual_param_count = fc1_params+bn1_params+fc2_params+bn2_params+fc3_params
print("The manaual paramcount:")
print("fc1_parms:",fc1_params)
print("bn1_parms:",bn1_params)
print("fc2_parms:",fc2_params)
print("bn2_parms:",bn2_params)
print("fc3_parms:",fc3_params)

assert manual_param_count == actual_param_count

print("Parameter count verification passed.")

model.eval()

with torch.no_grad():
    sample_output = model(X_train_tensor[:5])

print("Sample logits:", sample_output)
print("Output shape:", sample_output.shape)

assert sample_output.shape == (5, 1)
assert torch.isfinite(sample_output).all()

print("Forward pass verification passed.")


# ==================================================
# Task 18 - Loss function and optimiser
# ==================================================

# Calculate class counts from NN training subset
n_negative = int((y_train_tensor == 0).sum().item())
n_positive = int((y_train_tensor == 1).sum().item())

assert n_positive > 0

# Positive class weight
positive_weight = n_negative / n_positive

pos_weight = torch.tensor(
    [positive_weight],
    dtype=torch.float32
)

# Weighted binary cross-entropy
criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

# Adam optimiser
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nTask 18 - Loss and Optimiser")
print("Negative samples:", n_negative)
print("Positive samples:", n_positive)
print("Positive class weight:", positive_weight)
print("Loss function:", criterion)
print("Optimiser:", type(optimizer).__name__)
print("Learning rate:", optimizer.param_groups[0]["lr"])


# ==================================================
# Task 19 - DataLoader
# ==================================================

from torch.utils.data import TensorDataset, DataLoader

BATCH_SIZE = 256

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

val_dataset = TensorDataset(
    X_val_tensor,
    y_val_tensor
)

test_dataset = TensorDataset(
    X_test_tensor,
    y_test_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nTask 19 - DataLoader")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))

# Verify first training batch
batch_X, batch_y = next(iter(train_loader))

print("Batch feature shape:", batch_X.shape)
print("Batch target shape:", batch_y.shape)

assert batch_X.shape == (256, input_dim)
assert batch_y.shape == (256, 1)

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_X, batch_y in loader:

        # Step 1: Zero gradients
        optimizer.zero_grad()

        # Step 2: Forward pass
        logits = model(batch_X)

        # Step 3: Calculate loss
        loss = criterion(logits, batch_y)

        # Step 4: Backpropagation
        loss.backward()

        # Step 5: Update parameters
        optimizer.step()

        total_loss += loss.item() * batch_X.size(0)
        total_samples += batch_X.size(0)

    return total_loss / total_samples

from sklearn.metrics import average_precision_score


def evaluate_model(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_probabilities = []
    all_targets = []

    with torch.no_grad():

        for batch_X, batch_y in loader:

            logits = model(batch_X)

            loss = criterion(logits, batch_y)

            probabilities = torch.sigmoid(logits)

            total_loss += loss.item() * batch_X.size(0)
            total_samples += batch_X.size(0)

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

            all_targets.append(
                batch_y.cpu().numpy()
            )

    all_probabilities = np.concatenate(
        all_probabilities
    ).ravel()

    all_targets = np.concatenate(
        all_targets
    ).ravel()

    avg_loss = total_loss / total_samples

    pr_auc = average_precision_score(
        all_targets,
        all_probabilities
    )

    return avg_loss, pr_auc

val_loss, val_pr_auc = evaluate_model(
    model,
    val_loader,
    criterion
)

print("\nInitial Model Verification")
print(f"Validation loss: {val_loss:.6f}")
print(f"Validation PR-AUC: {val_pr_auc:.6f}")

assert np.isfinite(val_loss)
assert 0 <= val_pr_auc <= 1

print("Validation function verification passed.")


# ==================================================
# Task 20 - Learning rate scheduler
# ==================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
    threshold=0.0,
    min_lr=1e-6
)

print("\nTask 20 - Learning Rate Scheduler")
print("Scheduler:", type(scheduler).__name__)

MAX_EPOCHS = 60
PATIENCE = 8

best_val_pr_auc = -float("inf")
best_epoch = 0
epochs_without_improvement = 0

training_history = []

early_stopping_epoch = None
best_val_logits = None

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "cancel_mlp.pt"

# ==================================================
# Task 20 - Model training
# ==================================================

print("\nStarting Neural Network Training")

for epoch in range(1, MAX_EPOCHS + 1):

    # Learning rate used for this epoch
    lr_used = optimizer.param_groups[0]["lr"]

    # Train for one epoch
    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    # Evaluate on validation data
    val_loss, val_pr_auc = evaluate_model(
        model,
        val_loader,
        criterion
    )

    assert np.isfinite(train_loss)
    assert np.isfinite(val_loss)
    assert np.isfinite(val_pr_auc)

    # Check whether validation PR-AUC improved
    if val_pr_auc > best_val_pr_auc:

        best_val_pr_auc = val_pr_auc
        best_epoch = epoch

        epochs_without_improvement = 0

        # Save best model weights
        torch.save(
            model.state_dict(),
            model_path
        )

        # Store validation logits for verification
        model.eval()

        with torch.no_grad():
            best_val_logits = model(
                X_val_tensor
            ).detach().clone()

    else:

        epochs_without_improvement += 1

    # Update learning rate
    scheduler.step(val_pr_auc)

    current_lr = optimizer.param_groups[0]["lr"]

    # Store epoch metrics
    training_history.append({
        "Epoch": epoch,
        "Training Loss": train_loss,
        "Validation Loss": val_loss,
        "Validation PR-AUC": val_pr_auc,
        "Learning Rate": lr_used,
        "Next Learning Rate": current_lr,
        "Epochs Without Improvement":
            epochs_without_improvement
    })

    # Print epoch metrics
    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"Val PR-AUC: {val_pr_auc:.6f} | "
        f"LR: {lr_used:.8f} | "
        f"Next LR: {current_lr:.8f} | "
        f"Patience: "
        f"{epochs_without_improvement}/{PATIENCE}"
    )

    # Early stopping
    if epochs_without_improvement >= PATIENCE:

        early_stopping_epoch = epoch

        print(
            f"\nEarly stopping triggered "
            f"at epoch {epoch}"
        )

        break


print("\nTraining Summary")

print("Total epochs trained:", len(training_history))

print("Best epoch:", best_epoch)

print(f"Best validation PR-AUC: {best_val_pr_auc:.6f}")

print("Early stopping epoch:", early_stopping_epoch)

print("Best model saved to:", model_path)

assert model_path.exists()

training_history_df = pd.DataFrame(
    training_history
)

print("\nEpoch-wise Training Metrics")

print(
    training_history_df.to_markdown(
        index=False,
        floatfmt=".6f"
    )
)

# ==================================================
# Task 20 - Reload model verification
# ==================================================

reloaded_model = CancelMLP(input_dim)

reloaded_model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)

reloaded_model.eval()

with torch.no_grad():

    reloaded_val_logits = reloaded_model(
        X_val_tensor
    )

# Calculate maximum absolute difference
max_logit_difference = torch.max(
    torch.abs(
        best_val_logits - reloaded_val_logits
    )
).item()

print("\nModel Reload Verification")

print(
    "Maximum absolute logit difference:",
    max_logit_difference
)

assert torch.allclose(
    best_val_logits,
    reloaded_val_logits,
    atol=1e-6,
    rtol=0
)

print("Model reload verification passed.")

# Verify saved model performance
reloaded_val_loss, reloaded_val_pr_auc = evaluate_model(
    reloaded_model,
    val_loader,
    criterion
)

print(
    f"Reloaded validation PR-AUC: "
    f"{reloaded_val_pr_auc:.6f}"
)

assert np.isclose(
    reloaded_val_pr_auc,
    best_val_pr_auc,
    atol=1e-6,
    rtol=0
)

print("Best model performance verification passed.")



# ==================================================
# Task 21 - Neural network threshold optimisation
# ==================================================


FN_COST = 120
FP_COST = 15

reloaded_model.eval()

with torch.no_grad():

    nn_val_logits = reloaded_model(X_val_tensor)

    nn_val_probabilities = torch.sigmoid(
        nn_val_logits
    ).cpu().numpy().ravel()

nn_val_targets = y_val_tensor.cpu().numpy().ravel()

assert np.isfinite(nn_val_probabilities).all()

assert len(nn_val_probabilities) == len(nn_val_targets)

print("\nTask 21 - Validation Predictions")

print("Validation predictions:", len(nn_val_probabilities))

print("Minimum probability:", nn_val_probabilities.min())

print("Maximum probability:", nn_val_probabilities.max())

threshold_results = []

thresholds = np.arange(5, 96) / 100

for threshold in thresholds:

    predictions = (
        nn_val_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        nn_val_targets,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fn * FN_COST
        + fp * FP_COST
    )

    cost_per_1000 = (
        total_cost / len(nn_val_targets)
    ) * 1000

    threshold_results.append({

        "Threshold": threshold,

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,

        "Precision": precision_score(
            nn_val_targets,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            nn_val_targets,
            predictions,
            zero_division=0
        ),

        "Total Cost (INR)": total_cost,

        "Cost per 1000 Orders (INR)": cost_per_1000
    })


nn_threshold_df = pd.DataFrame(
    threshold_results
)

nn_threshold_df = nn_threshold_df.sort_values(
    by=["Total Cost (INR)", "Threshold"],
    ascending=[True, True]
).reset_index(drop=True)

best_nn_threshold = float(
    nn_threshold_df.iloc[0]["Threshold"]
)

assert len(nn_threshold_df) == 91

print("\nTop 10 Neural Network Thresholds")

print(
    nn_threshold_df.head(10).to_markdown(
        index=False,
        floatfmt=".4f"
    )
)

print(
    "\nOptimised Neural Network Threshold:",
    best_nn_threshold
)

threshold_path = MODEL_DIR / "cancel_threshold.json"

with open(threshold_path, "r") as file:

    threshold_config = json.load(file)

stage2_threshold = float(
    threshold_config["threshold"]
)

print("\nStage 2 Model")

print(
    "Model:",
    type(cancel_pipeline.named_steps["model"]).__name__
)

print("Stage 2 Threshold:", stage2_threshold)

# Stage 2 Logistic Regression probabilities

stage2_test_probabilities = (
    cancel_pipeline.predict_proba(X_test)[:, 1]
)

# Stage 3 Neural Network probabilities

reloaded_model.eval()

with torch.no_grad():

    nn_test_logits = reloaded_model(X_test_tensor)

    nn_test_probabilities = torch.sigmoid(
        nn_test_logits
    ).cpu().numpy().ravel()


test_targets = y_test_tensor.cpu().numpy().ravel()

assert len(stage2_test_probabilities) == len(test_targets)

assert len(nn_test_probabilities) == len(test_targets)

assert np.isfinite(stage2_test_probabilities).all()

assert np.isfinite(nn_test_probabilities).all()

assert np.array_equal(
    test_targets,
    y_test.to_numpy()
)

print("\nTest Prediction Verification")

print("Stage 2 predictions:", len(stage2_test_probabilities))

print("Stage 3 predictions:", len(nn_test_probabilities))

print("Actual test targets:", len(test_targets))

print("Test prediction verification passed.")

def calculate_test_metrics(
    model_name,
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fn * FN_COST
        + fp * FP_COST
    )

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return {

        "Model": model_name,

        "Threshold": threshold,

        "PR-AUC": average_precision_score(
            y_true,
            probabilities
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,

        "Total Cost (INR)": total_cost,

        "Cost per 1000 Orders (INR)": cost_per_1000
    }

stage2_metrics = calculate_test_metrics(

    "Default Logistic Regression",

    test_targets,

    stage2_test_probabilities,

    stage2_threshold
)


stage3_metrics = calculate_test_metrics(

    "PyTorch Neural Network",

    test_targets,

    nn_test_probabilities,

    best_nn_threshold
)


comparison_df = pd.DataFrame([
    stage2_metrics,
    stage3_metrics
])

print("\nTask 21 - Final Model Comparison")

print(
    comparison_df.to_markdown(
        index=False,
        floatfmt=".4f"
    )
)

nn_threshold_config = {

    "model": "CancelMLP",

    "threshold": best_nn_threshold,

    "input_dim": input_dim,

    "best_epoch": best_epoch,

    "validation_pr_auc": float(best_val_pr_auc),

    "false_negative_cost": FN_COST,

    "false_positive_cost": FP_COST,

    "threshold_selection": "Validation minimum business cost"
}

with open(
    MODEL_DIR / "cancel_mlp_threshold.json",
    "w"
) as file:

    json.dump(
        nn_threshold_config,
        file,
        indent=4
    )

print("Neural network threshold saved successfully.")


# ==================================================
# Stage 3 - Final Markdown Report
# ==================================================

architecture_df = pd.DataFrame([

    ["Input", 16, "Preprocessed features"],

    ["Hidden Layer 1", 64, "Linear + BatchNorm + ReLU"],

    ["Hidden Layer 2", 32, "Linear + BatchNorm + ReLU"],

    ["Output Layer", 1, "Linear (raw logits)"]

], columns=[
    "Layer",
    "Neurons",
    "Operation"
])


parameter_df = pd.DataFrame([

    ["Linear Layer 1", "16 × 64 + 64", 1088],

    ["BatchNorm Layer 1", "64 + 64", 128],

    ["Linear Layer 2", "64 × 32 + 32", 2080],

    ["BatchNorm Layer 2", "32 + 32", 64],

    ["Output Layer", "32 × 1 + 1", 33]

], columns=[
    "Layer",
    "Parameter Calculation",
    "Trainable Parameters"
])


manual_parameter_count = int(
    parameter_df["Trainable Parameters"].sum()
)

actual_parameter_count = sum(
    p.numel() for p in reloaded_model.parameters()
)

assert manual_parameter_count == actual_parameter_count


lr_cost = stage2_metrics[
    "Cost per 1000 Orders (INR)"
]

nn_cost = stage3_metrics[
    "Cost per 1000 Orders (INR)"
]

cost_savings = nn_cost - lr_cost

cost_savings_percentage = (
    cost_savings / nn_cost
) * 100

total_cost_savings = (
    stage3_metrics["Total Cost (INR)"]
    - stage2_metrics["Total Cost (INR)"]
)

lr_pr_auc = stage2_metrics["PR-AUC"]

nn_pr_auc = stage3_metrics["PR-AUC"]

pr_auc_improvement = (
    (lr_pr_auc - nn_pr_auc) / nn_pr_auc
) * 100


REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

report_path = (
    REPORT_DIR / "partB_neural_challenger.md"
)

markdown = f"""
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

{architecture_df.to_markdown(index=False)}

Batch normalisation is applied before ReLU in both
hidden layers.

The output layer produces a single raw logit without
batch normalisation or ReLU.

He (Kaiming) normal initialisation was applied to
the linear layer weights. Biases were initialised
to zero.

### Parameter Count

{parameter_df.to_markdown(index=False)}

The number of parameters in a linear layer is:

    input_features * output_features + output_features

Batch normalisation contributes two trainable
parameters per feature: scale and shift.

- Manual parameter count: {manual_parameter_count}
- Actual parameter count: {actual_parameter_count}
- Parameter count assertion: Passed
- Forward pass verification: Passed
- Sample output shape: (5, 1)

## Task 18 - Loss Function and Optimiser

The training dataset contains an imbalanced
binary cancellation target.

| Parameter | Value |
|---|---:|
| Negative training samples | {n_negative} |
| Positive training samples | {n_positive} |
| Positive class weight | {positive_weight:.6f} |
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
| Training | {len(train_dataset)} | {input_dim} | {len(train_loader)} |
| Validation | {len(val_dataset)} | {input_dim} | {len(val_loader)} |
| Test | {len(test_dataset)} | {input_dim} | {len(test_loader)} |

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
| Maximum epochs | {MAX_EPOCHS} |
| Early stopping patience | {PATIENCE} |
| Scheduler | ReduceLROnPlateau |
| Scheduler mode | max |
| Scheduler patience | 3 |
| Reduction factor | 0.5 |
| Minimum learning rate | 0.000001 |
| Monitoring metric | Validation PR-AUC |

### Epoch-wise Training Metrics

{training_history_df.to_markdown(
    index=False,
    floatfmt=(".0f", ".6f", ".6f", ".6f",
              ".8f", ".8f", ".0f")
)}

### Training Summary

- Total epochs trained: {len(training_history)}
- Best epoch: {best_epoch}
- Best validation PR-AUC: {best_val_pr_auc:.6f}
- Early stopping epoch: {early_stopping_epoch}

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
| Maximum absolute validation logit difference | {max_logit_difference:.10f} |
| Required tolerance | 0.000001 |
| Reloaded validation PR-AUC | {reloaded_val_pr_auc:.6f} |
| Logit equivalence assertion | Passed |
| Validation performance assertion | Passed |

## Task 21 - Final Model Comparison

### Threshold Optimisation

The neural network threshold was selected using
validation predictions and the same business
cost objective used in Stage 2.

- False negative cost: INR {FN_COST}
- False positive cost: INR {FP_COST}
- Threshold range: 0.05 to 0.95
- Threshold increment: 0.01
- Tie-breaking rule: Lower threshold

Business cost:

    Total cost = FN * 120 + FP * 15

    Cost per 1000 = Total cost / Number of orders * 1000

### Top 10 Validation Thresholds

{nn_threshold_df.head(10).to_markdown(
    index=False,
    floatfmt=".4f"
)}

Selected neural network threshold:
{best_nn_threshold:.2f}

Saved Stage 2 Logistic Regression threshold:
{stage2_threshold:.2f}

Neither threshold was optimised using test labels.

### Final Test Performance

Both models were evaluated on the same
{len(test_targets)} test orders.

{comparison_df.to_markdown(
    index=False,
    floatfmt=".4f"
)}

### Business Impact

| Metric | Value |
|---|---:|
| Total cost savings (INR) | {total_cost_savings:.2f} |
| Savings per 1000 orders (INR) | {cost_savings:.2f} |
| Cost reduction versus neural network (%) | {cost_savings_percentage:.2f} |
| Relative PR-AUC improvement (%) | {pr_auc_improvement:.2f} |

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
"""

report_path.write_text(
    markdown,
    encoding="utf-8"
)

print("\nStage 3 Markdown report generated:")

print(report_path)

assert report_path.exists()

print("Report verification passed.")