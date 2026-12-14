
"""
PyTorch MLP vs Logistic Regression
Week 3 - Task 2: PyTorch Training Pipeline
"""

import torch
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from dataset import prepare_data
from model import MLP


def collect_data(loader):
    """Collect features and labels from a DataLoader."""

    features_list = []
    labels_list = []

    for features, labels in loader:
        features_list.append(features.numpy())
        labels_list.append(labels.numpy())

    X = np.concatenate(features_list, axis=0)
    y = np.concatenate(labels_list, axis=0).flatten()

    return X, y


def main():

    print("=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # 1. Load the same dataset split
    train_loader, val_loader, scaler = prepare_data(
        batch_size=32
    )

    X_train, y_train = collect_data(train_loader)
    X_val, y_val = collect_data(val_loader)

    print("\nDataset Information")
    print("-" * 40)
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Number of features:", X_train.shape[1])

    # 2. Load trained PyTorch MLP
    model = MLP(input_features=30).to(device)

    checkpoint = torch.load(
        "models/best_model.pth",
        map_location=device,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    # 3. Evaluate PyTorch model
    with torch.no_grad():

        X_tensor = torch.tensor(
            X_val,
            dtype=torch.float32
        ).to(device)

        outputs = model(X_tensor)
        probabilities = torch.sigmoid(outputs)

        mlp_predictions = (
            probabilities >= 0.5
        ).int().cpu().numpy().flatten()

    mlp_accuracy = accuracy_score(
        y_val,
        mlp_predictions
    )

    # 4. Train Logistic Regression
    logistic_model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    logistic_model.fit(X_train, y_train)

    logistic_predictions = logistic_model.predict(X_val)

    logistic_accuracy = accuracy_score(
        y_val,
        logistic_predictions
    )

    # 5. Display comparison
    print("\nMODEL PERFORMANCE COMPARISON")
    print("=" * 50)

    print(
        f"PyTorch MLP Accuracy: "
        f"{mlp_accuracy * 100:.2f}%"
    )

    print(
        f"Logistic Regression Accuracy: "
        f"{logistic_accuracy * 100:.2f}%"
    )

    print("\nAccuracy Difference:")
    print(
        f"{abs(mlp_accuracy - logistic_accuracy) * 100:.2f}%"
    )

    # 6. Verify saved model predictions
    reloaded_model = MLP(input_features=30).to(device)

    reloaded_model.load_state_dict(
        checkpoint["model_state_dict"]
        if "model_state_dict" in checkpoint
        else checkpoint
    )

    reloaded_model.eval()

    with torch.no_grad():

        reloaded_outputs = reloaded_model(X_tensor)

        reloaded_probabilities = torch.sigmoid(
            reloaded_outputs
        )

        reloaded_predictions = (
            reloaded_probabilities >= 0.5
        ).int().cpu().numpy().flatten()

    reloaded_accuracy = accuracy_score(
        y_val,
        reloaded_predictions
    )

    predictions_identical = np.array_equal(
        mlp_predictions,
        reloaded_predictions
    )

    print("\nSAVED MODEL VERIFICATION")
    print("=" * 50)

    print(
        f"Original MLP Accuracy: "
        f"{mlp_accuracy * 100:.2f}%"
    )

    print(
        f"Reloaded MLP Accuracy: "
        f"{reloaded_accuracy * 100:.2f}%"
    )

    print(
        "Predictions identical:",
        predictions_identical
    )

    print(
        "Accuracy identical:",
        mlp_accuracy == reloaded_accuracy
    )

    if predictions_identical:
        print("\nModel reload verification successful!")
    else:
        print("\nWarning: Predictions do not match.")

    print("\nMODEL COMPARISON COMPLETED!")
    print("=" * 50)


if __name__ == "__main__":
    main()
