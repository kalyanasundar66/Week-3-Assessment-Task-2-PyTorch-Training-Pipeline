
"""
Model Evaluation
PyTorch Training Pipeline - Week 3 Task 2
"""

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from dataset import prepare_data
from model import MLP


def evaluate_model():

    print("=" * 45)
    print("MODEL EVALUATION")
    print("=" * 45)

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Load validation data
    train_loader, val_loader, scaler = prepare_data(
        batch_size=32
    )

    # Create model
    model = MLP(input_features=30).to(device)

    # Load saved model
    model_path = "models/best_model.pth"

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    # Support either a state_dict or checkpoint dictionary
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    actual_values = []
    predicted_values = []

    # Evaluate model
    with torch.no_grad():

        for features, labels in val_loader:

            features = features.to(device)
            labels = labels.to(device)

            outputs = model(features)

            probabilities = torch.sigmoid(outputs)

            predictions = (probabilities >= 0.5).int()

            actual_values.extend(
                labels.cpu().numpy().flatten()
            )

            predicted_values.extend(
                predictions.cpu().numpy().flatten()
            )

    # Calculate accuracy
    accuracy = accuracy_score(
        actual_values,
        predicted_values
    )

    print("\nVALIDATION RESULTS")
    print("-" * 45)

    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Validation Accuracy (%): {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            actual_values,
            predicted_values,
            target_names=["Malignant", "Benign"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(actual_values, predicted_values))

    # Verify saved model predictions
    print("\nMODEL EVALUATION COMPLETED!")
    print("=" * 45)


if __name__ == "__main__":
    evaluate_model()
