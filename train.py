
"""
Training pipeline for Breast Cancer classification.

Features:
- Adam optimizer
- Binary Cross Entropy loss
- Training and validation
- Early stopping
- Best model checkpoint saving
- Training graphs
"""

from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from model import MLP
from dataset import prepare_data


# Project directories
BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_model.pth"


# Training configuration
EPOCHS = 40
LEARNING_RATE = 0.001
PATIENCE = 7


def train_model():

    # Reproducibility
    torch.manual_seed(42)

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 45)
    print("PYTORCH MODEL TRAINING")
    print("=" * 45)

    print("Using device:", device)

    # Load data
    train_loader, val_loader, scaler = prepare_data(
        batch_size=32
    )

    # Create model
    model = MLP(input_features=30).to(device)

    # Loss function and optimizer
    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Training history
    training_losses = []
    validation_accuracies = []

    best_accuracy = 0.0
    best_epoch = 0
    patience_counter = 0

    print("\nTraining started...\n")

    # Training loop
    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for features, labels in train_loader:

            features = features.to(device)
            labels = labels.to(device)

            # Reset gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(features)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            running_loss += loss.item() * features.size(0)

        # Average training loss
        epoch_loss = running_loss / len(train_loader.dataset)

        training_losses.append(epoch_loss)

        # Validation
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for features, labels in val_loader:

                features = features.to(device)
                labels = labels.to(device)

                outputs = model(features)

                # Convert logits to binary predictions
                predictions = (outputs >= 0).float()

                correct += (predictions == labels).sum().item()

                total += labels.size(0)

        validation_accuracy = correct / total

        validation_accuracies.append(validation_accuracy)

        # Check for improvement
        if validation_accuracy > best_accuracy:

            best_accuracy = validation_accuracy
            best_epoch = epoch + 1

            # Save best model weights
            torch.save(model.state_dict(), MODEL_PATH)

            patience_counter = 0

        else:

            patience_counter += 1

        # Display epoch results
        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Training Loss: {epoch_loss:.4f} | "
            f"Validation Accuracy: {validation_accuracy:.4f}"
        )

        # Early stopping
        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered!")
            break

    # Training summary
    print("\n" + "=" * 45)
    print("TRAINING COMPLETED")
    print("=" * 45)

    print("Best Epoch:", best_epoch)
    print("Best Validation Accuracy:", round(best_accuracy, 4))
    print("Best Validation Accuracy (%):", round(best_accuracy * 100, 2))

    print("Model saved at:", MODEL_PATH)

    # Plot training loss
    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, len(training_losses) + 1),
        training_losses,
        label="Training Loss"
    )

    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "training_loss.png",
        dpi=300
    )

    plt.close()

    # Plot validation accuracy
    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, len(validation_accuracies) + 1),
        validation_accuracies,
        label="Validation Accuracy"
    )

    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy Curve")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "validation_accuracy.png",
        dpi=300
    )

    plt.close()

    print("\nTraining graphs saved successfully!")

    return model, training_losses, validation_accuracies


# Run training
if __name__ == "__main__":

    train_model()
