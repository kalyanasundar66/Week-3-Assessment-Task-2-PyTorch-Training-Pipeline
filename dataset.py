
"""
Dataset preparation for PyTorch Training Pipeline.

This file:
1. Loads the Breast Cancer dataset.
2. Saves the dataset as a CSV file.
3. Creates a custom CsvDataset class.
4. Scales the input features.
5. Creates training and validation DataLoaders.
"""

from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(exist_ok=True)

CSV_PATH = DATA_DIR / "breast_cancer.csv"


# Load and save the Breast Cancer dataset
def create_dataset():

    if CSV_PATH.exists():
        print("Dataset already exists. Loading CSV file.")
        return pd.read_csv(CSV_PATH)

    print("Downloading/loading Breast Cancer dataset...")

    cancer = load_breast_cancer()

    data = pd.DataFrame(
        cancer.data,
        columns=cancer.feature_names
    )

    data["target"] = cancer.target

    data.to_csv(CSV_PATH, index=False)

    print("Dataset saved successfully!")
    return data


# Custom PyTorch Dataset
class CsvDataset(Dataset):

    def __init__(self, features, labels):

        self.features = torch.tensor(
            features,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.float32
        ).reshape(-1, 1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):

        return self.features[index], self.labels[index]


# Prepare training and validation DataLoaders
def prepare_data(batch_size=32):

    data = create_dataset()

    print("\nDATASET INFORMATION")
    print("-------------------")
    print("Dataset shape:", data.shape)
    print("Missing values:", data.isnull().sum().sum())
    print("Duplicate rows:", data.duplicated().sum())

    # Separate features and target
    X = data.drop("target", axis=1).values
    y = data["target"].values

    # Split data before scaling to avoid data leakage
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Scale features using training data only
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # Create custom Dataset objects
    train_dataset = CsvDataset(X_train, y_train)
    val_dataset = CsvDataset(X_val, y_val)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    print("\nDATA PREPARATION RESULTS")
    print("------------------------")
    print("Total samples:", len(data))
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Number of features:", X_train.shape[1])
    print("Batch size:", batch_size)
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    return train_loader, val_loader, scaler


# Test the dataset preparation
if __name__ == "__main__":

    train_loader, val_loader, scaler = prepare_data()

    # Check one training batch
    features, labels = next(iter(train_loader))

    print("\nBATCH VERIFICATION")
    print("------------------")
    print("Feature batch shape:", features.shape)
    print("Label batch shape:", labels.shape)

    print("\nDataset and DataLoaders created successfully!")
