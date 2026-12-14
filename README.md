# PyTorch Training Pipeline

## Project Overview

This project implements an end-to-end deep learning training pipeline using PyTorch and the Breast Cancer Wisconsin dataset.

The objective is to understand how to prepare data, create custom PyTorch datasets, build a neural network, train and evaluate the model, save model weights, and compare performance with a traditional Machine Learning algorithm.

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Dataset Information

**Dataset:** Breast Cancer Wisconsin Dataset

| Description | Value |
|---|---:|
| Total samples | 569 |
| Input features | 30 |
| Target classes | 2 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Training samples | 455 |
| Validation samples | 114 |
| Batch size | 32 |

## Project Structure

```text
PyTorch Training Pipeline/
│
├── dataset.py
├── model.py
├── train.py
├── evaluate.py
├── compare_models.py
├── main.py
│
├── data/
│   └── breast_cancer.csv
│
├── models/
│   └── best_model.pth
│
├── results/
│   ├── training_loss.png
│   └── validation_accuracy.png
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Implementation

### 1. Data Preparation

- Loaded the Breast Cancer Wisconsin dataset.
- Checked missing values and duplicate records.
- Scaled the input features.
- Implemented a custom `CsvDataset` class using `torch.utils.data.Dataset`.
- Implemented `__len__()` and `__getitem__()`.
- Created training and validation DataLoaders.

### 2. Neural Network Architecture

Implemented a custom `MLP` class using `torch.nn.Module`.

The architecture includes:

- Linear layers
- Batch Normalization
- ReLU activation
- Dropout regularization
- Output layer

**Trainable parameters:** 4,289

### 3. Model Training

- Optimizer: Adam
- Maximum epochs: 40
- Loss function: Binary Cross Entropy with Logits
- Batch size: 32
- Early stopping implemented.
- Training loss and validation accuracy monitored.

### 4. Model Evaluation

Evaluated the trained model using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

### 5. Model Saving and Loading

Saved the trained model using PyTorch `state_dict`.

Loaded the saved weights into a new model instance and verified that the original and reloaded models produced identical predictions.

### 6. Model Comparison

Compared the PyTorch MLP against Scikit-learn Logistic Regression using the same training and validation split.

## Results

### PyTorch MLP

| Metric | Result |
|---|---:|
| Trainable Parameters | 4,289 |
| Best Epoch | 5 |
| Best Validation Accuracy | 96.49% |
| Training Samples | 455 |
| Validation Samples | 114 |

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Malignant | 0.93 | 0.98 | 0.95 |
| Benign | 0.99 | 0.96 | 0.97 |

### Confusion Matrix

```text
[[41  1]
 [ 3 69]]
```

### Model Comparison

| Model | Validation Accuracy |
|---|---:|
| PyTorch MLP | 96.49% |
| Logistic Regression | 98.25% |

Logistic Regression achieved a higher validation accuracy on this particular split.

### Model Reload Verification

```text
Original MLP Accuracy: 96.49%
Reloaded MLP Accuracy: 96.49%

Predictions identical: True
Accuracy identical: True
```

## How to Run the Project

### Step 1: Create Virtual Environment

```powershell
python -m venv .venv
```

### Step 2: Activate Environment

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Run Complete Pipeline

```powershell
python main.py
```

### Individual Execution

```powershell
python dataset.py
python model.py
python train.py
python evaluate.py
python compare_models.py
```

## Concepts Learned

- PyTorch tensors
- Custom Dataset implementation
- DataLoader and batching
- Neural network architecture using nn.Module
- Linear layers and activation functions
- Batch Normalization and Dropout
- Forward propagation
- Backpropagation
- Adam optimizer
- Training and validation loops
- Early stopping
- Model state_dict saving and loading
- Model evaluation
- Scikit-learn model comparison

## Conclusion

Successfully implemented an end-to-end PyTorch training pipeline using the Breast Cancer Wisconsin dataset.

The MLP achieved 96.49% validation accuracy. Model saving and reloading were verified successfully, with identical predictions and accuracy.

The project provided practical experience in building, training, evaluating, and managing neural network models using PyTorch.