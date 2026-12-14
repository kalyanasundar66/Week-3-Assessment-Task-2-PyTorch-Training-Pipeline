# PyTorch Training Pipeline – Breast Cancer Classification

## 1. Project Overview

This project implements an end-to-end deep learning training pipeline using PyTorch and the Breast Cancer Wisconsin Diagnostic dataset.

The objective is to understand how to prepare data, create custom PyTorch datasets, build a neural network, train and evaluate the model, save model weights, and compare performance with a traditional Machine Learning algorithm.

The project covers the complete workflow, from raw dataset preparation to model evaluation and saved model verification.

## 2. Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## 3. Dataset Information

**Dataset:** Breast Cancer Wisconsin Diagnostic Dataset

| Description | Value |
|---|---:|
| Total samples | 569 |
| Total columns | 31 |
| Input features | 30 |
| Target classes | 2 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Training samples | 455 |
| Validation samples | 114 |
| Batch size | 32 |

**Target classes:**
- Malignant
- Benign

The dataset was divided into training and validation subsets. Feature scaling was applied during preprocessing.

## 4. Project Structure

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

## 5. Implementation

### 5.1 Data Preparation

Implemented in `dataset.py`.

- Loaded the Breast Cancer Wisconsin dataset.
- Checked dataset shape, missing values, and duplicate records.
- Separated input features and target labels.
- Scaled the input features.
- Implemented a custom `CsvDataset` class using `torch.utils.data.Dataset`.
- Implemented `__len__()` and `__getitem__()`.
- Created training and validation DataLoaders.
- Used a batch size of 32 and enabled shuffling for the training DataLoader.

**Data preparation results:**

- Training samples: 455
- Validation samples: 114
- Number of features: 30
- Training batches: 15
- Validation batches: 4

### 5.2 Neural Network Architecture

Implemented in `model.py`.

Created a custom `MLP` class using `torch.nn.Module`.

**Network architecture:**

```text
Input Layer (30 Features)
          |
     Linear (30 → 64)
          |
     BatchNorm1d (64)
          |
        ReLU
          |
     Dropout (0.3)
          |
     Linear (64 → 32)
          |
     BatchNorm1d (32)
          |
        ReLU
          |
     Dropout (0.2)
          |
     Linear (32 → 1)
          |
        Output
```

**Model configuration:**

| Parameter | Value |
|---|---|
| Input features | 30 |
| First hidden layer | 64 neurons |
| Second hidden layer | 32 neurons |
| Output neurons | 1 |
| Activation | ReLU |
| Regularization | Dropout |
| Normalization | BatchNorm1d |
| Trainable parameters | 4,289 |

### 5.3 Model Training

Implemented in `train.py`.

The model was trained using the Adam optimizer and Binary Cross Entropy with Logits loss.

**Training configuration:**

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss function | BCEWithLogitsLoss |
| Maximum epochs | 40 |
| Batch size | 32 |
| Execution device | CPU |
| Early stopping | Enabled |

**Training workflow:**

1. Clear previous gradients using `optimizer.zero_grad()`.
2. Perform forward propagation.
3. Calculate the training loss.
4. Perform backward propagation using `loss.backward()`.
5. Update model weights using `optimizer.step()`.
6. Calculate validation accuracy.
7. Save the best-performing model.
8. Apply early stopping when validation performance stops improving.

**Actual training results:**

- Best epoch: 5
- Best validation accuracy: 96.49%
- Early stopping triggered at epoch 12.
- Model checkpoint saved successfully.

### 5.4 Model Evaluation

Implemented in `evaluate.py`.

The trained model was evaluated using the validation dataset.

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

**Validation accuracy: 96.49%**

#### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Malignant | 0.93 | 0.98 | 0.95 | 42 |
| Benign | 0.99 | 0.96 | 0.97 | 72 |
| Macro Average | 0.96 | 0.97 | 0.96 | 114 |
| Weighted Average | 0.97 | 0.96 | 0.97 | 114 |

#### Confusion Matrix

```text
[[41  1]
 [ 3 69]]
```

**Interpretation:**

- 41 malignant cases were correctly classified.
- 1 malignant case was incorrectly classified.
- 3 benign cases were incorrectly classified.
- 69 benign cases were correctly classified.

### 5.5 Model Saving and Loading

The trained model was saved using PyTorch `state_dict`.

The saved weights were loaded into a newly initialized MLP model, and the reloaded model was evaluated using the validation dataset.

**Model reload verification:**

```text
Original MLP Accuracy: 96.49%
Reloaded MLP Accuracy: 96.49%

Predictions identical: True
Accuracy identical: True

Model reload verification successful!
```

The verification confirms that the saved model can be restored successfully and produces identical predictions.

### 5.6 Model Comparison

Implemented in `compare_models.py`.

The PyTorch MLP was compared against Scikit-learn Logistic Regression using the same training and validation split.

| Model | Validation Accuracy |
|---|---:|
| PyTorch MLP | 96.49% |
| Logistic Regression | 98.25% |

**Comparison analysis:**

Logistic Regression achieved a higher validation accuracy than the PyTorch MLP on this dataset.

This demonstrates that traditional Machine Learning algorithms can perform competitively against neural networks on structured tabular datasets.

## 6. Training Visualizations

Training loss and validation accuracy were monitored throughout model training.

### Training Loss Curve

![Training Loss Curve](results/training_loss.png)

The training loss decreased during training, indicating that the model learned patterns from the training data.

### Validation Accuracy Curve

![Validation Accuracy Curve](results/validation_accuracy.png)

The model achieved its best validation accuracy of 96.49%.

## 7. How to Run the Project

### Step 1: Clone the Repository

```powershell
git clone https://github.com/kalyanasundar66/Week-3-Assessment-Task-2-PyTorch-Training-Pipeline.git
```

### Step 2: Navigate to the Project Directory

```powershell
cd Week-3-Assessment-Task-2-PyTorch-Training-Pipeline
```

### Step 3: Create a Virtual Environment

```powershell
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 6: Execute the Complete Pipeline

```powershell
python main.py
```

### Individual Script Execution

Each component can also be executed separately:

```powershell
python dataset.py
python model.py
python train.py
python evaluate.py
python compare_models.py
```

**Note:** Run the training script before evaluation and model comparison if the saved model checkpoint does not exist.

## 8. Concepts Learned

- PyTorch tensors
- Custom Dataset implementation
- DataLoader and batching
- Neural network architecture using `nn.Module`
- Linear layers and activation functions
- Batch Normalization
- Dropout regularization
- Forward propagation
- Backpropagation
- Adam optimizer
- Training and validation loops
- Early stopping
- Model checkpointing
- Saving and loading `state_dict`
- Classification metrics
- Scikit-learn model comparison

## 9. Conclusion

Successfully implemented an end-to-end PyTorch training pipeline using the Breast Cancer Wisconsin Diagnostic dataset.

The MLP achieved **96.49% validation accuracy** with 4,289 trainable parameters. Early stopping was successfully applied, and the trained model was saved and reloaded with identical predictions and validation accuracy.

The Logistic Regression model achieved 98.25% validation accuracy, demonstrating that traditional Machine Learning algorithms can perform competitively on structured classification problems.

This project provided practical experience in dataset preparation, neural network development, model training, evaluation, and model persistence using PyTorch.

## 10. Author

**Kalyana Sundar**

GitHub: https://github.com/kalyanasundar66

**Project:** Week 3 – Assessment Task 2: PyTorch Training Pipeline

**Status:** Completed