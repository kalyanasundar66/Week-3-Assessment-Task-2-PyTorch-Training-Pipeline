
"""
MLP model for Breast Cancer classification.

Architecture:
30 input features -> 64 -> 32 -> 1 output
"""

import torch
import torch.nn as nn


class MLP(nn.Module):

    def __init__(self, input_features=30):

        super().__init__()

        # First hidden layer
        self.layer1 = nn.Linear(input_features, 64)
        self.batch_norm1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)

        # Second hidden layer
        self.layer2 = nn.Linear(64, 32)
        self.batch_norm2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)

        # Output layer
        self.output_layer = nn.Linear(32, 1)

    def forward(self, x):

        x = self.layer1(x)
        x = self.batch_norm1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.layer2(x)
        x = self.batch_norm2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        # Return logits (no sigmoid here)
        x = self.output_layer(x)

        return x


# Count trainable parameters
def count_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# Test the model
if __name__ == "__main__":

    model = MLP(input_features=30)

    print("=" * 40)
    print("MLP NEURAL NETWORK")
    print("=" * 40)

    print(model)

    total_params = count_parameters(model)

    print("\nTrainable Parameters:", total_params)

    # Test with one batch
    sample_input = torch.randn(32, 30)

    model.eval()

    with torch.no_grad():
        output = model(sample_input)

    print("\nInput Shape:", sample_input.shape)
    print("Output Shape:", output.shape)

    print("\nModel created successfully!")
