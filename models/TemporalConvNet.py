import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF

class CausalConv1d(nn.Module):
    """
    Causal 1D convolution with left-padding to preserve temporal ordering.
    
    Ensures that predictions at time t depend only on observations at times ≤ t,
    maintaining the autoregressive property required for trajectory forecasting.
    """
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, 
                              padding=self.padding, dilation=dilation)
    
    def forward(self, x):
        out = self.conv(x)
        return out[:, :, :-self.padding] if self.padding > 0 else out


class TCNBlock(nn.Module):
    """
    Residual TCN block with dilated causal convolutions.
    
    Implements the architecture from Bai et al. (2018), combining:
    - Dilated causal convolutions for exponential receptive field growth
    - Residual connections for gradient flow
    - Batch normalization for training stability
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        
        # Residual projection for dimension matching
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        
    def forward(self, x):
        # x: [B, C, T]
        res = self.residual(x)
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        return out + res


class TemporalConvNet(nn.Module):
    """
    Temporal Convolutional Network with exponentially dilated convolutions.
    
    Architecture based on Bai et al. (2018) "An Empirical Evaluation of Generic
    Convolutional and Recurrent Networks for Sequence Modeling".
    
    Key properties:
    - Causal convolutions preserve temporal ordering
    - Exponential dilation factors (1, 2, 4, 8, ...) enable efficient modeling
      of long-range temporal dependencies
    - Parallelizable computation across time steps (unlike recurrent networks)
    - Stable gradient propagation via residual connections
    
    Args:
        input_dim: Dimensionality of input features
        hidden_dim: Hidden layer dimensionality
        num_layers: Number of TCN blocks (determines receptive field)
        kernel_size: Convolution kernel size
        dropout: Dropout probability for regularization
    """
    def __init__(self, input_dim, hidden_dim, num_layers=4, kernel_size=3, dropout=0.1):
        super().__init__()
        
        layers = []
        for i in range(num_layers):
            in_ch = input_dim if i == 0 else hidden_dim
            dilation = 2 ** i  # Exponential dilation: 1, 2, 4, 8, ...
            layers.append(TCNBlock(in_ch, hidden_dim, kernel_size, dilation, dropout))
        
        self.network = nn.Sequential(*layers)
        self.output_dim = hidden_dim
        
    def forward(self, x):
        """
        Args:
            x: [B, T, C] - Input temporal sequence
        Returns:
            out: [B, T, hidden_dim] - Extracted temporal features
        """
        # Transpose to [B, C, T] for Conv1d
        x = x.transpose(1, 2)
        out = self.network(x)
        # Transpose back to [B, T, C]
        return out.transpose(1, 2)


print("Temporal Convolutional Network defined")
