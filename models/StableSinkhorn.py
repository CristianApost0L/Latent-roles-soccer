import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF

class StableSinkhorn(nn.Module):
    """
    Stable Sinkhorn Normalization in Log-Space.
    Args:
        n_iter: Number of Sinkhorn iterations
        temperature: Temperature parameter for Gumbel noise scaling
    """
    def __init__(self, n_iter=20, temperature=0.1):
        super().__init__()
        self.n_iter = n_iter
        self.temperature = temperature

    def forward(self, log_alpha, training=True, noise_factor=1.0):
        """
        Perform Sinkhorn normalization in log-space.
        Args:
            log_alpha: [B, N, N] - Logarithm of input affinity matrix
            training: Boolean indicating training mode
            noise_factor: Scaling factor for Gumbel noise
        Returns:
            P: [B, N, N] - Doubly stochastic matrix after Sinkhorn normalization
        """
        if training and noise_factor > 0:
            uniform = torch.rand_like(log_alpha)
            gumbel = -torch.log(-torch.log(uniform + 1e-9) + 1e-9) * noise_factor
            log_alpha = (log_alpha + gumbel) / self.temperature
        else:
            log_alpha = log_alpha / self.temperature

        Z = log_alpha
        for _ in range(self.n_iter):
            Z = Z - torch.logsumexp(Z, dim=-1, keepdim=True)
            Z = Z - torch.logsumexp(Z, dim=-2, keepdim=True)

        return torch.exp(Z)

print("StableSinkhorn defined (Log-Space version)")
