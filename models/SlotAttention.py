import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF

class SlotAttention(nn.Module):
    """
    Slot Attention Module from Locatello et al. (2020).
    Args:
        num_slots: Number of slots
        slot_dim: Dimensionality of each slot
        input_dim: Dimensionality of input features
        num_iterations: Number of attention iterations
        hidden_dim: Hidden layer dimensionality in MLP
        epsilon: Small constant for numerical stability
    """
    def __init__(self, num_slots, slot_dim, input_dim, num_iterations=3, hidden_dim=128, epsilon=1e-8):
        super().__init__()
        
        self.num_slots = num_slots
        self.num_iterations = num_iterations
        self.slot_dim = slot_dim
        self.epsilon = epsilon
        self.slots_mu = nn.Parameter(torch.randn(1, 1, slot_dim))
        self.slots_sigma = nn.Parameter(torch.randn(1, 1, slot_dim))

        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(input_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(input_dim, slot_dim, bias=False)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        hidden_dim = max(slot_dim, hidden_dim)
        
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, slot_dim)
        )

        self.norm_input = nn.LayerNorm(input_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_pre_ff = nn.LayerNorm(slot_dim)

    def forward(self, inputs, num_slots=None, temperature=1.0):
        """
        Forward pass of Slot Attention.
        Args:
            inputs: [Batch, N_Players, Input_Dim] - Input features
            num_slots: Optional number of slots to use (overrides self.num_slots)
            temperature: Temperature for attention softmax
        Returns:
            slots: [Batch, Num_Slots, Slot_Dim] - Output slot representations
            attn: [Batch, Num_Slots, N_Players] - Attention weights
        """
        # inputs: [Batch, N_Players, Input_Dim]
        B, N, D = inputs.shape
        n_s = num_slots if num_slots is not None else self.num_slots
        mu = self.slots_mu.expand(B, n_s, -1)
        sigma = self.slots_sigma.expand(B, n_s, -1).abs()
        slots = mu + sigma * torch.randn_like(mu)
        inputs = self.norm_input(inputs)
        k = self.to_k(inputs) # [B, N, D]
        v = self.to_v(inputs) # [B, N, D]
        
        attn = None
        for _ in range(self.num_iterations):
            slots_prev = slots
            slots = self.norm_slots(slots)
            q = self.to_q(slots)
            dots = torch.einsum('bsd,bnd->bsn', q, k) * (self.slot_dim ** -0.5)
            dots = dots / temperature
            attn = F.softmax(dots, dim=1) + self.epsilon
            attn_w = attn / attn.sum(dim=-1, keepdim=True) # [B, S, N]
            updates = torch.einsum('bsn,bnd->bsd', attn_w, v)
            
            slots = self.gru(
                updates.reshape(-1, self.slot_dim),
                slots_prev.reshape(-1, self.slot_dim)
            )
            slots = slots.reshape(B, n_s, self.slot_dim)
            slots = slots + self.mlp(self.norm_pre_ff(slots))
        
        return slots, attn

print("SlotAttention defined")
