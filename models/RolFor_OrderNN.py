import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF

class RolFor_OrderNN(nn.Module):
    """
    Role-based Forecasting Model with Learned Ordering via OrderNN and Sinkhorn.
    Args:        
        num_nodes: Number of players (graph nodes)
        in_features: Input feature dimension (e.g., 2 for (x,y) positions)
        hidden_dim: Hidden layer dimensionality
        pred_len: Prediction length (number of future waypoints)
        time_steps: Input time steps (historical length)
        sinkhorn_iter: Number of Sinkhorn iterations
    """
    def __init__(self, num_nodes=22, in_features=2, hidden_dim=256, pred_len=10, time_steps=60, sinkhorn_iter=20):
        super().__init__()
        self.num_nodes = num_nodes
        self.time_steps = time_steps
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        
        # --- 1. FEATURES FOR ORDERING NETWORK ---
        # Input: Pos (2) + Vel (2) + Team ID (1) + Ball Pos (2) + Ball Vel (2) + Ball Team ID (1)
        self.order_feat_dim = 10 
        
        self.order_net = nn.Sequential(
            nn.Linear(self.order_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_nodes) 
        )
        
        self.sinkhorn = StableSinkhorn(n_iter=sinkhorn_iter, temperature=0.1)
        
        # Role embedding layer
        self.role_emb = nn.Linear(5, hidden_dim)
        
        # Same architecture as previous models for prediction
        self.A_s = nn.Parameter(torch.randn(num_nodes, num_nodes) * 0.1)
        self.A_t = nn.Parameter(torch.eye(time_steps) * 0.1)
        
        self.gcn_layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(2)])
        
        self.tcn = TemporalConvNet(hidden_dim, hidden_dim, num_layers=4, kernel_size=3)
        self.tcn_proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        
        self.ball_embed = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU())
        self.head = nn.Linear(hidden_dim * 2, pred_len * 2)

    def _compute_order_logits(self, x_inputs_5d, x_ball_5d):
        """Compute order logits using the ordering network."""
        B, N, F = x_inputs_5d.shape
        ball_expanded = x_ball_5d.unsqueeze(1).repeat(1, N, 1)
        order_input = torch.cat([x_inputs_5d, ball_expanded], dim=-1) # [B, N, 10]
        logits = self.order_net(order_input)
        return logits

    def forward(self, x_players, x_ball, temperature=None, hard=False, noise_factor=1.0, **kwargs):
        """
        Forward pass of the RolFor_OrderNN model.
        Args:
            x_players: [B, T, N, F_in] - Player trajectories
            x_ball:    [B, T, 2]        - Ball trajectories 
            temperature: Optional temperature for Sinkhorn
            hard: Boolean indicating whether to use hard permutation
            noise_factor: Scaling factor for Gumbel noise
        Returns:
            pred:      [B, T_out, N, 2] - Predicted player trajectories
        """

        # 0. Handle missing data
        x_players = torch.nan_to_num(x_players, nan=0.0)
        x_ball = torch.nan_to_num(x_ball, nan=0.0)
        B, T, N, _ = x_players.shape
        device = x_players.device
        
        if temperature is not None:
            self.sinkhorn.temperature = temperature

        # --- A. FEATURE ENGINEERING ---

        # 1. Velocity History
        vel_hist = torch.cat([torch.zeros_like(x_players[:, :1]), x_players[:, 1:] - x_players[:, :-1]], dim=1)
        
        # 2. Team ID (0-10 Home=1, 11-21 Away=-1)
        team_id = torch.ones(B, T, N, 1, device=device)
        team_id[:, :, 11:, :] = -1.0 
        
        # Input Features for Ordering Network 
        x_inputs = torch.cat([x_players, vel_hist, team_id], dim=-1)
        
        # Ball context features
        if x_ball.dim() == 3:
             b_vel = torch.cat([torch.zeros_like(x_ball[:, :1]), x_ball[:, 1:] - x_ball[:, :-1]], dim=1)
             b_team = torch.zeros(B, T, 1, device=device) 
             b_inputs = torch.cat([x_ball, b_vel, b_team], dim=-1)
             b_last = b_inputs[:, -1] # [B, 5]
        else:
             b_last = torch.cat([x_ball, torch.zeros_like(x_ball), torch.zeros(B, 1, device=device)], dim=-1)

        # --- B. LEARNED ORDERING (STE) ---

        # 1. Compute Order Logits
        logits = self._compute_order_logits(x_inputs[:, -1], b_last)

        # 2. Sinkhorn Normalization to obtain Soft Permutation Matrix
        P_soft = self.sinkhorn(logits, training=self.training, noise_factor=noise_factor)
        
        # 3. Hard Permutation
        idx = P_soft.max(dim=-1)[1]
        P_hard = F.one_hot(idx, num_classes=N).float()
        
        # 4. Straight-Through Estimator Logic
        if not self.training or hard:
            P_matrix = P_hard
        else:
            # Forward: Hard | Backward: Soft
            P_matrix = (P_hard - P_soft).detach() + P_soft

        # --- C. TRAJECTORY PREDICTION ---

        # Apply Permutation
        x_ordered = torch.einsum('bnm,btmf->btnf', P_matrix, x_inputs)

        h = self.role_emb(x_ordered) # [B, T, N, H]
        
        # GCN with Spatio-Temporal Aggregation
        A_s_norm = F.softmax(self.A_s, dim=-1)
        A_t_norm = F.softmax(self.A_t, dim=-1)

        if T != self.time_steps:
             A_t_used = F.adaptive_avg_pool1d(A_t_norm.unsqueeze(0), T).squeeze(0)
        else: A_t_used = A_t_norm

        for gcn, norm in zip(self.gcn_layers, self.norms):
            h_trans = F.gelu(gcn(h))
            h_spatial = torch.einsum('nm, btmf -> btnf', A_s_norm, h_trans)
            h_spacetime = torch.einsum('lk, bkmf -> blmf', A_t_used, h_spatial)
            h = norm(h + h_spacetime)

        # Temporal Encoding
        h_tcn_in = h.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        h_encoded = self.tcn_proj(self.tcn(h_tcn_in)[:, -1, :])
        
        # Ball Context
        ball_emb = self.ball_embed(x_ball[:, -1, :]).repeat_interleave(N, dim=0)
        decoder_in = torch.cat([h_encoded, ball_emb], dim=1)
        delta_ordered = self.head(decoder_in).view(B, N, self.pred_len, 2)
        
        # Inverse Permutation
        delta_original = torch.einsum('bmn,bnlf->bmlf', P_matrix.transpose(1, 2), delta_ordered)

        last_pos = x_players[:, -1, :, 0:2]
        pred = last_pos.unsqueeze(2) + torch.cumsum(delta_original, dim=2)
        pred = pred.permute(0, 2, 1, 3)

        if kwargs.get('return_permutation', False):
             return pred, P_matrix, P_soft
             
        return pred

print("RolFor_OrderNN")
