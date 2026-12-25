import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF
from models.TemporalConvNet import TemporalConvNet

class RolFor_Ball_Distance(nn.Module):
    """
    Role-based Forecasting Model with Heuristic Ball Distance Permutation.
    Args:        
        num_nodes: Number of players (graph nodes)
        in_features: Input feature dimension (e.g., 2 for (x,y) positions)
        hidden_dim: Hidden layer dimensionality
        pred_len: Prediction length (number of future waypoints)
        time_steps: Input time steps (historical length)
        number_layer_tcn: Number of TCN layers
        kernel_size_tcn: Kernel size for TCN
        num_gcn_layers: Number of GCN layers
        dropout_tcn: Dropout probability for TCN layers
        dropout_proj: Dropout probability for projection layer
    """
    def __init__(self, 
                 # Dimensional parameters
                 num_nodes=CONF["NUM_NODES"], 
                 in_features=CONF["IN_FEATURES"], 
                 hidden_dim=CONF["HIDDEN_DIM"], 
                 pred_len=CONF["pred_len"], 
                 time_steps=CONF["past_len"],

                 # TCN parameters
                 number_layer_tcn=CONF["TCN_LAYERS"],
                 kernel_size_tcn=CONF["TCN_KERNEL"],

                 # GCN parameters
                 num_gcn_layers=CONF["GCN_LAYERS"],

                 # Dropouts
                 dropout_tcn=CONF["DROPOUT_TCN"],
                 dropout_proj=CONF["DROPOUT_PROJ"],

                 **kwargs):

        super().__init__()

        self.num_nodes = num_nodes      # number of players
        self.pred_len = pred_len        # prediction length    
        self.time_steps = time_steps    # input time steps
        self.hidden_dim = hidden_dim    # hidden dimension
        
        # Role embedding layer
        self.role_emb = nn.Linear(in_features, hidden_dim)
        
        # Learnable adjacency matrix (spatial and temporal)
        # Near-identity start: softmax(0.1 * eye) is almost uniform and averages all frames together
        self.A_s = nn.Parameter(torch.randn(num_nodes, num_nodes) * 0.1 + 3.0 * torch.eye(num_nodes))
        self.A_t = nn.Parameter(torch.eye(time_steps) * 5.0)

        # Graph Convolutional Network layers
        self.gcn_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_gcn_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_gcn_layers)
        ])
        
        # Temporal Convolutional Network for sequential modeling
        self.tcn = TemporalConvNet(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=number_layer_tcn,
            kernel_size=kernel_size_tcn,
            dropout=dropout_tcn
        )
        
        # Projection layer after TCN
        self.tcn_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_proj)
        )
        
        # Ball state embedding module
        self.ball_embed = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU()
        )
        
        # Prediction head
        self.head = nn.Linear(hidden_dim * 2, pred_len * 2)

    def _compute_heuristic_P(self, x_players, x_ball):
        """
        Compute permutation matrix P based on heuristic distance from ball.
        Args:
            x_players: [B, N, 2] - Player positions at last time step
            x_ball:    [B, 2]    - Ball position at last time step
        Returns:
            P:         [B, N, N] - Permutation matrices
        """
        B, N, _ = x_players.shape
        device = x_players.device
        P = torch.zeros(B, N, N, device=device)
        
        # Handle missing data by assigning large distance
        x_players = torch.nan_to_num(x_players, nan=1000.0)
        
        # Fixed indices for home/away teams
        idx_home = torch.arange(11, device=device)
        idx_away = torch.arange(11, 22, device=device)
        
        # Ball distances
        dists = torch.norm(x_players - x_ball.unsqueeze(1), dim=-1)
        
        for b in range(B):
            d = dists[b]
            pos = x_players[b]
            
            # Attackers and Defenders based on average distance to ball
            if d[idx_home].mean() < d[idx_away].mean():
                att_indices = idx_home
                def_indices = idx_away.tolist()
            else:
                att_indices = idx_away
                def_indices = idx_home.tolist()
            
            # Order attackers by proximity to ball
            att_dists = d[att_indices]
            sorted_local = torch.argsort(att_dists)
            sorted_att = att_indices[sorted_local]
            
            # Greedy Matching
            role_counter = 0
            
            for att_i in sorted_att:
                # 1. Assign Attacker
                P[b, role_counter, att_i] = 1.0
                role_counter += 1
                if role_counter >= N: break
                
                # 2. Find closest Defender
                att_p = pos[att_i]
                best_def = -1
                min_def_dist = float('inf')
                best_list_idx = -1
                
                for i, def_i in enumerate(def_indices):
                    curr_dist = torch.norm(att_p - pos[def_i]).item()
                    if curr_dist < min_def_dist:
                        min_def_dist = curr_dist
                        best_def = def_i
                        best_list_idx = i
                
                if best_def != -1:
                    # Assegn Defender
                    P[b, role_counter, best_def] = 1.0
                    role_counter += 1
                    def_indices.pop(best_list_idx)
            
            # Assign remaining Defenders
            for leftover_def in def_indices:
                if role_counter < N:
                    P[b, role_counter, leftover_def] = 1.0
                    role_counter += 1
                    
        return P

    def forward(self, x_players, x_ball, **kwargs):
        """
        Forward pass of the RolFor_Ball_Distance model.
        Args:
            x_players: [B, T, N, F_in] - Player trajectories
            x_ball:    [B, T, 2]        - Ball trajectories
        Returns:
            pred:      [B, T_out, N, 2] - Predicted player trajectories

        """
        # Handle missing data
        OUT_OF_BOUNDS = 5.0
        x_players = torch.nan_to_num(x_players, nan=OUT_OF_BOUNDS)
        x_ball = torch.nan_to_num(x_ball, nan=OUT_OF_BOUNDS)

        B, T, N, F_in = x_players.shape

        # 1. Compute Permutation Matrix
        # Greedy matching reads single values in a loop: on the GPU each read is a sync
        P_matrix = self._compute_heuristic_P(x_players[:, -1].cpu(), x_ball[:, -1].cpu()).to(x_players.device)

        # 2. Apply Permutation
        x_ordered = torch.einsum('bnm,btmf->btnf', P_matrix, x_players)

        # 3. Embedding & GCN
        h = self.role_emb(x_ordered)  # [B, T, N, H]
        
        # 4. Normalize adjacency matrices
        A_s_norm = F.softmax(self.A_s, dim=-1) # [N, N]
        A_t_norm = F.softmax(self.A_t, dim=-1) # [T, T]

        # 5. Check temporal dimension
        if T != self.time_steps:
             # If input time steps differ, adapt A_t using pooling
             A_t_used = F.adaptive_avg_pool1d(A_t_norm.unsqueeze(0), T).squeeze(0)
        else:
             A_t_used = A_t_norm

        # 6. GCN Layers with Spatio-Temporal Aggregation
        for gcn, norm in zip(self.gcn_layers, self.norms):
            # Feature Transformation
            h_trans = F.gelu(gcn(h))
            
            # Spatial Aggregation: [N, N] x [B, T, N, H] -> [B, T, N, H]
            h_spatial = torch.einsum('nm, btmf -> btnf', A_s_norm, h_trans)
            
            # Temporal Aggregation:  [T, T] x [B, T, N, H] -> [B, T, N, H]
            h_spacetime = torch.einsum('lk, bkmf -> blmf', A_t_used, h_spatial)
            
            # Residual Connection + Normalization
            h = norm(h + h_spacetime)

        # 7. Temporal Encoding
        h_tcn_in = h.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        tcn_out = self.tcn(h_tcn_in)
        h_encoded = self.tcn_proj(tcn_out[:, -1, :])  # Take last time step

        # 8. Ball Context
        ball_emb = self.ball_embed(x_ball[:, -1, :])
        ball_emb_exp = ball_emb.repeat_interleave(N, dim=0)

        # 9. Decode
        decoder_in = torch.cat([h_encoded, ball_emb_exp], dim=1)
        delta_ordered = self.head(decoder_in).view(B, N, self.pred_len, 2) * CONF["METRE"]

        # 10. Inverse Permutation
        delta_original = torch.einsum('bmn,bnlf->bmlf', P_matrix.transpose(1, 2), delta_ordered)

        # Output
        last_pos = x_players[:, -1, :, 0:2]
        
        pred = last_pos.unsqueeze(2) + torch.cumsum(delta_original, dim=2)
        pred = pred.permute(0, 2, 1, 3)
        
        if kwargs.get('return_permutation', False):
             return pred, P_matrix
             
        return pred

    def get_aux_loss(self): return torch.tensor(0.0).to(self.A_s.device)
