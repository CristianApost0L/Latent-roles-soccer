import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF
from models.TemporalConvNet import TemporalConvNet

class RolFor_Physics_Formation(nn.Module):
    """
    Role-based Forecasting Model with Physics and Formation-based Permutation.
    Args:        
        num_nodes: Number of players (graph nodes)
        in_features: Input feature dimension (e.g., 2 for (x,y) positions)
        hidden_dim: Hidden layer dimensionality
        pred_len: Prediction length (number of future waypoints)
        time_steps: Input time steps (historical length)
        number_layer_tcn: Number of TCN layers
        kernel_size_tcn: Kernel size for TCN
        num_gcn_layers: Number of GCN layers
        dropout_gcn: Dropout probability for GCN layers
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
        self.num_nodes = num_nodes
        self.time_steps = time_steps
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        
        # INTERNAL FEATURE DIMENSION (Pos + Vel)
        # In the forward method, we compute velocity and concatenate it to position
        internal_input_dim = in_features * 2
        self.role_emb = nn.Linear(internal_input_dim, hidden_dim) 
        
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
        
        # Temporal Encoder (TCN)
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
        
        # Residual Head (Inizialized to zero in order to start from Physics baseline)
        self.head = nn.Linear(hidden_dim * 2, pred_len * 2)
        with torch.no_grad():
            self.head.weight.fill_(0.0)
            self.head.bias.fill_(0.0)

    def _compute_formation_order(self, x_players):
        """
        Compute permutation matrix P based on formation ordering (left to right).
        Args:
            x_players: [B, N, 2] - Player positions at last time step
        Returns:
            P:         [B, N, N] - Permutation matrices
        """
        x_coords = x_players[:, :, 0] 
        sort_idx = torch.argsort(x_coords, dim=1)
        P = F.one_hot(sort_idx, num_classes=self.num_nodes).float()
        return P

    def forward(self, x_players, x_ball, **kwargs):
        """
        Forward pass of the RolFor_Physics_Formation model.
        Args:
            x_players: [B, T, N, F_in] - Player trajectories
            x_ball:    [B, T, 2]        - Ball trajectories 
        Returns:
            pred:      [B, T_out, N, 2] - Predicted player trajectories
        """
        
        # Handle missing data
        OUT_OF_BOUNDS = 5.0
        VALIDITY_THRESHOLD = 2.0

        x_players = torch.nan_to_num(x_players, nan=OUT_OF_BOUNDS)
        x_ball = torch.nan_to_num(x_ball, nan=OUT_OF_BOUNDS)
        
        B, T, N, _ = x_players.shape
        
        # 1. Physics-based Prediction (Constant Velocity Model)

        if T >= 2:
            pos_curr = x_players[:, -1] # [B, N, 2]
            pos_prev = x_players[:, -2] # [B, N, 2]
            
            # Compute Velocity
            vel = pos_curr - pos_prev
            
            # A player is valid if both current and previous positions are within bounds
            is_valid_curr = (pos_curr.abs() < VALIDITY_THRESHOLD).all(dim=-1) # [B, N]
            is_valid_prev = (pos_prev.abs() < VALIDITY_THRESHOLD).all(dim=-1) # [B, N]
            is_valid_move = is_valid_curr & is_valid_prev # [B, N]
            
            # Put zero velocity for invalid players
            vel = vel * is_valid_move.unsqueeze(-1).float()
            
        else:
            vel = torch.zeros_like(x_players[:, -1])
            
        # el is a per-frame displacement (0.1 s) while waypoints are OUT_STEP frames (1 s) apart
        steps = CONF["OUT_STEP"] * torch.arange(1, self.pred_len + 1, device=x_players.device).view(1, 1, self.pred_len, 1)
        physics_pred = x_players[:, -1].unsqueeze(2) + (vel.unsqueeze(2) * steps) # [B, N, pred_len, 2]
        
        # 2. Compute Formation-based Permutation Matrix
        #P = self._compute_formation_order(x_players[:, -1])

        # 2.b Efficient Sorting Indices
        sort_idx = torch.argsort(x_players[:, -1, :, 0], dim=1) # [B, N]
        
        # Feature Engineering: Position + Velocity
        vel_hist = torch.cat([torch.zeros_like(x_players[:, :1]), x_players[:, 1:] - x_players[:, :-1]], dim=1) * CONF["VEL_SCALE"]
        x_inputs = torch.cat([x_players, vel_hist], dim=-1)
                             
        # 3. Apply Permutation
        #x_ordered = torch.einsum('bnm,btmf->btnf', P, x_inputs)

        # 3.b Efficient Gathering
        idx_expanded = sort_idx.view(B, 1, N, 1).expand(-1, T, -1, 4)
        x_ordered = torch.gather(x_inputs, 2, idx_expanded)
        
        # 4. Embedding & GCN
        h = self.role_emb(x_ordered)
        
        # Normalize adjacency matrices
        A_s_norm = F.softmax(self.A_s, dim=-1)
        A_t_norm = F.softmax(self.A_t, dim=-1)

        # 5. Check temporal dimension
        if T != self.time_steps:
             # If input time steps differ, adapt A_t using pooling
             A_t_used = F.adaptive_avg_pool1d(A_t_norm.unsqueeze(0), T).squeeze(0)
        else:
             A_t_used = A_t_norm
        
        # 6. GCN Layers with Spatio-Temporal Aggregation
        for gcn, norm in zip(self.gcn_layers, self.norms):
            # Transform
            h_trans = F.gelu(gcn(h))
            
            # Spatial Aggregation (Roles)
            h_spatial = torch.einsum('nm, btmf -> btnf', A_s_norm, h_trans)
            
            # Temporal Aggregation (Frames)
            h_spacetime = torch.einsum('lk, bkmf -> blmf', A_t_used, h_spatial)
            
            h = norm(h + h_spacetime)
            
        # 7. Temporal Encoding
        h_tcn_in = h.permute(0, 2, 1, 3).reshape(B*N, T, -1)
        h_tcn_out = self.tcn(h_tcn_in)
        h_encoded = self.tcn_proj(h_tcn_out[:, -1, :])
        
        # 8. Ball Context
        ball_emb_exp = self.ball_embed(x_ball[:, -1]).repeat_interleave(N, dim=0)
        decoder_in = torch.cat([h_encoded, ball_emb_exp], dim=1)
        
        # 9. Decode Correction
        delta_ordered = self.head(decoder_in).view(B, N, self.pred_len, 2) * CONF["METRE"]
        
        # 10. Inverse Permutation
        #delta_original = torch.einsum('bmn,bnlf->bmlf', P.transpose(1, 2), delta_ordered)

        # 10.b Efficient Inverse Gathering
        idx_out_expanded = sort_idx.view(B, N, 1, 1).expand(-1, -1, self.pred_len, 2)
        delta_original = torch.zeros_like(delta_ordered)
        delta_original.scatter_(1, idx_out_expanded, delta_ordered)
        
        # Output
        final_pred = physics_pred + delta_original
        final_pred = final_pred.permute(0, 2, 1, 3) # [B, T_out, N, 2]
        
        if kwargs.get('return_permutation', False):
             return final_pred, F.one_hot(sort_idx, num_classes=N).float()
             
        return final_pred
        
    def get_aux_loss(self): return torch.tensor(0.0).to(self.A_s.device)
