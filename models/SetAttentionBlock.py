import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF

class SetAttentionBlock(nn.Module):
    """
    Set Attention Block (SAB) as defined in Eq (2) of the paper[cite: 686].
    Permutation equivariant block: LayerNorm(H + rFFN(H)), where H = LayerNorm(X + MHA(X)).
    """
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # Row-wise Feed-Forward Network (rFFN)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        # x: [B, N, D] or [B, T, D] depending on axis
        x2 = self.norm1(x)
        # Attention with Residual
        attn_out, _ = self.self_attn(x2, x2, x2, key_padding_mask=key_padding_mask)
        x = x + self.dropout1(attn_out)
        
        # FFN with Residual
        x2 = self.norm2(x)
        x2 = self.linear2(self.dropout(F.relu(self.linear1(x2))))
        x = x + self.dropout2(x2)
        return x

class PositionalEncoding(nn.Module):
    """Standard Positional Encoding [cite: 752] used to preserve temporal ordering."""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [B, T, ...] -> we need (T, d_model) broadcastable
        T = x.size(1)
        return x + self.pe[:T, :].unsqueeze(0).unsqueeze(2) # Broadcast over B and N

class TranSPORTmer(nn.Module):
    """
    TranSPORTmer: A Holistic Approach to Trajectory Understanding[cite: 562].
    Adapted for RolFor training pipeline.
    """
    def __init__(self, num_nodes=22, in_features=2, hidden_dim=128, pred_len=6, nhead=4, dropout=0.1):
        super().__init__()
        self.num_nodes = num_nodes
        self.pred_len = pred_len
        self.d_model = hidden_dim
        
        # 1. Input Embedding (rFFN) [cite: 746]
        self.rffn_in = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 2. CLS Extra Agent [cite: 747]
        # Appended along social axis as an extra agent
        self.cls_token = nn.Parameter(torch.randn(1, 1, 1, hidden_dim)) 

        # Marks future frames, which carry no observation
        self.mask_token = nn.Parameter(torch.randn(1, 1, 1, hidden_dim) * 0.02)

        # 3. Positional Encoder [cite: 741]
        self.pos_enc = PositionalEncoding(hidden_dim)

        # 4. Encoders (Coarse-to-Fine) [cite: 749]
        # Structure: 2x SAB_T (Temporal) -> 1x SAB_S (Social) per block
        
        # Coarse Encoder: Encoder_c
        self.coarse_sab_t = nn.ModuleList([SetAttentionBlock(hidden_dim, nhead, hidden_dim*4, dropout) for _ in range(2)])
        self.coarse_sab_s = nn.ModuleList([SetAttentionBlock(hidden_dim, nhead, hidden_dim*4, dropout) for _ in range(1)])
        
        # Fine Encoder: Encoder_f
        self.fine_sab_t = nn.ModuleList([SetAttentionBlock(hidden_dim, nhead, hidden_dim*4, dropout) for _ in range(2)])
        self.fine_sab_s = nn.ModuleList([SetAttentionBlock(hidden_dim, nhead, hidden_dim*4, dropout) for _ in range(1)])

        # 5. Output Heads
        # Trajectory Head: Maps embeddings back to (x,y) [cite: 757]
        self.traj_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_features)
        )
        
        # State Head (Optional, as per paper) [cite: 768]
        self.state_head = nn.Linear(hidden_dim, 4) 

    def forward_encoder_stage(self, J, sab_t_layers, sab_s_layers):
        """
        Applies sequential Set Attention Blocks: SAB_T -> SAB_S[cite: 754].
        J: [B, T, N+1, d]
        """
        B, T, N_plus_1, d = J.shape

        # --- SAB_T: Temporal Attention ---
        # Reshape to treat Agents as Batch -> Independent temporal processing per agent
        # Input: [B*(N+1), T, d]
        J_t = J.permute(0, 2, 1, 3).reshape(B * N_plus_1, T, d)
        
        for sab in sab_t_layers:
            J_t = sab(J_t) # Temporal attention over T
        
        # Reshape back: [B, T, N+1, d]
        J = J_t.view(B, N_plus_1, T, d).permute(0, 2, 1, 3)

        # --- SAB_S: Social Attention ---
        # Reshape to treat Time as Batch -> Independent social processing per timestep
        # Input: [B*T, N+1, d]
        J_s = J.reshape(B * T, N_plus_1, d)
        
        for sab in sab_s_layers:
            J_s = sab(J_s) # Social attention over N+1
            
        # Reshape back: [B, T, N+1, d]
        J = J_s.view(B, T, N_plus_1, d)
        
        return J

    def forward(self, x_players, x_ball, temperature=None, num_samples=1, **kwargs):
        """
        Forward pass adapted for forecasting.
        Constructs [History, Future_Masked] and predicts the masked part.
        """
        # Handle NaNs
        x_players = torch.nan_to_num(x_players, nan=0.0)
        x_ball = torch.nan_to_num(x_ball, nan=0.0)

        B, T_hist, N, F = x_players.shape
        device = x_players.device

        # 1. Construct Full Agent Tensor (Players + Ball)
        # x_ball: [B, T, 2] -> [B, T, 1, 2]
        x_ball_exp = x_ball.unsqueeze(2)
        # combined: [B, T_hist, N+1, 2]
        x_obs = torch.cat([x_players, x_ball_exp], dim=2)
        
        # 2. Pad for Future Prediction (Holistic Approach)
        # Future frames repeat the last position; (0, 0) would mean "on the centre spot"
        future = x_obs[:, -1:].expand(-1, self.pred_len, -1, -1)
        x_full = torch.cat([x_obs, future], dim=1) # [B, T_total, N+1, 2]
        T_total = x_full.shape[1]

        # 3. Create Mask M [cite: 674]
        # 0 = Visible (History), 1 = Masked (Future)
        mask = torch.zeros(B, T_total, N + 1, 1, device=device)
        mask[:, T_hist:, :, :] = 1.0 

        # 4. Initial Embedding (rFFN)
        emb = self.rffn_in(x_full) + mask * self.mask_token # [B, T_total, N+1, D]

        # 5. Append CLS Extra Agent [cite: 747]
        # CLS exists for all timesteps
        cls_tokens = self.cls_token.expand(B, T_total, 1, -1)
        J = torch.cat([emb, cls_tokens], dim=2) # [B, T_total, N+2, D]

        # 6. Positional Encoding
        # J + PE [cite: 750]
        J = self.pos_enc(J)

        # 7. Coarse Encoder
        # Eq (5): SAB_S(SAB_T(SAB_T(J + PE)))
        J_coarse = self.forward_encoder_stage(J, self.coarse_sab_t, self.coarse_sab_s)

        # 8. Fine Encoder
        # Eq (6): Re-apply PE, then SAB_T -> SAB_S [cite: 751]
        J_coarse = self.pos_enc(J_coarse)
        J_final = self.forward_encoder_stage(J_coarse, self.fine_sab_t, self.fine_sab_s)

        # 9. Output Construction [cite: 756]
        # Split CLS (last agent) from Trajectory agents (0 to N)
        traj_embs = J_final[:, :, :-1, :] # [B, T_total, N+1, D]
        
        # Predict positions
        # Displacement from the last observed position, like the other models
        pred_full = x_obs[:, -1:] + self.traj_head(traj_embs) * CONF["METRE"] # [B, T_total, N+1, 2]

        # 10. Mixing (Propagate visible values) [cite: 758]
        # If Mask=0 (Visible), use Input. If Mask=1 (Hidden), use Prediction.
        output_full = mask * pred_full + (1 - mask) * x_full

        # 11. Extract Future Prediction for Players only
        # Return [B, pred_len, N, 2]
        pred_future = output_full[:, T_hist:, :N, :]
        
        # Handle compatibility with RolFor training loop (num_samples)
        if num_samples > 1:
            # TranSPORTmer is deterministic in this impl, so we repeat the output
            pred_future = pred_future.unsqueeze(1).repeat(1, num_samples, 1, 1, 1)
        
        return pred_future
