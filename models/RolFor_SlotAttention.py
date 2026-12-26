import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF
from models.SlotAttention import SlotAttention
from models.TemporalConvNet import TemporalConvNet

class RolFor_SlotAttention(nn.Module):
    """
    Role-based Forecasting using Slot Attention mechanism.
    Discovers latent roles (slots) purely from data interaction.
    Args:        
        num_nodes: Number of players (graph nodes)
        in_features: Input feature dimension (e.g., 2 for (x,y) positions)
        hidden_dim: Hidden layer dimensionality
        pred_len: Prediction length (number of future waypoints)
        num_slots: Number of latent slots (roles)
        slot_dim: Dimensionality of each slot
        num_iterations: Number of Slot Attention iterations
        number_layer_tcn: Number of TCN layers
        kernel_size_tcn: Kernel size for TCN
        dropout_tcn: Dropout probability for TCN layers
    """
    def __init__(self, 
                 # Dimensional Params
                 num_nodes=CONF["NUM_NODES"], 
                 in_features=CONF["IN_FEATURES"], 
                 hidden_dim=CONF["HIDDEN_DIM"], 
                 pred_len=CONF["pred_len"],
                 
                 # Slot Params
                 num_slots=CONF["SLOT_NUM"], 
                 slot_dim=CONF["SLOT_DIM"],
                 num_iterations=CONF["SLOT_ITER"],
                 
                 # TCN Params
                 number_layer_tcn=CONF["TCN_LAYERS"],
                 kernel_size_tcn=CONF["TCN_KERNEL"],
                 dropout_tcn=CONF["DROPOUT_TCN"],
                 
                 # Catch-all
                 **kwargs):
        
        super().__init__()
        
        self.num_nodes = num_nodes
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.num_slots = num_slots
        self.in_features = in_features
        
        # --- Feature Extractor ---
        # Input features: [Pos(2), Vel(2), Acc(2), RelBall(2), DistBall(1)] = 9
        self.input_dim = 9 
        self.input_fc = nn.Linear(self.input_dim, hidden_dim)
        
        # Team Embedding (Home/Away)
        self.team_emb = nn.Embedding(2, hidden_dim)
        
        # --- Temporal Encoder (TCN) ---
        self.temporal_encoder = TemporalConvNet(
            input_dim=hidden_dim, 
            hidden_dim=hidden_dim,
            num_layers=number_layer_tcn, 
            kernel_size=kernel_size_tcn, 
            dropout=dropout_tcn
        )
        
        # --- Projection to Slot Space ---
        self.encoder_proj = nn.Sequential(
            nn.Linear(hidden_dim, slot_dim),
            nn.LayerNorm(slot_dim)
        )
        
        # --- Slot Attention Module ---
        self.slot_attention = SlotAttention(
            num_slots=num_slots,
            slot_dim=slot_dim,
            input_dim=slot_dim,
            num_iterations=num_iterations,
            hidden_dim=hidden_dim
        )
        
        # --- Slot Interaction (Transformer) ---
        self.slot_interaction = nn.TransformerEncoderLayer(
            d_model=slot_dim, 
            nhead=4,
            dim_feedforward=slot_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        
        # --- Context Embedding ---
        self.ball_embed = nn.Sequential(
            nn.Linear(2, slot_dim),
            nn.ReLU()
        )
        
        # --- Decoder ---
        self.slot_decoder = nn.Sequential(
            nn.Linear(slot_dim * 3, hidden_dim), # player + its role context + ball
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pred_len * 2)
        )
        self.aux_loss = None
        
    def forward(self, x_players, x_ball, temperature=1.0, num_samples=1, **kwargs):
        """
        Forward pass of the RolFor_SlotAttention model.
        Args:
            x_players: [B, T, N, F_in] - Player trajectories
            x_ball:    [B, T, 2]        - Ball trajectories 
            temperature: Temperature for Slot Attention
            num_samples: Number of samples (for stochasticity, if needed)
        Returns:
            pred:      [B, T_out, N, 2] - Predicted player trajectories
        """
        
        # --- 1. HANDLE MISSING DATA ---
        OUT_OF_BOUNDS = 5.0
        x_players = torch.nan_to_num(x_players, nan=OUT_OF_BOUNDS)
        x_ball = torch.nan_to_num(x_ball, nan=OUT_OF_BOUNDS)

        B, T, N, _ = x_players.shape
        device = x_players.device
        
        # --- 2. FEATURE ENGINEERING ---

        # Velocity
        vel = torch.zeros_like(x_players)
        vel[:, 1:] = x_players[:, 1:] - x_players[:, :-1]
        
        # Acceleration
        acc = torch.zeros_like(vel)
        acc[:, 1:] = vel[:, 1:] - vel[:, :-1]
        
        vel = vel * CONF["VEL_SCALE"]
        acc = acc * CONF["VEL_SCALE"] * CONF["FREQ"]
        
        # Relative Ball Position
        ball_pos = x_ball.unsqueeze(2) # [B, T, 1, 2]
        rel_ball = x_players - ball_pos
        dist_ball = torch.norm(rel_ball, dim=-1, keepdim=True)
        
        # Concatena tutto: [B, T, N, 9]
        features = torch.cat([x_players, vel, acc, rel_ball, dist_ball], dim=-1)
        
        # Flatten per passare alla rete lineare: [B*N, T, 9]
        flat_features = features.permute(0, 2, 1, 3).reshape(B*N, T, self.input_dim)
        
        # --- 3. ENCODING ---
        h_dyn = self.input_fc(flat_features) # [B*N, T, H]
        
        # Team ID Injection
        # Divide dinamicamente: prima metà = Team 0, seconda metà = Team 1
        team_ids = torch.zeros(N, dtype=torch.long, device=device)
        half_nodes = N // 2
        team_ids[half_nodes:] = 1 
        
        team_h = self.team_emb(team_ids).unsqueeze(0).expand(B, -1, -1).reshape(B*N, -1)
        team_h = team_h.unsqueeze(1).expand(-1, T, -1)
        
        # Sum embedding dinamico + team
        h_combined = h_dyn + team_h
        
        # Temporal Encoding (TCN)
        h_temporal = self.temporal_encoder(h_combined)
        h_encoded = h_temporal[:, -1, :]
        
        # Projection to Slot Space
        h_players = self.encoder_proj(h_encoded).view(B, N, -1)
        
        # --- 4. SLOT ATTENTION ---
        # slots: [B, Num_Slots, Slot_Dim]
        # attn:  [B, Num_Slots, N] -> Chi appartiene a quale slot?
        slots, attn = self.slot_attention(h_players, temperature=temperature)
        
        self.aux_loss = self._assignment_loss(attn)

        # --- 5. DECODING ---
        # Roles exchange information, then every player reads its own mix of roles.
        slots = self.slot_interaction(slots)
        role_context = torch.einsum('bsn,bsd->bnd', attn, slots)
        ball_emb = self.ball_embed(x_ball[:, -1, :]).unsqueeze(1).expand(-1, N, -1)

        # The player's own embedding must reach the decoder. Decoding slots only and
        # mixing the results with `attn` makes every output a convex combination of
        # the slot outputs: with flat attention all 22 players get the same motion.
        decoder_in = torch.cat([h_players, role_context, ball_emb], dim=-1)
        delta_players = self.slot_decoder(decoder_in).view(B, N, self.pred_len, 2) * CONF["METRE"]

        # --- 6. PLAYER PREDICTIONS ---
        last_pos = x_players[:, -1, :, 0:2].unsqueeze(2)
        pred = (last_pos + torch.cumsum(delta_players, dim=2)).permute(0, 2, 1, 3)

        if kwargs.get('return_attention', False):
            return pred, attn
        return pred

    @staticmethod
    def _assignment_loss(attn):
        """Zero when each player picks one slot and every scene uses all slots equally.

        H(slot | player) rewards sharp assignments; log(S) - H(slot) penalises
        putting every player of a scene in the same slot. Both are scaled to [0, 1].
        Usage is measured inside each scene: averaged over the batch it is also balanced
        when every scene puts its 22 players in one slot and only the slot changes.
        """
        if attn.shape[1] == 1:  # no-role ablation: nothing to assign
            return attn.sum() * 0.0
        log_s = math.log(attn.shape[1])
        conditional = -(attn * (attn + 1e-9).log()).sum(dim=1).mean()
        usage = attn.mean(dim=2)  # [B, S]
        marginal = -(usage * (usage + 1e-9).log()).sum(dim=1).mean()
        return (conditional + log_s - marginal) / log_s

    def get_aux_loss(self):
        return self.aux_loss
