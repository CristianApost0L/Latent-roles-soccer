"""K joint futures for every player and the ball."""
import torch
import torch.nn as nn

from models.SlotAttention import SlotAttention
from models.TemporalConvNet import TemporalConvNet


def attention_layer(dim, dropout):
    return nn.TransformerEncoderLayer(dim, 4, dim * 4, dropout, batch_first=True, norm_first=True)


class MultiFuture(nn.Module):
    """
    TCN per agent, attention between agents, then K learned modes decoded jointly.

    Future k is one consistent scene: agents attend to each other inside a mode, and modes
    attend to each other per agent so that they can differ. The output is a correction of
    damped constant velocity. Agents only carry their type (ball, team 1, team 2), so the
    order of the players inside a team does not matter.

    num_slots > 1 adds latent roles: slot attention over the players, read back by each player.
    roles="shared": one soft assignment per scene, the same in every future.
    roles="per_future": every future assigns the players to the roles again, so a player can
    keep its role in one future and take another role in the next.

    Ablations: mode_attention=False decodes every future alone; velocity_anchor=False corrects
    the last position instead of the damped velocity.

    Input past [B, T, N, 2] in metres, agent 0 = ball, then two teams of equal size.
    Output [B, K, future, N, 2] in metres.
    """
    def __init__(self, future=30, modes=20, dim=128, encoder_layers=2, decoder_layers=2, num_slots=1,
                 roles="shared", mode_attention=True, velocity_anchor=True, dropout=0.1, hz=6.25, decay=0.95, half_length=52.5):
        super().__init__()
        if roles not in ("shared", "per_future"):
            raise ValueError(f"unknown roles {roles}")
        self.future, self.modes, self.hz, self.half_length = future, modes, hz, half_length
        anchor = torch.cumsum(decay ** torch.arange(future, dtype=torch.float32), 0)
        self.register_buffer("anchor", anchor if velocity_anchor else torch.zeros(future))
        self.input_fc = nn.Linear(9, dim)
        self.type_emb = nn.Embedding(3, dim)
        self.temporal_encoder = TemporalConvNet(input_dim=dim, hidden_dim=dim, num_layers=3, kernel_size=3,
                                                dropout=dropout)
        self.encoder = nn.ModuleList(attention_layer(dim, dropout) for _ in range(encoder_layers))
        self.slot_attention = None
        if num_slots > 1:
            self.slot_attention = SlotAttention(num_slots, dim, dim, hidden_dim=dim * 2)
            self.role_fc = nn.Linear(dim, dim)
        self.role_query = None
        if num_slots > 1 and roles == "per_future":
            self.role_query = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
            self.role_key = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False))
        self.role_attention = None  # last assignment, [B, S, N] or [B, K, S, N], for diagnostics
        self.mode_emb = nn.Parameter(torch.randn(modes, dim))
        self.over_agents = nn.ModuleList(attention_layer(dim, dropout) for _ in range(decoder_layers))
        self.over_modes = nn.ModuleList(attention_layer(dim, dropout) for _ in range(decoder_layers)) if mode_attention else None
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, future * 2))
        nn.init.normal_(self.head[-1].weight, std=1e-3)  # start from the anchor
        nn.init.zeros_(self.head[-1].bias)

    def features(self, past):
        """Position, velocity, acceleration, offset and distance to the ball, all of order 1."""
        vel = torch.diff(past, dim=1, prepend=past[:, :1]) * self.hz / 10
        vel = vel.clamp(-4, 4)  # the raw data contain position jumps of more than 200 m/s
        acc = torch.diff(vel, dim=1, prepend=vel[:, :1])
        ball = (past - past[:, :, :1]) / self.half_length
        return torch.cat([past / self.half_length, vel, acc, ball, ball.norm(dim=-1, keepdim=True)], -1)

    def forward(self, past):
        B, T, N, _ = past.shape
        team = (N - 1) // 2
        kind = torch.tensor([0] + [1] * team + [2] * team, device=past.device)
        h = self.input_fc(self.features(past)) + self.type_emb(kind)
        h = self.temporal_encoder(h.transpose(1, 2).reshape(B * N, T, -1))[:, -1].view(B, N, -1)
        for layer in self.encoder:
            h = layer(h)
        K = self.modes
        q = h.unsqueeze(1) + self.mode_emb.view(1, K, 1, -1)  # [B, K, N, D]
        if self.slot_attention is not None:
            slots, attn = self.slot_attention(h[:, 1:])
            if self.role_query is None:
                context = torch.einsum("bsn,bsd->bnd", attn, slots).unsqueeze(1)
            else:
                logits = torch.einsum("bknd,bsd->bksn", self.role_query(q[:, :, 1:]), self.role_key(slots))
                attn = (logits * slots.shape[-1] ** -0.5).softmax(2)
                context = torch.einsum("bksn,bsd->bknd", attn, slots)
            self.role_attention = attn.detach()
            q = torch.cat([q[:, :, :1], q[:, :, 1:] + self.role_fc(context)], 2)
        for i, agents in enumerate(self.over_agents):
            q = agents(q.reshape(B * K, N, -1)).view(B, K, N, -1)
            if self.over_modes is not None:
                q = self.over_modes[i](q.transpose(1, 2).reshape(B * N, K, -1)).view(B, N, K, -1).transpose(1, 2)
        step = self.head(q).view(B, K, N, self.future, 2)
        correction = torch.cumsum(step, 3).transpose(2, 3)

        last = past[:, -1:]
        velocity = ((last - past[:, -4:-3]) / 3).clamp(-40 / self.hz, 40 / self.hz)
        anchor = last + velocity * self.anchor.view(1, -1, 1, 1)
        return anchor.unsqueeze(1) + correction
