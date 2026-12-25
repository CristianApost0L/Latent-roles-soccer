import torch
import torch.nn as nn
import torch.nn.functional as F


class SlotAttention(nn.Module):
    """
    Slot Attention (Locatello et al., 2020) with one learned query per slot.

    The original module draws every slot from the same Gaussian. That suits
    exchangeable objects, but roles are not exchangeable: identically
    distributed slots stay near-duplicates, the softmax over slots flattens to
    1/S, and "slot k" means something different in every scene. Learned queries
    give each slot an identity; noise is added in training only, so evaluation
    is deterministic.
    """
    def __init__(self, num_slots, slot_dim, input_dim, num_iterations=3, hidden_dim=128, epsilon=1e-8):
        super().__init__()
        self.num_slots = num_slots
        self.num_iterations = num_iterations
        self.slot_dim = slot_dim
        self.epsilon = epsilon

        self.slots_mu = nn.Parameter(torch.empty(1, num_slots, slot_dim))
        nn.init.orthogonal_(self.slots_mu[0].data)
        self.slots_mu.data *= slot_dim ** 0.5
        self.slots_log_sigma = nn.Parameter(torch.full((1, num_slots, slot_dim), -2.0))

        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(input_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(input_dim, slot_dim, bias=False)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        hidden_dim = max(slot_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, slot_dim),
        )
        self.norm_input = nn.LayerNorm(input_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_pre_ff = nn.LayerNorm(slot_dim)

    def forward(self, inputs, temperature=1.0):
        """
        Args:
            inputs: [B, N, input_dim]
        Returns:
            slots: [B, S, slot_dim]
            attn:  [B, S, N], sums to 1 over the slots for every player
        """
        B = inputs.shape[0]
        slots = self.slots_mu.expand(B, -1, -1)
        if self.training:
            slots = slots + self.slots_log_sigma.exp() * torch.randn_like(slots)
        inputs = self.norm_input(inputs)
        k, v = self.to_k(inputs), self.to_v(inputs)

        for _ in range(self.num_iterations):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))
            dots = torch.einsum('bsd,bnd->bsn', q, k) * (self.slot_dim ** -0.5)
            attn = F.softmax(dots / temperature, dim=1)
            weights = attn + self.epsilon
            weights = weights / weights.sum(dim=-1, keepdim=True)
            updates = torch.einsum('bsn,bnd->bsd', weights, v)
            slots = self.gru(updates.reshape(-1, self.slot_dim),
                             slots_prev.reshape(-1, self.slot_dim)).view(B, self.num_slots, self.slot_dim)
            slots = slots + self.mlp(self.norm_pre_ff(slots))
        return slots, attn
