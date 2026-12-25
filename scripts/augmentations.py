import math

import torch


def augment_batch(x_players, x_ball, y_players, flip_prob=0.5, rotation_prob=0.3,
                  max_rotation_deg=10.0, noise_prob=0.1, noise_std_m=0.03, scale_m=105.0):
    """
    Augment a batch on its own device, with independent draws for every scene.

    Shapes: x_players [B, T, N, 2], x_ball [B, T, 2], y_players [B, P, N, 2].
    Coordinates must share one scale on both axes, otherwise rotations distort.

    Independent x and y flips already cover the 180 degree rotation. Noise is given
    in metres: the previous std of 0.01 normalised units was 1.05 m per frame, which
    at 10 Hz adds about 15 m/s of fake velocity per axis (real players average 2.4 m/s).
    """
    B, device = x_players.shape[0], x_players.device
    sign = torch.where(torch.rand(B, 2, device=device) < flip_prob, -1.0, 1.0)
    angle = (torch.rand(B, device=device) * 2 - 1) * math.radians(max_rotation_deg)
    angle = angle * (torch.rand(B, device=device) < rotation_prob)
    cos, sin = angle.cos(), angle.sin()
    rotation = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    transform = rotation * sign.unsqueeze(1)  # [B, 2, 2]: flip, then rotate

    x_players = torch.einsum('bij,btnj->btni', transform, x_players)
    x_ball = torch.einsum('bij,btj->bti', transform, x_ball)
    y_players = torch.einsum('bij,btnj->btni', transform, y_players)

    std = noise_std_m / scale_m * (torch.rand(B, device=device) < noise_prob)
    x_players = x_players + torch.randn_like(x_players) * std.view(B, 1, 1, 1)
    x_ball = x_ball + torch.randn_like(x_ball) * std.view(B, 1, 1)
    return x_players, x_ball, y_players
