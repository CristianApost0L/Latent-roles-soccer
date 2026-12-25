import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class TrajectoryAugmentation:
    """
    Data augmentation for soccer trajectories.
    Applies geometric transformations that preserve physics and temporal sequence.
    1. Horizontal Flip (X-axis)
    2. Vertical Flip (Y-axis)
    3. 180-degree Rotation (Full field switch)
    4. Small Random Rotations (<15 degrees) - Optional
    5. Sensor Noise Robustness - Optional
    """
    
    def __init__(self, 
                 horizontal_flip_prob=0.5,
                 vertical_flip_prob=0.5,
                 rotation_180_prob=0.5,
                 small_rotation_prob=0.0,  # Opzionale: piccole rotazioni (<15 gradi)
                 small_rotation_max_deg=10,
                 noise_prob=0.0,           # Opzionale: robustezza al rumore del sensore
                 noise_std=0.01,
                 seed=None):
        
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.rotation_180_prob = rotation_180_prob
        self.small_rotation_prob = small_rotation_prob
        self.small_rotation_max_deg = small_rotation_max_deg
        self.noise_prob = noise_prob
        self.noise_std = noise_std
        
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)
        
    def horizontal_flip(self, x, y):
        """Flip orizzontale (asse X). Specchia il campo destra/sinistra."""
        x_aug = x.clone()
        y_aug = y.clone() if y is not None else None
        
        x_aug[..., 0] = -x_aug[..., 0]
        if y_aug is not None:
            y_aug[..., 0] = -y_aug[..., 0]
        return x_aug, y_aug
    
    def vertical_flip(self, x, y):
        """Flip verticale (asse Y). Specchia il campo alto/basso."""
        x_aug = x.clone()
        y_aug = y.clone() if y is not None else None
        
        x_aug[..., 1] = -x_aug[..., 1]
        if y_aug is not None:
            y_aug[..., 1] = -y_aug[..., 1]
        return x_aug, y_aug
    
    def rotation_180(self, x, y):
        """Rotazione di 180 gradi (Cambio campo completo)."""
        x_aug = x.clone()
        y_aug = y.clone() if y is not None else None
        
        x_aug[..., 0:2] = -x_aug[..., 0:2]
        if y_aug is not None:
            y_aug[..., 0:2] = -y_aug[..., 0:2]
        return x_aug, y_aug

    def small_rotation(self, x, y):
        """Piccole rotazioni random attorno all'origine (0,0)."""
        x_aug = x.clone()
        y_aug = y.clone() if y is not None else None
        
        angle_deg = self.np_rng.uniform(-self.small_rotation_max_deg, self.small_rotation_max_deg)
        angle_rad = np.deg2rad(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        
        # Applica rotazione all'input
        pos_x = x_aug[..., 0].clone()
        pos_y = x_aug[..., 1].clone()
        x_aug[..., 0] = pos_x * cos_a - pos_y * sin_a
        x_aug[..., 1] = pos_x * sin_a + pos_y * cos_a
        
        # Applica rotazione al target
        if y_aug is not None:
            t_x = y_aug[..., 0].clone()
            t_y = y_aug[..., 1].clone()
            y_aug[..., 0] = t_x * cos_a - t_y * sin_a
            y_aug[..., 1] = t_x * sin_a + t_y * cos_a
            
        return x_aug, y_aug
    
    def add_noise(self, x, y):
        """Aggiunge leggero rumore gaussiano solo all'input per robustezza."""
        noise = torch.randn_like(x) * self.noise_std
        return x + noise, y # Non aggiungiamo rumore al target (Y)
    
    def __call__(self, x, y):
        # Applicazione sequenziale delle trasformazioni geometriche
        if self.rng.random() < self.horizontal_flip_prob: 
            x, y = self.horizontal_flip(x, y)
            
        if self.rng.random() < self.vertical_flip_prob: 
            x, y = self.vertical_flip(x, y)
            
        if self.rng.random() < self.rotation_180_prob: 
            x, y = self.rotation_180(x, y)
            
        if self.rng.random() < self.small_rotation_prob:
            x, y = self.small_rotation(x, y)
            
        if self.rng.random() < self.noise_prob: 
            x, y = self.add_noise(x, y)
            
        return x, y

class AugmentedTrajectoryDataset(Dataset):
    """Dataset wrapper che applica augmentation on-the-fly su Players e Ball."""
    def __init__(self, X_players, X_ball, Y, augmentation=None, augment=True):
        self.X_players = X_players
        self.X_ball = X_ball
        self.Y = Y
        self.augmentation = augmentation
        self.augment = augment
        
    def __len__(self):
        return len(self.X_players)
    
    def __getitem__(self, idx):
        x_p = self.X_players[idx] # [T, 22, 2]
        x_b = self.X_ball[idx]    # [T, 2]
        
        # Gestione Y (può essere dict o tensor)
        if isinstance(self.Y, dict):
            # Se Y è un dizionario, accediamo con le chiavi
            y_p = self.Y['players'][idx]
            y_b = self.Y['ball'][idx]
            y_to_aug = y_p
        else:
            # Se Y è un tensore, accediamo direttamente
            y_to_aug = self.Y[idx]
            y_b = None
        
        if self.augment and self.augmentation is not None:
            # Combina per augmentation: [T, 23, 2]
            x_combined = torch.cat([x_p, x_b.unsqueeze(1)], dim=1)
            
            # Augmentation si aspetta y come tensore.
            x_aug, y_aug_p = self.augmentation(x_combined, y_to_aug)
            
            # Separa di nuovo
            x_p = x_aug[:, :22]
            x_b = x_aug[:, 22]
            y_p = y_aug_p
            
        else:
            y_p = y_to_aug

        # Ricostruisci Y
        if isinstance(self.Y, dict):
            y = {'players': y_p, 'ball': y_b}
        else:
            y = y_p
            
        return (x_p, x_b), y

print("Data Augmentation defined")
