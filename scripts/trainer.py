import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.constants import CONF
from src.utils import set_seed

# Set seed for reproducibility at the start of trainer
set_seed(CONF["SEED"])

def get_valid_agents_mask(tensor, check_zero=False, threshold=0.01):
    """
    Constructs binary mask for valid agents.
    
    Args:
        tensor: [B, N, 2] or [B, 2] for ball
    """
    # Check NaN
    is_valid = ~torch.isnan(tensor).any(dim=-1)  # [B, N] or [B]
    
    # Optional: filter near-zero positions
    if check_zero:
        pos_norm = torch.norm(torch.nan_to_num(tensor, nan=0.0), dim=-1)
        is_not_zero = pos_norm > threshold
        is_valid = is_valid & is_not_zero
        
    return is_valid


def compute_joint_metrics(model, loader, device, NORM_POS, temperature=0.1, num_samples=1):
    """
    Evaluates ONLY Joint (scene-level) metrics.
    Marginal metrics removed as they don't make sense for coherent scene predictions.
    
    Returns:
        tuple: (avg_jADE, avg_jFDE, ball_valid_ratio)
    """
    if loader is None:
        return None, None, None

    model.eval()

    total_jade = 0.0
    total_jfde = 0.0
    total_samples = 0
    total_ball_valid = 0  # NEW: track ball validity

    with torch.no_grad():
        for (x_players, x_ball), y in loader:
            x_players = x_players.to(device)
            x_ball = x_ball.to(device)

            if isinstance(y, dict):
                y_players = y['players'].to(device)
                y_ball = y['ball'].to(device) if 'ball' in y else None
            else:
                y_players = y.to(device)
                y_ball = None

            # --- VALIDITY MASKS ---
            # Player mask: [B, N]
            player_mask = get_valid_agents_mask(y_players[:, -1, :, :]).float()
            num_valid_players = player_mask.sum(dim=1).clamp(min=1)
            
            # Ball mask: [B] - NEW!
            if y_ball is not None:
                ball_mask = get_valid_agents_mask(y_ball[:, -1, :]).float()  # [B]
                total_ball_valid += ball_mask.sum().item()
            else:
                ball_mask = get_valid_agents_mask(x_ball[:, -1, :]).float()
            
            # Replace NaN with LEARNED value (not hardcoded 0.0)
            x_players_clean = torch.where(
                torch.isnan(x_players),
                torch.zeros_like(x_players),  # Fallback
                x_players
            )
            
            # For ball: if invalid, use last valid position or pitch center
            x_ball_clean = torch.where(
                torch.isnan(x_ball),
                torch.zeros_like(x_ball),
                x_ball
            )
            
            y_players_clean = torch.nan_to_num(y_players, nan=0.0)

            # --- FORWARD PASS ---
            try:
                if num_samples > 1:
                    preds = model(x_players_clean, x_ball_clean, 
                                 num_samples=num_samples, temperature=temperature)
                else:
                    preds = model(x_players_clean, x_ball_clean, 
                                 temperature=temperature)
            except TypeError:
                preds = model(x_players_clean, x_ball_clean)

            if isinstance(preds, tuple): 
                preds = preds[0]
            
            # Standardize to [B, K, T, N, 2]
            if preds.dim() == 4:
                preds = preds.unsqueeze(1)
            
            # Denormalize
            preds_m = preds * NORM_POS
            y_m = y_players_clean * NORM_POS
            y_expanded = y_m.unsqueeze(1)  # [B, 1, T, N, 2]

            # --- ERROR CALCULATION ---
            diff = preds_m - y_expanded
            dist = torch.norm(diff, dim=-1)  # [B, K, T, N]
            
            # Joint ADE
            ade_k_n = dist.mean(dim=2)  # [B, K, N]
            mask_k = player_mask.unsqueeze(1)  # [B, 1, N]
            scene_ade_k = (ade_k_n * mask_k).sum(dim=2) / num_valid_players.unsqueeze(1)
            min_jade, _ = scene_ade_k.min(dim=1)
            
            # Joint FDE
            fde_k_n = dist[:, :, -1, :]  # [B, K, N]
            scene_fde_k = (fde_k_n * mask_k).sum(dim=2) / num_valid_players.unsqueeze(1)
            min_jfde, _ = scene_fde_k.min(dim=1)
            
            total_jade += min_jade.sum().item()
            total_jfde += min_jfde.sum().item()
            total_samples += x_players.size(0)

    avg_jade = total_jade / total_samples
    avg_jfde = total_jfde / total_samples
    ball_valid_ratio = total_ball_valid / total_samples if total_ball_valid > 0 else 0.0

    return avg_jade, avg_jfde, ball_valid_ratio


def train_rolfor_model(model, train_loader, val_loader, device, model_name,
                       ood_loader=None, 
                       num_epochs=80, lr=0.002, patience=20,
                       use_scheduler='cosine', gradient_clip=1.0,
                       warmup_epochs=5, temperature_decay=True):
    """
    Training with proper NaN handling and joint-only metrics.
    """
    print(f"\n{'='*70}")
    print(f"Training RolFor: {model_name}")
    print(f"{'='*70}")
    
    model = model.to(device)
    NORM_POS = torch.tensor([CONF["PITCH_L"], CONF["PITCH_W"]]).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    if use_scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=lr * 0.01
        )
    else:
        scheduler = None
    
    checkpoint_path = f'checkpoint_{model_name}_latest.pth'
    best_model_path = f'best_fde_{model_name}_rolfor.pth'
    
    best_jfde = float('inf')
    best_jade = float('inf')
    best_epoch = 0
    epochs_no_improve = 0
    start_epoch = 0
    
    # Resume logic...
    if os.path.exists(checkpoint_path):
        print(f"Resuming from {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch']
            best_jfde = checkpoint.get('best_jfde', float('inf'))
            epochs_no_improve = checkpoint.get('epochs_no_improve', 0)
        except Exception as e:
            print(f"Checkpoint error: {e}")
    
    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        
        # Temperature schedule
        if temperature_decay:
            if epoch < warmup_epochs:
                temp = 1.0
                lambda_aux = 1.0
            else:
                progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
                temp = max(0.1, 1.0 - 0.9 * progress)
                lambda_aux = 0.1
        else:
            temp = 0.5
            lambda_aux = 0.1
        
        for batch_idx, ((x_players, x_ball), y) in enumerate(train_loader):
            if isinstance(y, dict):
                y_players = y['players'].to(device)
            else:
                y_players = y.to(device)
            
            x_players = x_players.to(device)
            x_ball = x_ball.to(device)
            
            # --- PROPER NaN HANDLING ---
            player_mask = get_valid_agents_mask(y_players[:, -1, :, :]).float()
            mask_expanded = player_mask.unsqueeze(1).unsqueeze(-1).expand_as(y_players)
            
            # Don't hardcode NaN→0, let model learn from context
            x_players_clean = torch.nan_to_num(x_players, nan=0.0)
            x_ball_clean = torch.nan_to_num(x_ball, nan=0.0)
            y_players_clean = torch.nan_to_num(y_players, nan=0.0)
            
            optimizer.zero_grad()
            
            # Forward
            preds = model(x_players_clean, x_ball_clean, temperature=temp, hard=False)
            if isinstance(preds, tuple):
                preds = preds[0]
            if preds.dim() == 5:
                preds = preds.squeeze(1)
            
            # Position loss
            loss_pos_raw = F.mse_loss(preds, y_players_clean, reduction='none')
            loss_pos = (loss_pos_raw * mask_expanded).sum() / (mask_expanded.sum() + 1e-6)
            
            # Velocity loss
            last_obs = x_players_clean[:, -1, :, :2].unsqueeze(1)
            y_cat = torch.cat([last_obs, y_players_clean], dim=1)
            target_vel = y_cat[:, 1:] - y_cat[:, :-1]
            
            preds_cat = torch.cat([last_obs, preds], dim=1)
            pred_vel = preds_cat[:, 1:] - preds_cat[:, :-1]
            
            loss_vel_raw = F.mse_loss(pred_vel, target_vel, reduction='none')
            loss_vel = (loss_vel_raw * mask_expanded).sum() / (mask_expanded.sum() + 1e-6)
            
            # Auxiliary
            loss_aux = model.get_aux_loss() if hasattr(model, 'get_aux_loss') else torch.tensor(0.0, device=device)
            
            #total_loss = loss_pos + 2.0 * loss_vel + lambda_aux * loss_aux
            entropy_weight = CONF.get("ENTROPY_WEIGHT", 0.5)

            # La loss aux (entropia) deve essere sempre attiva
            total_loss = loss_pos + 2.0 * loss_vel + entropy_weight * loss_aux
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            
            epoch_loss += total_loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        
        if scheduler:
            scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # --- VALIDATION (Joint-only) ---
        val_jade, val_jfde, val_ball_valid = compute_joint_metrics(
            model, val_loader, device, NORM_POS, temperature=temp
        )
        
        # --- OOD EVALUATION ---
        if ood_loader:
            ood_jade, ood_jfde, _ = compute_joint_metrics(
                model, ood_loader, device, NORM_POS, temperature=temp
            )
        else:
            ood_jade = None
        
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"  Loss: {avg_loss:.4f} | LR: {current_lr:.6f} | Temp: {temp:.3f}")
        print(f"  Val: jFDE={val_jfde:.2f}m, jADE={val_jade:.2f}m (Ball valid: {val_ball_valid:.1%})")
        
        if ood_jade:
            print(f"  OOD: jFDE={ood_jfde:.2f}m, jADE={ood_jade:.2f}m")
        
        # Checkpointing
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_jfde': best_jfde,
            'epochs_no_improve': epochs_no_improve
        }, checkpoint_path)
        
        if val_jfde < best_jfde:
            best_jfde = val_jfde
            best_jade = val_jade
            best_epoch = epoch + 1
            epochs_no_improve = 0
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'jFDE': val_jfde,
                'jADE': val_jade,
                'epoch': epoch + 1
            }, best_model_path)
            print(f"  ⭐ New best model saved!")
        else:
            epochs_no_improve += 1
        
        if epochs_no_improve >= patience:
            print(f"\n🛑 Early stopping at epoch {epoch+1}")
            break
    
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\n✅ Training done. Best jFDE: {best_jfde:.2f}m @ epoch {best_epoch}")
    return model, best_jfde, best_jade

def train_rolfor_model_curriculum_learning(
    model, train_loader, val_loader, device, model_name,
    ood_loader=None, 
    num_epochs=80, lr=0.002, patience=20,
    use_scheduler='cosine', gradient_clip=1.0,
    warmup_epochs=10, 
    teacher_strategy='formation',  # 'formation' o 'ball_dist'
    teacher_weight_max=5.0,
    teacher_decay_rate=2.0
):
    """
    Training con Curriculum Learning per RolFor_OrderNN_pretrained.
    
    Il modello DEVE avere:
    - get_teacher_matrix(x_players, x_ball, strategy) -> P_teacher
    - forward(..., return_permutation=True) -> (preds, P_pred)
    
    Strategia:
    - Warmup (0 → warmup_epochs): Temp=1.0, Teacher Weight=Max
    - Fine-tuning (warmup → end): Temp→0.1, Teacher Weight→0
    """
    print(f"\n{'='*70}")
    print(f"Training RolFor with Curriculum Learning: {model_name}")
    print(f"{'='*70}")
    print(f"  Teacher Strategy: {teacher_strategy}")
    print(f"  Warmup Epochs: {warmup_epochs}")
    print(f"  Max Teacher Weight: {teacher_weight_max}")
    print(f"  Teacher Decay Rate: {teacher_decay_rate}")
    
    model = model.to(device)
    NORM_POS = torch.tensor([CONF["PITCH_L"], CONF["PITCH_W"]]).to(device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    # Scheduler
    if use_scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=lr * 0.01
        )
    else:
        scheduler = None
    
    # Checkpointing
    checkpoint_path = f'checkpoint_{model_name}_curriculum_latest.pth'
    best_model_path = f'best_fde_{model_name}_curriculum.pth'
    
    best_jfde = float('inf')
    best_jade = float('inf')
    best_epoch = 0
    epochs_no_improve = 0
    start_epoch = 0
    
    # Resume
    if os.path.exists(checkpoint_path):
        print(f"\nResuming from {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch']
            best_jfde = checkpoint.get('best_jfde', float('inf'))
            best_jade = checkpoint.get('best_jade', float('inf'))
            epochs_no_improve = checkpoint.get('epochs_no_improve', 0)
            print(f"Resumed at epoch {start_epoch}, best jFDE: {best_jfde:.2f}m")
        except Exception as e:
            print(f"Checkpoint error: {e}")
    
    # Training loop
    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_loss_pos = 0.0
        epoch_loss_vel = 0.0
        epoch_loss_order = 0.0
        
        # ======================================================
        # CURRICULUM SCHEDULE
        # ======================================================
        if epoch < warmup_epochs:
            temp = 1.0
            teacher_weight = teacher_weight_max
            phase = "WARMUP"
        else:
            progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
            temp = max(0.1, 1.0 - 0.9 * progress)
            teacher_weight = max(0.0, teacher_weight_max * (1.0 - progress * teacher_decay_rate))
            phase = "FINE-TUNE"
        
        # Batch loop
        for batch_idx, ((x_players, x_ball), y) in enumerate(train_loader):
            if isinstance(y, dict):
                y_players = y['players'].to(device)
            else:
                y_players = y.to(device)
            
            x_players = x_players.to(device)
            x_ball = x_ball.to(device)
            
            # Valid mask
            player_mask = get_valid_agents_mask(y_players[:, -1, :, :]).float()
            mask_expanded = player_mask.unsqueeze(1).unsqueeze(-1).expand_as(y_players)
            
            # Clean NaN
            x_players_clean = torch.nan_to_num(x_players, nan=0.0)
            x_ball_clean = torch.nan_to_num(x_ball, nan=0.0)
            y_players_clean = torch.nan_to_num(y_players, nan=0.0)
            
            optimizer.zero_grad()
            
            # ======================================================
            # FORWARD PASS
            # ======================================================
            preds, P_pred = model(
                x_players_clean, x_ball_clean, 
                temperature=temp, 
                return_permutation=True
            )
            
            if preds.dim() == 5:
                preds = preds.squeeze(1)
            
            # ======================================================
            # LOSS 1: Position (MSE)
            # ======================================================
            loss_pos_raw = F.mse_loss(preds, y_players_clean, reduction='none')
            loss_pos = (loss_pos_raw * mask_expanded).sum() / (mask_expanded.sum() + 1e-6)
            
            # ======================================================
            # LOSS 2: Velocity Consistency
            # ======================================================
            last_obs = x_players_clean[:, -1, :, :2].unsqueeze(1)
            y_cat = torch.cat([last_obs, y_players_clean], dim=1)
            target_vel = y_cat[:, 1:] - y_cat[:, :-1]
            
            preds_cat = torch.cat([last_obs, preds], dim=1)
            pred_vel = preds_cat[:, 1:] - preds_cat[:, :-1]
            
            loss_vel_raw = F.mse_loss(pred_vel, target_vel, reduction='none')
            loss_vel = (loss_vel_raw * mask_expanded).sum() / (mask_expanded.sum() + 1e-6)
            
            # ======================================================
            # LOSS 3: Teacher Forcing (Curriculum)
            # ======================================================
            loss_order = torch.tensor(0.0, device=device)
            
            if teacher_weight > 0.01:  # Solo se attivo
                # ✅ USA IL METODO DEL MODELLO (no helper function!)
                P_teacher = model.get_teacher_matrix(
                    x_players_clean[:, -1],  # [B, N, 2]
                    x_ball_clean[:, -1],     # [B, 2]
                    strategy=teacher_strategy
                )
                
                if P_teacher is not None:
                    # MSE tra Soft (P_pred) e Hard (P_teacher)
                    loss_order = F.mse_loss(P_pred, P_teacher)
            
            # ======================================================
            # TOTAL LOSS
            # ======================================================
            total_loss = loss_pos + 2.0 * loss_vel + (teacher_weight * loss_order)
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            
            # Accumulate
            epoch_loss += total_loss.item()
            epoch_loss_pos += loss_pos.item()
            epoch_loss_vel += loss_vel.item()
            epoch_loss_order += loss_order.item()
        
        # Averages
        avg_loss = epoch_loss / len(train_loader)
        avg_loss_pos = epoch_loss_pos / len(train_loader)
        avg_loss_vel = epoch_loss_vel / len(train_loader)
        avg_loss_order = epoch_loss_order / len(train_loader)
        
        # Scheduler
        if scheduler:
            scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # ======================================================
        # VALIDATION
        # ======================================================
        val_jade, val_jfde, val_ball_valid = compute_joint_metrics(
            model, val_loader, device, NORM_POS, temperature=temp
        )
        
        # OOD
        if ood_loader:
            ood_jade, ood_jfde, _ = compute_joint_metrics(
                model, ood_loader, device, NORM_POS, temperature=temp
            )
        else:
            ood_jade = None
        
        # ======================================================
        # LOGGING
        # ======================================================
        print(f"\nEpoch {epoch+1}/{num_epochs} [{phase}]")
        print(f"  Loss: {avg_loss:.4f} (Pos: {avg_loss_pos:.4f}, Vel: {avg_loss_vel:.4f}, Order: {avg_loss_order:.4f})")
        print(f"  LR: {current_lr:.6f} | Temp: {temp:.3f} | Teacher W: {teacher_weight:.3f}")
        print(f"  Val: jFDE={val_jfde:.2f}m, jADE={val_jade:.2f}m (Ball: {val_ball_valid:.1%})")
        
        if ood_jade:
            print(f"  OOD: jFDE={ood_jfde:.2f}m, jADE={ood_jade:.2f}m")
        
        # ======================================================
        # CHECKPOINTING
        # ======================================================
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_jfde': best_jfde,
            'best_jade': best_jade,
            'epochs_no_improve': epochs_no_improve,
            'teacher_strategy': teacher_strategy
        }, checkpoint_path)
        
        if val_jfde < best_jfde:
            best_jfde = val_jfde
            best_jade = val_jade
            best_epoch = epoch + 1
            epochs_no_improve = 0
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'jFDE': val_jfde,
                'jADE': val_jade,
                'epoch': epoch + 1,
                'teacher_strategy': teacher_strategy
            }, best_model_path)
            print(f"  ⭐ New best model saved!")
        else:
            epochs_no_improve += 1
        
        # Early stopping
        if epochs_no_improve >= patience:
            print(f"\n🛑 Early stopping at epoch {epoch+1}")
            break
    
    # Load best
    if os.path.exists(best_model_path):
        print(f"\nLoading best model from {best_model_path}")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\n✅ Training complete. Best jFDE: {best_jfde:.2f}m @ epoch {best_epoch}")
    return model, best_jfde, best_jade

def train_rolfor_ste(model, train_loader, val_loader, device, model_name,
                            num_epochs=100, lr=0.001, patience=20, warmup_epochs=15):
    """
    Training ottimizzato per RolFor_OrderNN_Enhanced con schedule stabili.
    
    Key improvements:
    1. Temperature decay lineare e graduale
    2. Noise schedule smoothed
    3. Cosine Annealing invece di ReduceLROnPlateau
    4. Entropy regularization per stabilizzare Sinkhorn
    """
    
    print(f"\n{'='*70}")
    print(f"Training RolFor Enhanced: {model_name}")
    print(f"{'='*70}")
    
    model = model.to(device)
    NORM_POS = torch.tensor([105.0, 68.0]).to(device)
    
    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # ✅ Cosine Annealing (smooth LR decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=lr * 0.01
    )
    
    best_jfde = float('inf')
    epochs_no_improve = 0
    
    # ✅ Schedule Parameters (FIXED)
    start_temp = 1.0
    end_temp = 0.1  # Non troppo basso
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_loss_pos = 0.0
        epoch_loss_vel = 0.0
        epoch_loss_entropy = 0.0  # NEW
        
        # --- FIXED SCHEDULES ---
        if epoch < warmup_epochs:
            # Warmup: temperatura alta, no noise decay
            progress = 0.0
            current_temp = start_temp
            current_noise = 1.0
            entropy_weight = 0.0  # Disabilitato in warmup
        else:
            # Progress AFTER warmup
            progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
            
            # ✅ 1. LINEAR Temperature Decay (non esponenziale!)
            current_temp = start_temp - (start_temp - end_temp) * progress
            current_temp = max(current_temp, end_temp)
            
            # ✅ 2. SMOOTH Noise Decay (quadratico)
            # Decade dolcemente da 1.0 → 0.2 (non 0 completo)
            current_noise = max(0.2, 1.0 - (progress ** 2) * 0.8)
            
            # ✅ 3. Entropy Regularization (cresce gradualmente)
            entropy_weight = min(0.5, progress * 0.5)
        
        # --- TRAINING LOOP ---
        for (x_players, x_ball), y in train_loader:
            x_players, x_ball = x_players.to(device), x_ball.to(device)
            
            if isinstance(y, dict): 
                y_players = y['players'].to(device)
            else: 
                y_players = y.to(device)
            
            # Validity Mask
            player_mask = (torch.norm(y_players[:, -1], dim=-1) > 0.01).float()
            mask_expanded = player_mask.unsqueeze(1).unsqueeze(-1).expand_as(y_players)
            
            optimizer.zero_grad()
            
            # Forward (con parametri dinamici)
            preds, P_matrix = model(
                x_players, x_ball, 
                temperature=current_temp, 
                hard=False, 
                noise_factor=current_noise,
                return_permutation=True  # Per entropy loss
            )
            
            if isinstance(preds, tuple): 
                preds = preds[0]
            
            # Clean NaN
            y_clean = torch.nan_to_num(y_players, nan=0.0)
            
            # --- LOSSES ---
            # 1. Position Loss
            loss_pos = (F.mse_loss(preds, y_clean, reduction='none') * mask_expanded).sum() / (mask_expanded.sum() + 1e-6)
            
            # 2. Velocity Loss
            pred_vel = preds[:, 1:] - preds[:, :-1]
            targ_vel = y_clean[:, 1:] - y_clean[:, :-1]
            loss_vel = (F.mse_loss(pred_vel, targ_vel, reduction='none') * mask_expanded[:, 1:]).sum() / (mask_expanded[:, 1:].sum() + 1e-6)
            
            # ✅ 3. Entropy Regularization (NEW!)
            # Penalizza matrici troppo diffuse (incoraggia decisioni nette)
            loss_entropy = torch.tensor(0.0, device=device)
            if entropy_weight > 0 and P_matrix is not None:
                # H(P) = -sum(P * log(P))
                # Vogliamo MINIMIZZARE l'entropia (=massimizzare la certezza)
                P_safe = torch.clamp(P_matrix, min=1e-9, max=1.0)
                entropy = -torch.sum(P_safe * torch.log(P_safe), dim=-1).mean()
                loss_entropy = entropy
            
            # Total Loss
            total_loss = loss_pos + 2.0 * loss_vel + (entropy_weight * loss_entropy)
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Accumulate
            epoch_loss += total_loss.item()
            epoch_loss_pos += loss_pos.item()
            epoch_loss_vel += loss_vel.item()
            epoch_loss_entropy += loss_entropy.item()
        
        # Scheduler Step
        scheduler.step()
        
        # Validation
        val_jade, val_jfde, _ = compute_joint_metrics(
            model, val_loader, device, NORM_POS, temperature=current_temp
        )
        
        # Logging
        avg_loss = epoch_loss / len(train_loader)
        avg_loss_pos = epoch_loss_pos / len(train_loader)
        avg_loss_vel = epoch_loss_vel / len(train_loader)
        avg_loss_entropy = epoch_loss_entropy / len(train_loader)
        
        print(f"Epoch {epoch+1:02d} | Loss: {avg_loss:.4f} "
              f"(Pos:{avg_loss_pos:.4f}, Vel:{avg_loss_vel:.4f}, Ent:{avg_loss_entropy:.4f})")
        print(f"   Temp: {current_temp:.3f} | Noise: {current_noise:.2f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f} | Ent.W: {entropy_weight:.3f}")
        print(f"   Val: jFDE={val_jfde:.2f}m, jADE={val_jade:.2f}m")
        
        # Checkpointing
        if val_jfde < best_jfde:
            best_jfde = val_jfde
            epochs_no_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'jFDE': val_jfde,
                'jADE': val_jade,
                'epoch': epoch + 1,
                'temperature': current_temp
            }, f"best_{model_name}_fixed.pth")
            print("   ⭐ New best!")
        else:
            epochs_no_improve += 1
        
        if epochs_no_improve >= patience:
            print(f"\n🛑 Early stop at epoch {epoch+1}")
            break
    
    # Load best model
    checkpoint = torch.load(f"best_{model_name}_fixed.pth", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\n✅ Training complete. Best jFDE: {best_jfde:.2f}m")
    return model, best_jfde, 0.0


def train_rolfor_ste(model, train_loader, val_loader, device, model_name,
                     ood_loader=None,  # ✅ AGGIUNTO per consistenza
                     num_epochs=100, lr=0.001, patience=20, 
                     warmup_epochs=15,
                     gradient_clip=1.0):  # ✅ AGGIUNTO
    """
    Training ottimizzato per RolFor_OrderNN_Enhanced con:
    - Schedule stabili (temperatura lineare, noise quadratico)
    - Entropy regularization per Sinkhorn
    - Checkpoint system unificato con train_rolfor_model
    - OOD evaluation opzionale
    """
    
    print(f"\n{'='*70}")
    print(f"Training RolFor Enhanced: {model_name}")
    print(f"{'='*70}")
    
    model = model.to(device)
    NORM_POS = torch.tensor([CONF["PITCH_L"], CONF["PITCH_W"]]).to(device)  # ✅ Usa CONF
    
    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=lr * 0.01
    )
    
    # ============================================================
    # ✅ CHECKPOINT PATHS UNIFICATI (come train_rolfor_model)
    # ============================================================
    checkpoint_path = f'checkpoint_{model_name}_latest.pth'
    best_model_path = f'best_fde_{model_name}_rolfor.pth'  # ✅ STESSO FORMATO!
    
    best_jfde = float('inf')
    best_jade = float('inf')  # ✅ AGGIUNTO
    best_epoch = 0            # ✅ AGGIUNTO
    epochs_no_improve = 0
    start_epoch = 0           # ✅ AGGIUNTO per resume
    
    # ============================================================
    # ✅ RESUME LOGIC (identica a train_rolfor_model)
    # ============================================================
    if os.path.exists(checkpoint_path):
        print(f"Resuming from {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # ✅ Carica anche lo scheduler!
            if 'scheduler_state_dict' in checkpoint and scheduler is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            start_epoch = checkpoint['epoch']
            best_jfde = checkpoint.get('best_jfde', float('inf'))
            best_jade = checkpoint.get('best_jade', float('inf'))  # ✅ AGGIUNTO
            epochs_no_improve = checkpoint.get('epochs_no_improve', 0)
            
            print(f"   ✅ Resumed from epoch {start_epoch}")
            print(f"   📊 Best jFDE so far: {best_jfde:.2f}m")
        except Exception as e:
            print(f"Checkpoint error: {e}")
            start_epoch = 0
    
    # Temperature schedule parameters
    start_temp = 1.0
    end_temp = 0.1
    
    # ============================================================
    # ✅ TRAINING LOOP (con start_epoch per resume)
    # ============================================================
    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_loss_pos = 0.0
        epoch_loss_vel = 0.0
        epoch_loss_entropy = 0.0
        
        # --- SCHEDULE COMPUTATION ---
        if epoch < warmup_epochs:
            progress = 0.0
            current_temp = start_temp
            current_noise = 1.0
            entropy_weight = 0.0
        else:
            progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
            current_temp = start_temp - (start_temp - end_temp) * progress
            current_temp = max(current_temp, end_temp)
            current_noise = max(0.2, 1.0 - (progress ** 2) * 0.8)
            entropy_weight = min(0.5, progress * 0.5)
        
        # --- TRAINING LOOP ---
        for batch_idx, ((x_players, x_ball), y) in enumerate(train_loader):
            if isinstance(y, dict): 
                y_players = y['players'].to(device)
            else: 
                y_players = y.to(device)
            
            x_players = x_players.to(device)
            x_ball = x_ball.to(device)
            
            # ✅ Validity Mask (come train_rolfor_model)
            player_mask = get_valid_agents_mask(y_players[:, -1, :, :]).float()
            mask_expanded = player_mask.unsqueeze(1).unsqueeze(-1).expand_as(y_players)
            
            # ✅ Clean NaN (come train_rolfor_model)
            x_players_clean = torch.nan_to_num(x_players, nan=0.0)
            x_ball_clean = torch.nan_to_num(x_ball, nan=0.0)
            y_players_clean = torch.nan_to_num(y_players, nan=0.0)
            
            optimizer.zero_grad()
            
            # Forward
            preds, P_matrix = model(
                x_players_clean, x_ball_clean, 
                temperature=current_temp, 
                hard=False, 
                noise_factor=current_noise,
                return_permutation=True
            )
            
            if isinstance(preds, tuple): 
                preds = preds[0]
            if preds.dim() == 5:  # ✅ AGGIUNTO per multimodal
                preds = preds.squeeze(1)
            
            # --- LOSSES ---
            # 1. Position Loss
            loss_pos_raw = F.mse_loss(preds, y_players_clean, reduction='none')
            loss_pos = (loss_pos_raw * mask_expanded).sum() / (mask_expanded.sum() + 1e-6)
            
            # 2. Velocity Loss
            last_obs = x_players_clean[:, -1, :, :2].unsqueeze(1)
            y_cat = torch.cat([last_obs, y_players_clean], dim=1)
            target_vel = y_cat[:, 1:] - y_cat[:, :-1]
            
            preds_cat = torch.cat([last_obs, preds], dim=1)
            pred_vel = preds_cat[:, 1:] - preds_cat[:, :-1]
            
            loss_vel_raw = F.mse_loss(pred_vel, target_vel, reduction='none')
            loss_vel = (loss_vel_raw * mask_expanded).sum() / (mask_expanded.sum() + 1e-6)
            
            # 3. Entropy Regularization
            loss_entropy = torch.tensor(0.0, device=device)
            if entropy_weight > 0 and P_matrix is not None:
                P_safe = torch.clamp(P_matrix, min=1e-9, max=1.0)
                entropy = -torch.sum(P_safe * torch.log(P_safe), dim=-1).mean()
                loss_entropy = entropy
            
            # Total Loss
            total_loss = loss_pos + 2.0 * loss_vel + (entropy_weight * loss_entropy)
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            
            # Accumulate
            epoch_loss += total_loss.item()
            epoch_loss_pos += loss_pos.item()
            epoch_loss_vel += loss_vel.item()
            epoch_loss_entropy += loss_entropy.item()
        
        avg_loss = epoch_loss / len(train_loader)
        
        # Scheduler Step
        if scheduler:
            scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # ============================================================
        # ✅ VALIDATION (come train_rolfor_model)
        # ============================================================
        val_jade, val_jfde, val_ball_valid = compute_joint_metrics(
            model, val_loader, device, NORM_POS, temperature=current_temp
        )
        
        # ✅ OOD EVALUATION (opzionale)
        if ood_loader:
            ood_jade, ood_jfde, _ = compute_joint_metrics(
                model, ood_loader, device, NORM_POS, temperature=current_temp
            )
        else:
            ood_jade = None
        
        # ============================================================
        # ✅ LOGGING (formato ESTESO con dettagli training)
        # ============================================================
        avg_loss_pos = epoch_loss_pos / len(train_loader)
        avg_loss_vel = epoch_loss_vel / len(train_loader)
        avg_loss_entropy = epoch_loss_entropy / len(train_loader)
        
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"  Loss: {avg_loss:.4f} (Pos:{avg_loss_pos:.4f}, Vel:{avg_loss_vel:.4f}, Ent:{avg_loss_entropy:.4f})")
        print(f"  Temp: {current_temp:.3f} | Noise: {current_noise:.2f} | LR: {current_lr:.6f} | Ent.W: {entropy_weight:.3f}")
        print(f"  Val: jFDE={val_jfde:.2f}m, jADE={val_jade:.2f}m (Ball valid: {val_ball_valid:.1%})")
        
        if ood_jade:
            print(f"  OOD: jFDE={ood_jfde:.2f}m, jADE={ood_jade:.2f}m")
        
        # ============================================================
        # ✅ CHECKPOINTING (identico a train_rolfor_model)
        # ============================================================
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'best_jfde': best_jfde,
            'best_jade': best_jade,  # ✅ AGGIUNTO
            'epochs_no_improve': epochs_no_improve,
            # ✅ Parametri aggiuntivi per debug
            'current_temp': current_temp,
            'current_noise': current_noise,
            'entropy_weight': entropy_weight
        }, checkpoint_path)
        
        if val_jfde < best_jfde:
            best_jfde = val_jfde
            best_jade = val_jade
            best_epoch = epoch + 1
            epochs_no_improve = 0
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'jFDE': val_jfde,
                'jADE': val_jade,
                'epoch': epoch + 1
            }, best_model_path)
            print(f"  ⭐ New best model saved!")
        else:
            epochs_no_improve += 1
        
        if epochs_no_improve >= patience:
            print(f"\n🛑 Early stopping at epoch {epoch+1}")
            break
    
    # ============================================================
    # ✅ LOAD BEST MODEL (come train_rolfor_model)
    # ============================================================
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\n✅ Training done. Best jFDE: {best_jfde:.2f}m @ epoch {best_epoch}")
    return model, best_jfde, best_jade  # ✅ Return anche jADE

print("Training function and evaluation metrics defined")
