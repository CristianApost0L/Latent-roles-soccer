CONF = {
    # Pitch Dimension (UEFA standard)
    "PITCH_L": 105.0, 
    "PITCH_W": 68.0,

    # Graph nodes
    "NUM_NODES": 22,        # 11 vs 11
    
    # Temporal parameters
    "FREQ": 10,             # Sampling frequency
    "IN_WIN": 60,           # Input window 
    "OUT_WIN": 60,          # Output window
    "OUT_STEP": 10,         # Frames between predicted waypoints (1 s)

    # Hyperparameters
    "IN_FEATURES": 2,       # Position (x,y)
    "HIDDEN_DIM": 256,      # Hidden dimension
    "TCN_LAYERS": 4,        # Number of TCN layers
    "TCN_KERNEL": 3,        # Kernel size TCN
    "GCN_LAYERS": 2,        # Number of GCN layers
    "DROPOUT_TCN": 0.1,     # Dropout TCN
    "DROPOUT_PROJ": 0.1,    # Dropout Projection
    "SINKHORN_ITER": 20,    # Sinkhorn iterations
    "SLOT_NUM": 11,         # Number of slots (fewer than players, so roles are shared)
    "SLOT_DIM": 64,         # Slot dimension
    "SLOT_ITER": 3,         # Slot attention iterations

    # Training parameters
    "TRAIN_SIZE": 0.8,       # Train set size
    "TEST_SIZE": 0.1,        # Test set size
    "VALIDATION_SIZE": 0.1,  # Validation set size
    "BATCH": 128,            # Batch size
    "EPOCHS": 100,           # Training epochs
    "LR": 0.002,             # Learning rate
    "PATIENCE": 15,          # Early stopping
    "WARMUP_EPOCHS": 5,      # Warmup Temperature
    "POSITION_WEIGHT": 1,    # MSE/ADE penalty
    "VELOCITY_WEIGHT": 2,    # Velocity penality
    "ENTROPY_WEIGHT": 0.1,   # Role-assignment loss weight (position loss is in metres)

    # Augmentation
    "AUGMENTATION": True,   # Augmentation flag
    
    # DataLoader workers
    "NUM_WORKERS": 4,       # Parallel data loading for reproducibility put to 0 
    "PREFETCH": 4,          # Batch to prefetch
    
    # Seed for reproducibility
    "SEED": 42,
}

CONF["pred_len"] = CONF["OUT_WIN"] // CONF["OUT_STEP"]  # Future waypoints to forecast
CONF["past_len"] = CONF["IN_WIN"]                       # Observed frames

# Positions are divided by PITCH_L. Networks work in friendlier units:
CONF["METRE"] = 1.0 / CONF["PITCH_L"]               # decoder outputs are metres; multiply to get positions
CONF["VEL_SCALE"] = CONF["PITCH_L"] * CONF["FREQ"] / 10  # per-frame displacement -> units of 10 m/s
