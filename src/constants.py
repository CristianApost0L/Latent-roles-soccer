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

    # Hyperparameters
    "IN_FEATURES": 2,       # Position (x,y)
    "HIDDEN_DIM": 256,      # Hidden dimension
    "TCN_LAYERS": 4,        # Number of TCN layers
    "TCN_KERNEL": 3,        # Kernel size TCN
    "GCN_LAYERS": 2,        # Number of GCN layers
    "DROPOUT_TCN": 0.1,     # Dropout TCN
    "DROPOUT_PROJ": 0.1,    # Dropout Projection
    "SINKHORN_ITER": 20,    # Sinkhorn iterations
    "SLOT_NUM": 22,         # Number of slots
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
    "ENTROPY_WEIGHT": 0.5,   # Entropy loss weight

    # Augmentation
    "AUGMENTATION": True,   # Augmentation flag
    
    # DataLoader workers
    "NUM_WORKERS": 4,       # Parallel data loading for reproducibility put to 0 
    "PREFETCH": 4,          # Batch to prefetch
    
    # Seed for reproducibility
    "SEED": 42,
}

CONF["pred_len"] = int(CONF["OUT_WIN"]/CONF["FREQ"])    # Future waypoints to forecast
CONF["past_len"] = int(CONF["IN_WIN"]/CONF["FREQ"])     # Historical length in seconds