import os

# Existing Docker images
MODELS = {
    "bootstrap_gbm": "bootstrap-gbm:1.0",
    "random_forest": "random-forest:1.0",
    "deep_ensemble": "deep-ensemble:1.0",
}

# Execution configuration
EXECUTION_MODE = os.getenv("EXECUTION_MODE", "parallel")
SEEDS = [0, 1, 2, 3]

# Shared Docker volumes
DATA_VOLUME = os.getenv("DATA_VOLUME", "uq_orchestrator_data")
OUTPUT_VOLUME = os.getenv("OUTPUT_VOLUME", "uq_orchestrator_outputs")

# Container paths
DATA_DIR = "/workspace/data"
OUTPUT_DIR = "/workspace/orchestrator_outputs"

# Model output directories
MODEL_OUTPUTS = {
    name: os.path.join(OUTPUT_DIR, name)
    for name in MODELS
}

# Aggregated results
AGGREGATED_DIR = os.path.join(OUTPUT_DIR, "aggregated")
