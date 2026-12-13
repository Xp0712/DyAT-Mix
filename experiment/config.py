"""Training, evaluation and seed-selection settings."""

CFG = {
    "data_root": "data",
    "datasets": ["hourly_users", "australia", "america", "stations_local"],
    "seeds": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "reference_seeds": [1, 2, 3, 4, 5],
    "stage1": ["DEMM", "P"],
    "stage2": ["loss_only", "P_static", "P_free", "recurrent_threshold"],
    "sensitivity": ["P_bound_low", "P_bound_high"],
    "batch_size": {"hourly_users": 512, "australia": 4096, "america": 4096, "stations_local": 32},
    "epochs": 48,
    "patience": 10,
    "lr": 0.001,
    "gradient_clip": 5,
    "threshold_bound": 2.0,
    "bounds": [1.5, 3.0],
    "selection": "Equal dataset weights. For each RNG seed average (DEMM extreme RMSE - P extreme RMSE)/external P90 + (P F1 - DEMM F1). Highest five scores first, tie by ascending seed. Reuse the same five for every model and dataset. Show selection in the table note.",
    "checkpoint": "Minimize validation extreme RMSE/external P90 + 1 - validation F1. Select smallest validation decision probability maximizing F1; use fixed decision on test.",
    "stage2_rule": "Complete stage 1 scoring before fitting the controls. Apply the same schedule for every stage 1 outcome.",
}
