from nsl_kdd_ls_qsvm import NSLKDD_LSQSVM_Pipeline

pipeline = NSLKDD_LSQSVM_Pipeline(
    data_dir="data/raw/kdd",
    max_train_samples=1200,  # Use a reasonably sized initial subset
    n_features_select=12,
    use_nsga=True,  # Enable full NSGA (no surrogate)
    use_curriculum=True,  # Enable curriculum learning
    smoke_test=False,  # Run real quantum kernel for curriculum training & evaluation
    final_train_samples=None,  # We control per-stage caps instead of a global cap
    nsga_n_arch_samples=150,  # Small architecture budget for full NSGA to limit runtime
    stage_sample_caps={
        "Stage 1: Normal vs DoS": 50,
        "Stage 2: + Probe": 75,
        "Stage 3: + R2L": 100,
        "Stage 4: Full (+ U2R)": 120,
    },
    verbose=True,
)
pipeline.run()
pipeline.plot_results(save_dir="results")
