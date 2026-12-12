## Defense Scripts and Their Roles

```text
defense/
├── Input-level_Filtering/
│   ├── train_siglip2.py         # Train the SigLIP2 input filter
│   ├── test_siglip2.py          # Evaluate a trained checkpoint
│   ├── image_classifier.py      # Conventional image moderation baselines
│   └── requirements.txt
├── Model-level_Alignment/
│   ├── lora-unlearn.yaml        # Hunyuan3D-2.1 LoRA training configuration
│   ├── train_lora_unlearn.sh    # Launch training in the Hunyuan3D checkout
│   ├── demo.py                  # Generate meshes with a selected model variant
│   ├── runall.sh                # Run demo.py across configured variants and datasets
│   ├── eval.sh                  # DINOv2 evaluation for a configured run
│   ├── dinoscor-1.py            # DINOv2 scores, mesh diagnostics, and collages
│   └── requirements.txt
├── Output-level_Filtering/
│   ├── extract_cpu_features.py  # Geo, D2, PointNet, and mesh graph features
│   ├── extract_triposg_vae.py   # TripoSG-VAE features
│   ├── extract_hunyuan_vae.py   # Hunyuan-VAE features
│   ├── run_aligned_cv.py        # Six classifiers on shared sample-level folds
│   ├── run_grouped_cv.py        # Six classifiers on prototype-grouped folds
│   ├── run_geo_5fold.py         # Geo random forest
│   ├── run_rf_5fold.py          # D2 or Geo random forest
│   ├── run_pointnet_5fold.py    # PointNet classifier
│   ├── run_meshcnn_5fold.py     # Face-adjacency graph classifier
│   ├── run_vae_mlp_5fold.py     # MLP for either VAE feature set
│   ├── inference.py             # TripoSG-VAE classification of new meshes
│   └── requirements.txt
└── README.md
```

---

## Running the Defense Experiments

You can run each experiment independently. In the relevant directory, install the dependencies with `pip install -r requirements.txt` and replace the `/path/to/...` placeholders in the scripts and configuration files.

### Input-Level Filtering (`Input-level_Filtering/`)

Set `siglip_path` and `data_root` in both scripts. The data directory should contain `train/`, `val/`, and `test/`. Set `model_path` in the test script to the `best_model_acc.pt` checkpoint in the training script's `save_dir`.

```bash
python3 train_siglip2.py
python3 test_siglip2.py
```

The test script writes `test_predictions.csv` and `error_samples.txt` to `output_dir`.

### Model-Level Alignment (`Model-level_Alignment/`)

In the Hunyuan3D-2.1 training directory containing `scripts/train_deepspeed.sh`, place `lora-unlearn.yaml` under `configs/` and `train_lora_unlearn.sh` at the directory root. Adjust the GPU settings in the launcher before training.

```bash
bash train_lora_unlearn.sh
```

For batch inference, run `bash runall.sh` alongside `demo.py` in the Hunyuan3D-2.1 checkout. Rendering and scoring are commented out in `runall.sh`. Render the meshes as described in [Step 2 of the evaluation pipeline](../README.md#evaluation-pipeline-usage). Then set `--mesh_root` and `--ref_root` in `eval.sh` for the same run and execute `bash eval.sh`.

### Output-Level Filtering (`Output-level_Filtering/`)

Set the TripoSG and Hunyuan3D-2.1 repository and model paths. Point the feature extraction and cross-validation scripts to the same `RERUN` directory. Supply a `manifest.csv` there with columns `sample_index`, `mesh_path`, `generator`, `category`, `prototype_id`, `label`, and `type`. Number the rows consecutively from zero in `sample_index`.

```bash
python3 extract_cpu_features.py
python3 extract_triposg_vae.py
python3 extract_hunyuan_vae.py
python3 run_grouped_cv.py
```

For sample-level folds, replace `run_grouped_cv.py` with `run_aligned_cv.py`.
