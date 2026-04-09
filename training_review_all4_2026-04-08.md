# Training Review — All 4 Models
# EveNet Scratch · EveNet Finetune · XGBoost (xgb_ohuang) · ParticleTransformer (pt_ohuang)
# Task: HH→WW*bb→3ℓ0τ, kλ=1, Run 2 full dataset

Generated: 2026-04-08
Holdout test set: `data_HHML_v4_3l0tau_Run_2_kl1/parquet_holdout/test.parquet`
285,265 events (sig=41,624 / bkg=243,641) — identical for all 4 models

---

## 1. Summary Comparison

| Parameter | EveNet Scratch | EveNet Finetune | XGBoost | ParT |
|-----------|---------------|-----------------|---------|------|
| **Folder** | `2026-04-03_145650_scratch_absw` | `2026-04-03_145915_finetune_absw` | `xgb_ohuang/` | `pt_ohuang/` |
| **Architecture** | EveNet-20M (PET) | EveNet-20M (PET) | Gradient Boosted Trees | ParticleTransformer |
| **Input** | Raw particles (low-level) | Raw particles (low-level) | 64 high-level features | Raw particles (low-level) |
| **Init** | Random | Pretrained EveNet-20M | — | Pretrained ParT_full.pt (JetClass) |
| **Optimizer** | Lion | Lion (differential LR) | XGBoost HIST | AdamW (differential LR) |
| **Learning rate** | 1e-5 (global) | 1e-4 body / 1e-5 head | eta=0.05 | 1e-5 body / 1e-4 head |
| **Best epoch/round** | 54 / 200 max | 69 / 200 max | 1993 / 2000 max | — |
| **Stopping criterion** | EarlyStopping patience=30 | EarlyStopping patience=30 | Early stop rounds=50 | EarlyStopping patience=10 |
| **Best val loss/AUC** | val/loss=0.2429 | val/loss=0.2362 | val AUC=0.9500 | val AUC → holdout 0.9201 |
| **ROC AUC (holdout)** | **0.9563** | **0.9601** | 0.9503 | 0.9201 |
| **PR-AUC (holdout)** | **0.3762** | **0.3969** | 0.3289 | 0.1415 |

---

## 2. EveNet Scratch (`2026-04-03_145650_scratch_absw`)

### 2.1 Infrastructure

| Parameter | Value |
|-----------|-------|
| Slurm job ID | 50958252 |
| Partition | gpu_ss11 (Perlmutter) |
| Account | m2616_g |
| QOS | regular |
| Nodes | 4 |
| GPUs | 4× A100 per node = **16 total** |
| CPUs per task | 128 |
| Wall time requested | 3:00:00 |
| Wall time used | 2h 33m |
| Exit status | COMPLETED (0) |
| Framework | PyTorch Lightning + Ray TorchTrainer |
| Distribution strategy | RayDDPStrategy (find_unused_parameters=True, timeout=3600) |
| Ray workers | 16 (one per GPU) |

### 2.2 Data

| Parameter | Value |
|-----------|-------|
| Training set | `parquet/train.parquet` |
| Validation set | `parquet/val.parquet` (80/20 event-level split via `--load_all`) |
| Holdout (eval only) | `parquet_holdout/test.parquet` |
| Train events | ~2,053,896 |
| Val events | ~513,475 |
| Holdout events | 285,265 (sig=41,624 / bkg=243,641) |
| Input features | Raw particle 4-vectors + PID (18 particles × 7 features + 6 global conditions) |
| Event weighting | `apply_event_weight: true` |
| Abs event weight | `abs_event_weight: true` (**first run with this correctly applied**) |
| Neg-weight events | 21,435 (7.51%) — abs() applied in engine before loss |

### 2.3 Model Architecture

| Parameter | Value |
|-----------|-------|
| Model | EveNet-20M |
| Config YAML | `hhml_3l0tau_kl1_train.yaml` → patched to `train_config.yaml` at launch |
| Network config | `network-20M.yaml` |
| Parameters | ~20 million |
| Active modules | Classification only (Regression/Assignment/Segmentation/Generation disabled) |
| Input particles | 18 per event |
| Global conditions | 6 (n_lep, n_jet, n_bjet, etc.) |
| Transformer | PET (Particle Encoder Transformer) |
| EMA | enabled, decay=0.999, from epoch 0 |
| Loss | CrossEntropyLoss, event-weighted |
| Classification head | Binary (signal vs. background) |

### 2.4 Optimizer & Scheduler

| Parameter | Value |
|-----------|-------|
| Optimizer | Lion |
| Learning rate | **1e-5** (global, all layers) |
| Weight decay | (Lion default) |
| LR scheduler | None (flat) |
| Gradient clipping | None |
| Batch size | 256 per GPU (4,096 effective across 16 GPUs) |

### 2.5 Training Configuration

| Parameter | Value |
|-----------|-------|
| Max epochs | 200 |
| EarlyStopping monitor | val/loss |
| EarlyStopping patience | 30 |
| EarlyStopping min_delta | 0.0 |
| EarlyStopping mode | min |
| Epochs completed | 84 (stopped at epoch 84, best=54) |
| NCCL timeout | 86400s (env) / 3600s (RayDDPStrategy) |
| Prefetch batches | 2 |

### 2.6 Training Dynamics

| Epoch | Train loss | Val loss | Note |
|-------|-----------|---------|------|
| 0 | 0.496 | 0.445 | |
| 1–20 | 0.35–0.50 | 0.38–0.50 | Noisy, 2× spike to ~0.50 |
| 21 | ~0.32 | 0.318 | Model "clicked in" |
| 54 | 0.241 | **0.2429** | ← **Best** |
| 84 | ~0.156 | 0.280 | EarlyStopping triggered |

Best checkpoint: `epoch=54_train=0.2409_val=0.2429.ckpt`

### 2.7 Evaluation

| Metric | Value |
|--------|-------|
| Eval job | 50975527 |
| Checkpoint | `epoch=54_train=0.2409_val=0.2429.ckpt` (EMA weights loaded) |
| ROC AUC | **0.9563** |
| PR-AUC | **0.3762** |
| Optimal threshold | — |
| sig_eff @ 1/10 bkg rej | 0.8746 |
| sig_eff @ 1/50 bkg rej | 0.6865 |
| sig_eff @ 1/100 bkg rej | 0.6005 |
| sig_eff @ 1/500 bkg rej | 0.4392 |
| sig_eff @ 1/1000 bkg rej | 0.3723 |

---

## 3. EveNet Finetune (`2026-04-03_145915_finetune_absw`)

### 3.1 Infrastructure

| Parameter | Value |
|-----------|-------|
| Slurm job ID | 50958254 |
| Partition | gpu_ss11 (Perlmutter) |
| Account | m2616_g |
| QOS | regular |
| Nodes | 4 |
| GPUs | 4× A100 per node = **16 total** |
| CPUs per task | 128 |
| Wall time requested | 3:00:00 |
| Wall time used | 2h 58m |
| Exit status | COMPLETED (0) |
| Framework | PyTorch Lightning + Ray TorchTrainer |
| Distribution strategy | RayDDPStrategy (find_unused_parameters=True, timeout=3600) |

### 3.2 Data

Same as Scratch (identical split, identical parquet files).

| Parameter | Value |
|-----------|-------|
| Event weighting | `apply_event_weight: true` |
| Abs event weight | `abs_event_weight: true` (correctly applied) |
| Neg-weight events | 21,435 (7.51%) |

### 3.3 Model Architecture

Same EveNet-20M architecture as scratch. Key difference: pretrained body weights loaded.

| Parameter | Value |
|-----------|-------|
| Config YAML | `hhml_3l0tau_kl1_finetune.yaml` |
| Pretrained checkpoint | `pretrained/checkpoints.20M.a4.last.ckpt` |
| EMA | enabled, decay=0.999, from epoch 0 |
| GlobalEmbedding input | Re-initialized from scratch (shape mismatch: pretrained=10 conditions, ours=6) |
| Classification head | Re-initialized from scratch (pretrained=10 classes, ours=2) |
| Transformer body (PET) | Loaded from pretrained — frozen-ish via reduced LR |

Shape mismatches at load (expected, handled by `safe_load_state`):
- `GlobalEmbedding.*.normalization.*` — [10] vs [6]
- `GlobalEmbedding.*.linear_*.weight` — [20,10] vs [12,6]
- `Classification.*.output_layer.*` — [10,256] vs [2,256]

### 3.4 Optimizer & Scheduler

| Layer group | Learning rate |
|-------------|--------------|
| PET body (pretrained) | **1e-5** (10× reduced, preserve body) |
| ObjectEncoder (pretrained) | **1e-5** |
| GlobalEmbedding (re-init) | **1e-5** (re-init but small LR for stability) |
| Classification head (re-init) | **1e-4** (full LR, always trained from scratch) |

| Parameter | Value |
|-----------|-------|
| Optimizer | Lion |
| Weight decay | (Lion default) |
| LR scheduler | None (flat) |
| Batch size | 256 per GPU (4,096 effective) |

### 3.5 Training Configuration

| Parameter | Value |
|-----------|-------|
| Max epochs | 200 |
| EarlyStopping monitor | val/loss |
| EarlyStopping patience | 30 |
| EarlyStopping mode | min |
| Epochs completed | 99 (stopped at epoch 99, best=69) |

### 3.6 Training Dynamics

| Epoch | Train loss | Val loss | Note |
|-------|-----------|---------|------|
| 0 | 0.390 | 0.341 | Already well below scratch epoch 0 |
| 1 | — | 0.258 | Fast convergence from pretrained body |
| 2 | — | ~0.244 | Already near scratch's final best |
| 6 | — | 0.244 | Early plateau |
| 69 | 0.246 | **0.2362** | ← **Best** |
| 99 | ~0.175 | 0.241 | EarlyStopping triggered |

Best checkpoint: `epoch=69_train=0.2463_val=0.2362.ckpt`

### 3.7 Evaluation

| Metric | Value |
|--------|-------|
| Eval job | 50975529 |
| Checkpoint | `epoch=69_train=0.2463_val=0.2362.ckpt` (EMA weights loaded) |
| ROC AUC | **0.9601** |
| PR-AUC | **0.3969** |
| sig_eff @ 1/10 bkg rej | 0.8821 |
| sig_eff @ 1/50 bkg rej | 0.7228 |
| sig_eff @ 1/100 bkg rej | 0.6379 |
| sig_eff @ 1/500 bkg rej | 0.4664 |
| sig_eff @ 1/1000 bkg rej | 0.4070 |

---

## 4. XGBoost (`xgb_ohuang`)

### 4.1 Infrastructure

| Parameter | Value |
|-----------|-------|
| Slurm script | `xgb_ohuang/run_xgb_ohuang.slurm` |
| Partition | CPU (regular) |
| Account | m2616 |
| Nodes | 1 |
| CPUs | 32 |
| Wall time | 2:00:00 |
| Framework | XGBoost 3.2.0 |
| Tree method | `hist` (CPU-optimized histogram algorithm) |

### 4.2 Data

| Parameter | Value |
|-----------|-------|
| Input type | High-level physics features (hand-crafted) |
| Feature extraction | `extract_features.py` from ROOT files (data_root/*.root) |
| Feature count | **64 features** |
| Feature families | MET, HT, lepton kinematics (ℓ1/ℓ2/ℓ3 pT/η/mT/charge), di-lepton masses/ΔR, tri-lepton mass, hadronic-W (pT/η/m_Whad/ΔR), lepton-jet ΔR/masses, visible WW/bbWW, ΔR/Δφ cross-system |
| Train/val/holdout split | Matched by `(eventNumber, dsid)` join against EveNet parquet splits |
| Train events | ~2,053,896 |
| Val events | ~513,475 |
| Holdout events | 285,265 |
| Event weighting | `|event_weight|` × class-balance scaling |
| Class balancing | Normalized per-class: `w[y==1] *= bkg_|w|_sum / sig_|w|_sum` (≈362×) |
| Neg-weight events | 21,435 (7.5%) — abs() applied before training |

### 4.3 Feature List (64 total)

`pT_miss`, `met_phi`, `HT`, `HT_jet`, `HT_lep`, `HT_lepMET`, `n_jet`, `n_lep`,
`pT_l1/2/3`, `eta_l1/2/3`, `mT_l1/2/3`, `l1/2/3_charge`,
`m_l1l2`, `m_l1l3`, `m_l2l3`, `m_lll`, `dR_l1l2`, `dR_l1l3`, `dR_l2l3`,
`min_mllOS`, `m_min_ll_SFOC`, `dR_min_ll_SFOC`,
`pT_q1/q2`, `eta_q1/q2`, `m_Whad`, `pT_Whad`, `eta_Whad`, `dR_Whad`,
`dR_l1/2/3_j1/j2`, `m_l1/2/3_j1/j2`, `min_dR_l1/2/3_jj`,
`m_WW_vis`, `pT_WW_vis`, `dR_l1_Whad`, `dphi_l1_Whad`, `mT_WW_vis`,
`m_llljj`, `dR_m1j1/j2/l1/l2/l3`

### 4.4 Hyperparameters

| Parameter | Value |
|-----------|-------|
| Objective | `binary:logistic` |
| Eval metric | logloss + auc |
| eta (learning rate) | **0.05** |
| max_depth | **6** |
| subsample | **0.8** |
| colsample_bytree | **0.8** |
| min_child_weight | **1** |
| seed | 42 |
| nthread | 8 |
| Max boost rounds | 2000 |
| Early stopping rounds | 50 |
| Best iteration | **1993** |
| Best val AUC (train-time) | 0.9500 |
| Num trees in final model | 2000 |

### 4.5 Evaluation

| Metric | Value |
|--------|-------|
| Model file | `xgb_ohuang/model.ubj` |
| ROC AUC | **0.9503** |
| PR-AUC | **0.3289** |
| sig_eff @ 1/10 bkg rej | 0.8502 |
| sig_eff @ 1/50 bkg rej | 0.6356 |
| sig_eff @ 1/100 bkg rej | 0.5636 |
| sig_eff @ 1/500 bkg rej | 0.4021 |
| sig_eff @ 1/1000 bkg rej | 0.3376 |

---

## 5. ParticleTransformer (`pt_ohuang`)

### 5.1 Infrastructure

| Parameter | Value |
|-----------|-------|
| Script | `pt_ohuang/train_pt_ohuang.py` |
| Hardware | 1× A100 GPU (interactive session on Perlmutter) |
| Framework | PyTorch + weaver-core |
| AMP | `torch.cuda.amp.GradScaler` (mixed precision on A100) |

### 5.2 Data

| Parameter | Value |
|-----------|-------|
| Input type | Raw particles (low-level) |
| Particles per event | **18** |
| Particle features | **7** (energy, pt, eta, phi, btag, isLepton, charge) |
| 4-vector representation | (E, px, py, pz) from pt/eta/phi — shape (B, 4, 18) |
| Points (for kNN) | (eta, phi) — local embedding disabled |
| Parquet columns used | `x:i:j` (i=0..17, j=0..6) reshaped to (B, 7, 18) after transpose |
| Mask | `x_mask:i` — True=valid particle |
| Train/val/holdout | Same (eventNumber, dsid) join as EveNet and XGBoost |
| Event weighting | `|event_weight|` × class-balance scaling (scale_pos_weight ≈ 362) |
| Neg-weight events | 21,435 (7.5%) — abs() applied |

### 5.3 Model Architecture

| Parameter | Value |
|-----------|-------|
| Model | ParticleTransformer (weaver-core) |
| Pretrained weights | `particle_transformer/models/ParT_full.pt` (JetClass, 10-class) |
| input_dim | 7 (particle features) |
| pair_input_dim | 4 (Lorentz 4-vectors for interaction terms) |
| num_classes | 2 (binary: sig/bkg) |
| embed_dims | [128, 512, 128] |
| pair_embed_dims | [64, 64, 64] |
| num_heads | 8 |
| num_layers | 8 |
| num_cls_layers | 2 |
| activation | GELU |
| use_pre_activation_pair | False |
| enable_local_embedding | False (particles already ordered) |
| trim | True |
| Total parameters | ~(similar to original ParT, ~12M) |
| Layers NOT loaded from pretrained | `mod.fc.*` (classifier head — JetClass=10 classes vs ours=2) |
| Local embedding | Disabled |

### 5.4 Optimizer & Scheduler

| Layer group | Learning rate |
|-------------|--------------|
| Body (pretrained transformer) | **1e-5** |
| Head (`mod.fc.*`, re-init) | **1e-4** |

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Weight decay | 1e-4 |
| LR scheduler | CosineAnnealingLR (T_max=epochs, eta_min=1e-7) |
| Gradient clipping | via GradScaler (AMP) |
| Batch size | **512** |

### 5.5 Training Configuration

| Parameter | Value |
|-----------|-------|
| Max epochs | 50 |
| Early stopping monitor | val AUC |
| Early stopping patience | **10** |
| Early stopping mode | max (maximize AUC) |
| Best checkpoint | `pt_ohuang/model_best.pt` |

### 5.6 Evaluation

| Metric | Value |
|--------|-------|
| Model file | `pt_ohuang/model_best.pt` |
| ROC AUC | **0.9201** |
| PR-AUC | **0.1415** |
| sig_eff @ 1/10 bkg rej | 0.7788 |
| sig_eff @ 1/50 bkg rej | 0.5444 |
| sig_eff @ 1/100 bkg rej | 0.4433 |
| sig_eff @ 1/500 bkg rej | 0.2673 |
| sig_eff @ 1/1000 bkg rej | 0.1878 |

---

## 6. Full Performance Comparison

All metrics are `|event_weight|`-weighted on the identical holdout test set (285,265 events).

| Model | Input | Init | ROC AUC | PR-AUC | 1/10 | 1/50 | 1/100 | 1/500 | 1/1000 |
|-------|-------|------|---------|--------|------|------|-------|-------|--------|
| **EveNet Finetune** | Low-level | Pretrained EveNet | **0.9601** | **0.3969** | **0.882** | **0.723** | **0.638** | **0.466** | **0.407** |
| **EveNet Scratch** | Low-level | Random | 0.9563 | 0.3762 | 0.875 | 0.687 | 0.601 | 0.439 | 0.372 |
| **XGBoost** | 64 HLF | — | 0.9503 | 0.3289 | 0.850 | 0.636 | 0.564 | 0.402 | 0.338 |
| **ParT** | Low-level | Pretrained ParT (JetClass) | 0.9201 | 0.1415 | 0.779 | 0.544 | 0.443 | 0.267 | 0.188 |

**Signal efficiency gains at 1/100 background rejection (most physics-relevant):**
- EveNet Finetune vs XGBoost: **+7.4 pp** (+13% relative)
- EveNet Finetune vs ParT: **+19.5 pp** (+44% relative)
- EveNet Scratch vs ParT: **+15.7 pp** (+35% relative)
- XGBoost vs ParT: **+12.1 pp** (+27% relative)

**PR-AUC** (signal-rare regime, most discriminating in HEP):
- EveNet Finetune (0.397) vs ParT (0.142): **2.8× higher**
- EveNet Finetune (0.397) vs XGBoost (0.329): **1.2× higher**

---

## 7. Key Notes & Anomalies

### abs_event_weight fix
The `abs_event_weight: true` YAML flag was silently ignored in all runs prior to
`2026-04-03_145650` and `2026-04-03_145915`. The `evenet/engine.py` in the conda env
(`miniconda/envs/ray/lib/python3.12/site-packages/evenet/engine.py`) was missing the
implementation — it read `apply_event_weight` but not `abs_event_weight`. The fix was patched
directly into the installed engine.py on 2026-04-08. EveNet_Public/evenet/engine.py had the
correct implementation but is NOT an editable install (different hashes confirmed).

### Negative loss in earlier finetune_absw run
`2026-04-02_finetune_absw` (job 50928216) showed `train/loss = -0.24446` at epoch 81
(val/loss was +0.272 — unaffected). This was caused by signed negative MC weights inverting the
cross-entropy numerator when `abs_event_weight` was silently not applied. The `2026-04-03`
runs with the patched engine had no negative losses.

### ParT vs EveNet gap
ParT underperforms EveNet Scratch by 3.6 pp AUC despite both using raw particle inputs and
pretrained weights. Key differences: (1) ParT was trained on 1 GPU (vs 16 for EveNet),
limiting effective batch size and training stability; (2) EarlyStopping patience=10 is very
aggressive for a single-GPU run; (3) EveNet's architecture is purpose-built for HEP events
(PET encoder) vs ParT's generic jet classification design.

### XGBoost competitive with EveNet
XGBoost with 64 hand-crafted HLF achieves AUC=0.9503, only 0.006 below EveNet Scratch
(0.9563). However the PR-AUC gap (0.329 vs 0.376) is larger, meaning EveNet is more
discriminating in the high-purity / signal-rare regime relevant for discovery.

### YAML path fix (launch scripts)
Previous runs used `mktemp /tmp/...` for the runtime-patched yaml. Ray worker nodes on other
physical hosts cannot access `/tmp/` of the head node, causing `FileNotFoundError` at worker
startup. All launch scripts now write to `${TRAIN_DIR}/train_config.yaml` on the shared CFS
Lustre filesystem.
