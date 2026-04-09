# HH → WW\*bb → 3ℓ0τ · κ<sub>λ</sub> = 1 · ML Study

> **Four ML models benchmarked on LHC Run 2 full dataset for di-Higgs signal classification**  
> Task: HH → WW\*bb → 3ℓ0τ · Standard Model coupling (κ<sub>λ</sub> = 1)  
> Platform: Perlmutter (NERSC) · 16× A100 GPUs  

---

## Model Performance at a Glance

```mermaid
xychart-beta
    title "ROC AUC — Holdout Test Set (285,265 events)"
    x-axis ["EveNet Finetune", "EveNet Scratch", "XGBoost", "ParT"]
    y-axis "AUC" 0.88 --> 0.98
    bar [0.9601, 0.9563, 0.9503, 0.9201]
```

```mermaid
xychart-beta
    title "PR-AUC — Signal-Rare Regime (Physics-Relevant)"
    x-axis ["EveNet Finetune", "EveNet Scratch", "XGBoost", "ParT"]
    y-axis "PR-AUC" 0.0 --> 0.45
    bar [0.3969, 0.3762, 0.3289, 0.1415]
```

---

## Signal Efficiency vs. Background Rejection

```mermaid
xychart-beta
    title "Signal Efficiency @ 1/100 Background Rejection"
    x-axis ["EveNet Finetune", "EveNet Scratch", "XGBoost", "ParT"]
    y-axis "Signal Efficiency" 0.3 --> 0.75
    bar [0.6379, 0.6005, 0.5636, 0.4433]
    line [0.6379, 0.6005, 0.5636, 0.4433]
```

| Comparison | Δ sig_eff @ 1/100 bkg rej | Relative gain |
|---|---|---|
| EveNet Finetune vs XGBoost | **+7.4 pp** | +13% |
| EveNet Finetune vs ParT | **+19.5 pp** | +44% |
| EveNet Scratch vs ParT | **+15.7 pp** | +35% |
| XGBoost vs ParT | **+12.1 pp** | +27% |

---

## Full Results Table

| Model | Input | Init | ROC AUC | PR-AUC | 1/10 | 1/50 | **1/100** | 1/500 | 1/1000 |
|---|---|---|---|---|---|---|---|---|---|
| **EveNet Finetune** | Low-level particles | Pretrained EveNet-20M | **0.9601** | **0.3969** | 0.882 | 0.723 | **0.638** | 0.466 | 0.407 |
| **EveNet Scratch** | Low-level particles | Random | 0.9563 | 0.3762 | 0.875 | 0.687 | 0.601 | 0.439 | 0.372 |
| **XGBoost** | 64 high-level features | — | 0.9503 | 0.3289 | 0.850 | 0.636 | 0.564 | 0.402 | 0.338 |
| **ParT** | Low-level particles | Pretrained ParT (JetClass) | 0.9201 | 0.1415 | 0.779 | 0.544 | 0.443 | 0.267 | 0.188 |

*Signal efficiency columns = sig_eff @ 1/N background rejection rate*

---

## Evaluation Plots

### ROC & PR Curves — All 4 Models
![Evaluation Comparison](plots/evaluation_comparison_ohuang_2026-04-08.png)

### EveNet Training Loss Curves
![Loss Curves](plots/loss_curves_2026-04-03.png)

---

## Pipeline Architecture

```mermaid
flowchart TD
    A[ROOT Files\nRun 2 Full Dataset\nkλ=1] --> B[ROOT → NPZ → Parquet\nConverter Pipeline]
    B --> C{Train / Val / Holdout Split\nby eventNumber + dsid}

    C --> D1[EveNet Scratch\n20M params · PET\n16× A100 GPUs · 2h33m\nLion optimizer · LR=1e-5]
    C --> D2[EveNet Finetune\n20M params · PET\n16× A100 GPUs · 2h58m\nLion · LR body=1e-5, head=1e-4]
    C --> D3[XGBoost\n64 hand-crafted HLF\n1 CPU node · 2000 trees\neta=0.05, max_depth=6]
    C --> D4[ParticleTransformer\n~12M params · weaver-core\n1× A100 GPU\nAdamW · CosineAnnealingLR]

    D1 --> E1[epoch=54\nval/loss=0.2429]
    D2 --> E2[epoch=69\nval/loss=0.2362]
    D3 --> E3[iter=1993\nval AUC=0.9500]
    D4 --> E4[best checkpoint\nval AUC→0.9201]

    E1 --> F[Holdout Evaluation\n285,265 events\nsig=41,624 · bkg=243,641]
    E2 --> F
    E3 --> F
    E4 --> F

    F --> G1[EveNet Finetune\nAUC=0.9601 ⭐]
    F --> G2[EveNet Scratch\nAUC=0.9563]
    F --> G3[XGBoost\nAUC=0.9503]
    F --> G4[ParT\nAUC=0.9201]

    style D2 fill:#1a6b3c,color:#fff
    style G1 fill:#1a6b3c,color:#fff
    style D1 fill:#2563eb,color:#fff
    style G2 fill:#2563eb,color:#fff
    style D3 fill:#7c3aed,color:#fff
    style G3 fill:#7c3aed,color:#fff
    style D4 fill:#b45309,color:#fff
    style G4 fill:#b45309,color:#fff
```

---

## Model Details

### EveNet (Scratch & Finetune)

```mermaid
flowchart LR
    subgraph Input
        P[18 Particles\n7 features each\npT η φ E btag isLep charge]
        G[6 Global Conditions\nn_lep n_jet n_bjet ...]
    end

    subgraph EveNet-20M [EveNet-20M Architecture]
        OE[ObjectEncoder] --> PET[PET\nParticle Encoder Transformer]
        GE[GlobalEmbedding] --> PET
        PET --> CLS[Classification Head\nbinary: sig vs bkg]
    end

    subgraph Training
        LION[Lion Optimizer]
        EMA[EMA decay=0.999]
        ES[EarlyStopping\npatience=30]
    end

    P --> OE
    G --> GE
    CLS --> Score[Signal Score]
    LION --> EveNet-20M
    EMA --> EveNet-20M
    ES --> EveNet-20M

    style PET fill:#2563eb,color:#fff
    style CLS fill:#1a6b3c,color:#fff
```

**Key difference — Finetune vs Scratch:**  
Finetune loads pretrained EveNet-20M body weights (trained on large HEP dataset).  
GlobalEmbedding + Classification head are re-initialized (shape mismatch handled by `safe_load_state`).

### XGBoost — Feature Engineering

```mermaid
mindmap
  root((64 Features))
    Global
      pT_miss · met_phi
      HT · HT_jet · HT_lep
      n_jet · n_lep
    Leptons
      pT/η/mT/charge ℓ1/2/3
      m_l1l2 · m_l1l3 · m_l2l3
      m_lll · dR_l1l2/l3/l2l3
      min_mllOS · m_min_ll_SFOC
    Hadronic W
      pT/η/m_Whad
      dR_Whad · q1/q2 kinematics
    Cross-system
      dR/m lepton-jet pairs
      m_WW_vis · mT_WW_vis
      m_llljj · dR cross terms
```

---

## Infrastructure

```mermaid
flowchart LR
    NERSC[NERSC Perlmutter] --> SLURM[Slurm Scheduler]
    SLURM --> GPU[4 Nodes × 4× A100\n= 16 GPUs total]
    GPU --> RAY[Ray TorchTrainer\n+ RayDDPStrategy]
    RAY --> PL[PyTorch Lightning]
    PL --> EveNet[EveNet Training]

    SLURM --> CPU[1 CPU Node\n32 cores]
    CPU --> XGB[XGBoost HIST\nCPU-optimized]

    style GPU fill:#1a6b3c,color:#fff
    style RAY fill:#2563eb,color:#fff
```

| Resource | EveNet | XGBoost | ParT |
|---|---|---|---|
| Nodes | 4 | 1 | 1 |
| GPUs | 16× A100 | — | 1× A100 |
| Wall time | ~2.5–3h | ~2h | — |
| Scheduler | Slurm (gpu_ss11) | Slurm (regular) | Interactive |
| Effective batch | 4,096 (16×256) | — | 512 |

---

## Dataset

| Property | Value |
|---|---|
| Physics process | HH → WW\*bb → 3ℓ0τ |
| κ<sub>λ</sub> | **1** (Standard Model) |
| Run | LHC Run 2 (2016–2018) |
| Train events | ~2,053,896 |
| Val events | ~513,475 |
| **Holdout events** | **285,265** (sig=41,624 · bkg=243,641) |
| Negative-weight events | 21,435 (7.51% of training) |
| Weight handling | `abs_event_weight=True` — absolute value applied before loss |
| Split strategy | Event-level by `(eventNumber, dsid)` — no leakage |

### Event Weight Fix (Important)

> Prior runs (`pre-2026-04-03`) had `abs_event_weight: true` set in YAML but **silently ignored** by the installed EveNet engine. This caused ~8% of background events with negative NLO MC weights to invert the cross-entropy, producing negative training losses. The `2026-04-03` runs here are the **first correctly trained** models.

---

## Key Findings

1. **EveNet Finetune wins** across all metrics. Pretrained body weights provide a faster start and better final AUC (0.9601 vs 0.9563 scratch).
2. **PR-AUC gap is larger than ROC AUC gap** — in the signal-rare regime (physics-relevant for discovery), EveNet Finetune is 2.8× better than ParT and 1.2× better than XGBoost.
3. **XGBoost is competitive on ROC AUC** (Δ=0.006 vs EveNet Scratch) but falls significantly behind in PR-AUC — high-level features miss rare signal topology information.
4. **ParT underperforms** despite pretrained weights, likely due to: 1-GPU training limiting batch diversity, aggressive EarlyStopping (patience=10), and a jet-classification architecture not ideal for HEP multi-object events.

---

## Repository Structure

```
kl1-hh-ml-study/
├── README.md                          ← this file
├── training_review_all4_2026-04-08.md ← full run details for all 4 models
└── plots/
    ├── evaluation_comparison_ohuang_2026-04-08.png  ← ROC & PR curves
    └── loss_curves_2026-04-03.png                   ← EveNet training dynamics
```

---

*Study conducted on [NERSC Perlmutter](https://docs.nersc.gov/systems/perlmutter/) under project m2616.*  
*EveNet architecture: [EveNet](https://github.com/Alexanders101/EveNet) · ParticleTransformer: [weaver-core](https://github.com/jet-universe/particle_transformer)*
