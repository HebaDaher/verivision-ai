# System architecture

```mermaid
flowchart LR
    subgraph Data["src/data"]
        D1[CIFAR-10 train] --> S[Stratified split<br/>seed 2024]
        S --> TR[train 40k]
        S --> VA[validation 5k]
        S --> CA[calibration 5k]
        D2[CIFAR-10 test 10k]
        D3[SVHN test]
        D2 --> RC[src/robustness<br/>corruptions]
    end

    TR --> T[scripts/train.py<br/>src/training]
    VA --> T
    T --> CK[(best.pt)]

    CK --> E[scripts/evaluate.py]
    VA --> E
    CA --> E
    D2 --> E
    D3 --> E
    RC --> E
    E --> L[(logits.npz)]

    L --> A[scripts/analyze.py<br/>src/evaluation/posthoc.py]
    A --> CAL[src/calibration<br/>T fitted on calibration]
    A --> SEL[src/evaluation/selective<br/>threshold from validation]
    A --> OOD[src/evaluation/ood]
    A --> UNC[src/uncertainty]
    A --> R[(results/ summary + figures)]

    CK --> APP[app/streamlit_app.py]
    R --> APP
    APP --> GC[src/explainability<br/>Grad-CAM]
```

## Design decisions

| Decision | Reason |
|----------|--------|
| Store logits once, analyse many times | Calibration, selective prediction, OOD and robustness analysis need no GPU, run in seconds, and are unit-tested in NumPy. |
| Temperature and threshold fitted inside `posthoc.py` from named splits | One place enforces the data-use rules, and the output JSON records which split each was fitted on. |
| One split file shared by all runs | Every model and seed sees identical data; the fingerprint proves it. |
| `torch.load(..., weights_only=True)` | Loading a checkpoint cannot execute arbitrary code. |
| Uploaded images decoded only by Pillow with size, format and pixel limits | Untrusted files are never executed or saved. |
| Configs inherit from `configs/base.yaml` | Shared settings live in one place; each model config lists only what differs. |

## Module map

| Folder | Responsibility | Needs PyTorch |
|--------|----------------|---------------|
| `src/data` | download, transforms, stratified splits | splits: no; loaders: yes |
| `src/models` | custom CNN, ResNet-18, MobileNetV3, checkpoint I/O | yes |
| `src/training` | training loop, early stopping, checkpointing | yes |
| `src/evaluation` | metrics, selective prediction, OOD, post-hoc analysis, logit collection | `predict.py` only |
| `src/calibration` | ECE/MCE/NLL/Brier, reliability bins, temperature scaling | no |
| `src/uncertainty` | softmax, MSP, entropy, MC Dropout statistics; MC Dropout inference | `mc_dropout.py` only |
| `src/explainability` | Grad-CAM and overlays | yes |
| `src/robustness` | seeded corruptions at five severities | no |
| `src/visualization` | figures | no |
| `src/utils` | config, seeding, environment capture, tracking, upload validation | no |
| `app` | Streamlit dashboard | for live inference |
