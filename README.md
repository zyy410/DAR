# DAR

Differential Activity Reweighting (DAR) adapts pretrained movement representations for wearable Parkinson's disease severity assessment.

![DAR framework](assets/framework.png)

## Installation

Python 3.11; PyTorch 2.14.0 (CUDA 13.0 in the evaluated environment).

```bash
pip install -r requirements.txt
git clone https://github.com/OxWearables/ssl-wearables.git
git -C ssl-wearables checkout 150550ea5d41800229c95e36f88f5bf0d2e7cf04
```

Follow the SSL-Wearables dependency and license instructions.

## Evaluation

Obtain authorized PDWearML Shimmer recordings and severity annotations, and the five fold-specific tensor-only checkpoints (`DAR_fold0.pt`–`DAR_fold4.pt`). See [Releases](https://github.com/zyy410/DAR/releases) for checkpoint availability.

```bash
python reproduce.py \
    --data-root /path/to/shimmer \
    --harnet-repo /path/to/ssl-wearables \
    --weights-dir /path/to/weights \
    --device cuda:0
```

Right-wrist acceleration (g), 30 Hz, 10-second windows, 50% overlap; WALK, AFC, DRINK, SIT and STAND. Five stratified participant-independent folds (seed 42) are generated locally. Window logits are averaged within activities and then across available activities. Pooled metrics are computed from held-out predictions using the four-grade `Severity_Level` mapping, not independent physician-assessed H&Y grades. No participant-level results are exported.

## Method

- `dar/method.py`: contribution-guided encoder gradient reweighting from a fold-specific linear-probe state.
- `configs/dar.json`: adaptation parameters.
- Checkpoints are selected by validation accuracy, with ties resolved by macro-F1, QWK, balanced accuracy, lower MAE and lower NLL.

The evaluation entry point supports checkpoint inference; standalone linear-probe training is not included.

## Attribution

[SSL-Wearables](https://github.com/OxWearables/ssl-wearables) — Copyright © 2022, University of Oxford. [Academic Use Licence](https://github.com/OxWearables/ssl-wearables/blob/150550ea5d41800229c95e36f88f5bf0d2e7cf04/LICENSE.md).
