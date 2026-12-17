from __future__ import annotations
import copy
import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from .model import model_from_transfer_state
from .evaluation import PatientBagDataset, make_patient_loader, evaluate_patient_level, better

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cudnn.allow_tf32 = False


def ce_numpy(
    logits,
    label,
):
    logits = np.asarray(
        logits,
        dtype=np.float64,
    )

    m = float(
        np.max(
            logits
        )
    )

    logsumexp = (
        m
        +
        math.log(
            float(
                np.exp(
                    logits
                    -
                    m
                ).sum()
            )
        )
    )

    return float(
        -
        logits[
            int(label)
        ]
        +
        logsumexp
    )


@torch.no_grad()
def compute_logits_for_indices(
    model,
    arrays,
    indices,
    device,
    batch_size,
):
    model.eval()

    logits = np.empty(
        (
            len(indices),
            4,
        ),
        dtype=np.float32,
    )

    for start in range(
        0,
        len(indices),
        batch_size,
    ):
        chunk = indices[
            start:
            start
            +
            batch_size
        ]

        x = torch.from_numpy(
            arrays["x"][
                chunk
            ]
        ).to(
            device
        ).float()

        z = model.window_logits(
            x
        )

        logits[
            start:
            start
            +
            len(chunk)
        ] = (
            z
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
        )

    return logits


@torch.no_grad()
def compute_dar_gates(
    model,
    arrays,
    patient_ids,
    device,
    credit_batch_size,
    epsilon,
    epoch,
):
    """
    Returns
    -------
    gates:
        np.ndarray [N_total_windows]
        Gate for train windows.
        Non-training windows remain 1.

    credit_df:
        patient/activity-level diagnostic table.

    Key normalization:
        per-patient WINDOW-weighted mean gate = 1.

    This normalizes the window-weighted mean gradient scaling
    coefficient within each participant.
    """

    patient_ids = np.asarray(
        patient_ids,
        dtype=np.int64,
    )

    train_mask = np.isin(
        arrays[
            "subject"
        ],
        patient_ids,
    )

    train_indices = np.flatnonzero(
        train_mask
    ).astype(
        np.int64
    )

    logits_compact = (
        compute_logits_for_indices(
            model,
            arrays,
            train_indices,
            device,
            credit_batch_size,
        )
    )

    logits_by_index = {
        int(idx):
        logits_compact[
            j
        ]

        for j, idx
        in enumerate(
            train_indices
        )
    }

    gates = np.ones(
        len(
            arrays["x"]
        ),
        dtype=np.float32,
    )

    rows = []

    for pid in sorted(
        int(x)
        for x
        in patient_ids
    ):
        pidx = np.flatnonzero(
            arrays[
                "subject"
            ]
            ==
            pid
        ).astype(
            np.int64
        )

        # Restrict to this training patient.
        pidx = pidx[
            np.isin(
                pidx,
                train_indices,
            )
        ]

        if len(pidx) == 0:
            raise RuntimeError(
                f"No train windows for "
                f"patient {pid}"
            )

        labels = np.unique(
            arrays["y"][
                pidx
            ]
        )

        if len(labels) != 1:
            raise RuntimeError(
                f"Patient {pid} has "
                f"inconsistent labels"
            )

        y = int(
            labels[0]
        )

        activities = sorted(
            int(a)
            for a
            in np.unique(
                arrays[
                    "activity"
                ][
                    pidx
                ]
            )
        )

        activity_indices = {}

        activity_logits = {}

        for activity in activities:
            aidx = pidx[
                arrays[
                    "activity"
                ][
                    pidx
                ]
                ==
                activity
            ]

            activity_indices[
                activity
            ] = aidx

            zz = np.stack(
                [
                    logits_by_index[
                        int(idx)
                    ]

                    for idx in aidx
                ],
                axis=0,
            )

            activity_logits[
                activity
            ] = zz.mean(
                axis=0
            )

        # -------------------------------------------------------------
        # One activity only:
        # no leave-one-out definition.
        # Keep vanilla encoder gradient.
        # -------------------------------------------------------------

        if len(
            activities
        ) <= 1:
            activity = (
                activities[0]
            )

            aidx = (
                activity_indices[
                    activity
                ]
            )

            gates[
                aidx
            ] = 1.0

            rows.append(
                {
                    "epoch":
                    int(epoch),

                    "patient":
                    int(pid),

                    "class4":
                    y,

                    "activity":
                    int(activity),

                    "n_windows":
                    int(
                        len(aidx)
                    ),

                    "patient_loss":
                    np.nan,

                    "loo_loss":
                    np.nan,

                    "delta_credit":
                    0.0,

                    "positive_credit":
                    0.0,

                    "gate":
                    1.0,

                    "single_activity":
                    True,
                }
            )

            continue

        za = np.stack(
            [
                activity_logits[
                    a
                ]
                for a
                in activities
            ],
            axis=0,
        )

        zp = za.mean(
            axis=0
        )

        patient_loss = (
            ce_numpy(
                zp,
                y,
            )
        )

        raw_credit = {}

        delta_credit = {}

        loo_loss = {}

        A = len(
            activities
        )

        for activity in activities:
            zminus = (
                A
                *
                zp
                -
                activity_logits[
                    activity
                ]
            ) / (
                A
                -
                1
            )

            loss_minus = (
                ce_numpy(
                    zminus,
                    y,
                )
            )

            delta = (
                loss_minus
                -
                patient_loss
            )

            loo_loss[
                activity
            ] = (
                loss_minus
            )

            delta_credit[
                activity
            ] = (
                delta
            )

            raw_credit[
                activity
            ] = (
                max(
                    delta,
                    0.0,
                )
                +
                float(
                    epsilon
                )
            )

        # -------------------------------------------------------------
        # Normalize the scaling coefficients by window count.
        # -------------------------------------------------------------

        total_windows = float(
            sum(
                len(
                    activity_indices[
                        a
                    ]
                )
                for a
                in activities
            )
        )

        weighted_raw_mean = (
            sum(
                len(
                    activity_indices[
                        a
                    ]
                )
                *
                raw_credit[
                    a
                ]

                for a
                in activities
            )
            /
            total_windows
        )

        if (
            not np.isfinite(
                weighted_raw_mean
            )
            or
            weighted_raw_mean
            <=
            0
        ):
            weighted_raw_mean = 1.0

        for activity in activities:
            gate = (
                raw_credit[
                    activity
                ]
                /
                weighted_raw_mean
            )

            aidx = (
                activity_indices[
                    activity
                ]
            )

            gates[
                aidx
            ] = np.float32(
                gate
            )

            rows.append(
                {
                    "epoch":
                    int(epoch),

                    "patient":
                    int(pid),

                    "class4":
                    y,

                    "activity":
                    int(activity),

                    "n_windows":
                    int(
                        len(aidx)
                    ),

                    "patient_loss":
                    float(
                        patient_loss
                    ),

                    "loo_loss":
                    float(
                        loo_loss[
                            activity
                        ]
                    ),

                    "delta_credit":
                    float(
                        delta_credit[
                            activity
                        ]
                    ),

                    "positive_credit":
                    float(
                        max(
                            delta_credit[
                                activity
                            ],
                            0.0,
                        )
                    ),

                    "gate":
                    float(
                        gate
                    ),

                    "single_activity":
                    False,
                }
            )

        # Check window-weighted gate normalization.
        patient_gate_mean = float(
            np.mean(
                gates[
                    pidx
                ]
            )
        )

        if not np.isclose(
            patient_gate_mean,
            1.0,
            atol=1e-5,
            rtol=1e-5,
        ):
            raise RuntimeError(
                f"DAR gate normalization "
                f"failed for patient {pid}: "
                f"{patient_gate_mean}"
            )

    credit_df = pd.DataFrame(
        rows
    )

    return (
        gates,
        credit_df,
    )


class GatedFlatDataset(
    Dataset
):
    def __init__(
        self,
        arrays,
        patient_ids,
        gates,
    ):
        self.arrays = arrays

        self.indices = np.flatnonzero(
            np.isin(
                arrays[
                    "subject"
                ],
                np.asarray(
                    patient_ids,
                    dtype=np.int64,
                ),
            )
        ).astype(
            np.int64
        )

        self.gates = gates

    def __len__(self):
        return len(
            self.indices
        )

    def __getitem__(
        self,
        i,
    ):
        idx = int(
            self.indices[
                i
            ]
        )

        return {
            "x":
            torch.from_numpy(
                self.arrays[
                    "x"
                ][
                    idx
                ].astype(
                    np.float32,
                    copy=False,
                )
            ),

            "label":
            torch.tensor(
                int(
                    self.arrays[
                        "y"
                    ][
                        idx
                    ]
                ),
                dtype=torch.long,
            ),

            "gate":
            torch.tensor(
                float(
                    self.gates[
                        idx
                    ]
                ),
                dtype=torch.float32,
            ),

            "index":
            torch.tensor(
                idx,
                dtype=torch.long,
            ),
        }


def gated_collate(
    items,
):
    return {
        "x":
        torch.stack(
            [
                item["x"]
                for item
                in items
            ]
        ),

        "label":
        torch.stack(
            [
                item["label"]
                for item
                in items
            ]
        ),

        "gate":
        torch.stack(
            [
                item["gate"]
                for item
                in items
            ]
        ),

        "index":
        torch.stack(
            [
                item["index"]
                for item
                in items
            ]
        ),
    }


def make_gated_loader(
    dataset,
    batch_size,
    seed,
):
    generator = (
        torch.Generator()
        .manual_seed(
            int(seed)
        )
    )

    return DataLoader(
        dataset,
        batch_size=
        int(
            batch_size
        ),
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=
        gated_collate,
        generator=
        generator,
    )


def make_patient_eval_loader(
    arrays,
    patient_ids,
    batch_size,
    seed,
):
    ds = PatientBagDataset(
        arrays,
        patient_ids,
        windows_per_activity=0,
        seed=
        seed,
        training=False,
    )

    return make_patient_loader(
        ds,
        batch_size,
        False,
        seed,
    )


def train_dar_fold(*, fold, arrays, train_ids, val_ids, lp_state, device, args, harnet_repo):
    seed_all(args.seed)
    model = model_from_transfer_state(harnet_repo, lp_state, device)
    for p in model.parameters():
        p.requires_grad = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.ft_lr, weight_decay=args.weight_decay)
    val_loader = make_patient_eval_loader(arrays, val_ids, args.eval_patient_batch_size, args.seed)
    best_metrics, best_risks, _ = evaluate_patient_level(model, val_loader, device)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    history = []
    forward_checked = False
    print()
    print('=' * 160)
    print(f'FOLD {fold} | DAR')
    print('=' * 160)
    print('start              : true LINEAR_PROBE')
    print('base loss          : flat-window CE')
    print('BN                 : normal train/update')
    print('train windows      : ALL')
    print('credit             : detached leave-one-activity-out patient loss')
    print('encoder routing    : positive functional credit')
    print(f"epoch=000 | ValACC={best_metrics['acc']:.4f} | BAcc={best_metrics['bacc']:.4f} | MF1={best_metrics['mf1']:.4f} | QWK={best_metrics['qwk']:.4f} | NLL={best_metrics['patient_nll']:.4f}")
    for epoch in range(1, args.ft_epochs + 1):
        gates, credit_df = compute_dar_gates(model=model, arrays=arrays, patient_ids=train_ids, device=device, credit_batch_size=args.credit_batch_size, epsilon=args.credit_epsilon, epoch=epoch)
        train_mask = np.isin(arrays['subject'], train_ids)
        train_gates = gates[train_mask]
        positive_fraction = float((credit_df['delta_credit'] > 0).mean())
        train_ds = GatedFlatDataset(arrays, train_ids, gates)
        train_loader = make_gated_loader(train_ds, args.flat_batch_size, args.seed + epoch)
        model.train()
        losses = []
        for batch in train_loader:
            x = batch['x'].to(device).float()
            y = batch['label'].to(device)
            g = batch['gate'].to(device).float()
            optimizer.zero_grad(set_to_none=True)
            h = model.encoder(x)
            h = h.view(h.shape[0], -1)
            h_tilde = h.detach() + g.view(-1, 1) * (h - h.detach())
            if not forward_checked:
                max_feature_error = float((h_tilde - h).abs().max().detach().cpu())
                if max_feature_error > 1e-07:
                    raise RuntimeError(f'DAR changed forward features: {max_feature_error}')
                with torch.no_grad():
                    z_plain = model.classifier(h)
                    z_gated = model.classifier(h_tilde)
                    max_logit_error = float((z_plain - z_gated).abs().max().cpu())
                if max_logit_error > 1e-06:
                    raise RuntimeError(f'DAR changed forward logits: {max_logit_error}')
                print(f'[DAR FORWARD CHECK] feature_err={max_feature_error:.3e} | logit_err={max_logit_error:.3e}')
                forward_checked = True
            logits = model.classifier(h_tilde)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite DAR loss.')
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        vm, vr, _ = evaluate_patient_level(model, val_loader, device)
        activity_gate_means = credit_df.groupby('activity')['gate'].mean().to_dict()
        row = {'epoch': int(epoch), 'train_loss': float(np.mean(losses)), 'credit_positive_fraction': positive_fraction, 'window_gate_mean': float(np.mean(train_gates)), 'window_gate_std': float(np.std(train_gates)), 'window_gate_min': float(np.min(train_gates)), 'window_gate_max': float(np.max(train_gates)), 'val_acc': vm['acc'], 'val_bacc': vm['bacc'], 'val_mf1': vm['mf1'], 'val_qwk': vm['qwk'], 'val_mae': vm['mae'], 'val_patient_nll': vm['patient_nll'], 'val_L_P': vr['L_P'], 'val_L_A': vr['L_A'], 'val_L_W': vr['L_W'], 'val_G_within': vr['G_within'], 'val_G_between': vr['G_between']}
        for activity in [9, 10, 11, 13, 14]:
            row[f'gate_a{activity}'] = float(activity_gate_means.get(activity, np.nan))
        history.append(row)
        if better(vm, best_metrics):
            best_metrics = copy.deepcopy(vm)
            best_risks = copy.deepcopy(vr)
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = int(epoch)
            bad_epochs = 0
        else:
            bad_epochs += 1
        print(f"epoch={epoch:03d} | L={np.mean(losses):.4f} | credit+={positive_fraction:.3f} | gate={np.mean(train_gates):.3f}±{np.std(train_gates):.3f} | ValACC={vm['acc']:.4f} | MF1={vm['mf1']:.4f} | QWK={vm['qwk']:.4f} | best={best_metrics['acc']:.4f}@{best_epoch}")
        if epoch >= args.ft_min_epochs and bad_epochs >= args.ft_patience:
            print(f'Early stop: epoch={epoch}, best={best_epoch}')
            break
    model.load_state_dict(best_state, strict=True)
    return {'model': model, 'state_dict': best_state, 'best_epoch': best_epoch, 'metrics': best_metrics, 'risks': best_risks, 'history': pd.DataFrame(history)}
