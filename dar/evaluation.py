from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, mean_absolute_error

CLASS_LABELS = [
    0,
    1,
    2,
    3,
]


class PatientBagDataset(
    Dataset
):
    def __init__(
        self,
        arrays,
        patient_ids,
        windows_per_activity,
        seed,
        training,
    ):
        self.x = arrays[
            "x"
        ]

        self.y = arrays[
            "y"
        ]

        self.subject = arrays[
            "subject"
        ]

        self.activity = arrays[
            "activity"
        ]

        self.patient_ids = np.asarray(
            sorted(
                int(p)
                for p
                in patient_ids
            ),
            dtype=np.int64,
        )

        self.windows_per_activity = int(
            windows_per_activity
        )

        self.seed = int(seed)

        self.training = bool(
            training
        )

        self.epoch = 0

        all_activities = sorted(
            np.unique(
                self.activity
            ).tolist()
        )

        self.activity_to_slot = {
            int(a):
            int(i)

            for i, a
            in enumerate(
                all_activities
            )
        }

        self.pa = {}

        self.patient_label = {}

        for pid in self.patient_ids:
            idx = np.flatnonzero(
                self.subject
                ==
                pid
            )

            labels = np.unique(
                self.y[
                    idx
                ]
            )

            if len(labels) != 1:
                raise RuntimeError(
                    f"Patient {pid}: "
                    "inconsistent labels"
                )

            self.patient_label[
                int(pid)
            ] = int(
                labels[0]
            )

            amap = {}

            for a in np.unique(
                self.activity[
                    idx
                ]
            ):
                aidx = idx[
                    self.activity[
                        idx
                    ]
                    ==
                    a
                ]

                if len(aidx):
                    amap[
                        int(a)
                    ] = (
                        aidx.astype(
                            np.int64
                        )
                    )

            self.pa[
                int(pid)
            ] = amap

    def set_epoch(
        self,
        epoch,
    ):
        self.epoch = int(
            epoch
        )

    def __len__(self):
        return len(
            self.patient_ids
        )

    def __getitem__(
        self,
        position,
    ):
        pid = int(
            self.patient_ids[
                position
            ]
        )

        rng = np.random.default_rng(
            self.seed
            +
            1000003
            *
            self.epoch
            +
            7919
            *
            pid
        )

        xs = []
        acts = []
        indices = []

        for a in sorted(
            self.pa[
                pid
            ]
        ):
            candidates = (
                self.pa[
                    pid
                ][
                    a
                ]
            )

            if (
                self.training
                and
                self.windows_per_activity
                >
                0
            ):
                k = min(
                    self.windows_per_activity,
                    len(
                        candidates
                    ),
                )

                selected = rng.choice(
                    candidates,
                    size=k,
                    replace=False,
                )

            else:
                selected = candidates

            for idx in np.asarray(
                selected,
                dtype=np.int64,
            ):
                xs.append(
                    self.x[
                        int(idx)
                    ]
                )

                acts.append(
                    self.activity_to_slot[
                        int(a)
                    ]
                )

                indices.append(
                    int(idx)
                )

        return {
            "x":
            torch.from_numpy(
                np.stack(
                    xs
                ).astype(
                    np.float32
                )
            ),

            "activity_slot":
            torch.tensor(
                acts,
                dtype=torch.long,
            ),

            "label":
            torch.tensor(
                self.patient_label[
                    pid
                ],
                dtype=torch.long,
            ),

            "patient":
            torch.tensor(
                pid,
                dtype=torch.long,
            ),

            "index":
            torch.tensor(
                indices,
                dtype=torch.long,
            ),
        }


def patient_collate(
    items,
):
    xs = []
    acts = []
    owners = []
    labels = []
    patients = []
    indices = []

    for owner, item in enumerate(
        items
    ):
        n = int(
            item[
                "x"
            ].shape[0]
        )

        xs.append(
            item[
                "x"
            ]
        )

        acts.append(
            item[
                "activity_slot"
            ]
        )

        owners.append(
            torch.full(
                (
                    n,
                ),
                owner,
                dtype=torch.long,
            )
        )

        labels.append(
            item[
                "label"
            ]
        )

        patients.append(
            item[
                "patient"
            ]
        )

        indices.append(
            item[
                "index"
            ]
        )

    return {
        "x":
        torch.cat(
            xs,
            dim=0,
        ),

        "activity_slot":
        torch.cat(
            acts,
            dim=0,
        ),

        "owner":
        torch.cat(
            owners,
            dim=0,
        ),

        "label":
        torch.stack(
            labels
        ),

        "patient":
        torch.stack(
            patients
        ),

        "index":
        torch.cat(
            indices,
            dim=0,
        ),
    }


def make_patient_loader(
    dataset,
    batch_size,
    shuffle,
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
        int(batch_size),
        shuffle=
        bool(shuffle),
        num_workers=0,
        pin_memory=True,
        collate_fn=
        patient_collate,
        generator=(
            generator
            if shuffle
            else None
        ),
    )


def hierarchical_terms(
    window_logits,
    labels,
    owner,
    act,
):
    patient_logits = []

    lp_values = []
    la_values = []
    lw_values = []

    n_patients = int(
        len(labels)
    )

    for i in range(
        n_patients
    ):
        pm = (
            owner
            ==
            i
        )

        zp = window_logits[
            pm
        ]

        ap = act[
            pm
        ]

        activity_logits = []
        activity_ce = []
        window_ce = []

        for a in torch.unique(
            ap,
            sorted=True,
        ):
            am = (
                ap
                ==
                a
            )

            zw = zp[
                am
            ]

            za = zw.mean(
                dim=0
            )

            activity_logits.append(
                za
            )

            activity_ce.append(
                F.cross_entropy(
                    za.view(
                        1,
                        -1,
                    ),
                    labels[
                        i
                    ].view(1),
                )
            )

            target = (
                labels[
                    i
                ]
                .expand(
                    int(
                        zw.shape[0]
                    )
                )
            )

            window_ce.append(
                F.cross_entropy(
                    zw,
                    target,
                    reduction="mean",
                )
            )

        za_all = torch.stack(
            activity_logits
        )

        z_patient = (
            za_all.mean(
                dim=0
            )
        )

        patient_logits.append(
            z_patient
        )

        lp_values.append(
            F.cross_entropy(
                z_patient.view(
                    1,
                    -1,
                ),
                labels[
                    i
                ].view(1),
            )
        )

        la_values.append(
            torch.stack(
                activity_ce
            ).mean()
        )

        lw_values.append(
            torch.stack(
                window_ce
            ).mean()
        )

    patient_logits = torch.stack(
        patient_logits
    )

    L_P = torch.stack(
        lp_values
    ).mean()

    L_A = torch.stack(
        la_values
    ).mean()

    L_W = torch.stack(
        lw_values
    ).mean()

    return {
        "patient_logits":
        patient_logits,

        "L_P":
        L_P,

        "L_A":
        L_A,

        "L_W":
        L_W,

        "G_within":
        L_W
        -
        L_A,

        "G_between":
        L_A
        -
        L_P,
    }


def metrics_dict(
    y_true,
    y_pred,
    patient_nll,
):
    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=int,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=
        CLASS_LABELS,
    )

    support = cm.sum(
        axis=1
    )

    recall = np.divide(
        np.diag(cm),
        support,
        out=np.zeros(
            4,
            dtype=float,
        ),
        where=
        support > 0,
    )

    qwk = cohen_kappa_score(
        y_true,
        y_pred,
        labels=
        CLASS_LABELS,
        weights="quadratic",
    )

    if not np.isfinite(qwk):
        qwk = -1.0

    return {
        "acc":
        float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "bacc":
        float(
            recall.mean()
        ),

        "mf1":
        float(
            f1_score(
                y_true,
                y_pred,
                labels=
                CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),

        "qwk":
        float(qwk),

        "mae":
        float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),

        "patient_nll":
        float(
            patient_nll
        ),

        "recall_c0":
        float(
            recall[0]
        ),

        "recall_c1":
        float(
            recall[1]
        ),

        "recall_c2":
        float(
            recall[2]
        ),

        "recall_c3":
        float(
            recall[3]
        ),

        "cm":
        cm.tolist(),
    }


def better(
    candidate,
    incumbent,
):
    if incumbent is None:
        return True

    c = (
        candidate[
            "acc"
        ],
        candidate[
            "mf1"
        ],
        candidate[
            "qwk"
        ],
        candidate[
            "bacc"
        ],
        -
        candidate[
            "mae"
        ],
        -
        candidate[
            "patient_nll"
        ],
    )

    b = (
        incumbent[
            "acc"
        ],
        incumbent[
            "mf1"
        ],
        incumbent[
            "qwk"
        ],
        incumbent[
            "bacc"
        ],
        -
        incumbent[
            "mae"
        ],
        -
        incumbent[
            "patient_nll"
        ],
    )

    return c > b


@torch.no_grad()
def evaluate_patient_level(
    model,
    loader,
    device,
):
    model.eval()

    y_true = []
    y_pred = []

    rows = []

    n_total = 0
    nll_sum = 0.0

    risk_sum = {
        "L_P": 0.0,
        "L_A": 0.0,
        "L_W": 0.0,
        "G_within": 0.0,
        "G_between": 0.0,
    }

    for batch in loader:
        x = (
            batch["x"]
            .to(device)
            .float()
        )

        labels = (
            batch["label"]
            .to(device)
        )

        owner = (
            batch["owner"]
            .to(device)
        )

        act = (
            batch[
                "activity_slot"
            ]
            .to(device)
        )

        patients = (
            batch[
                "patient"
            ]
            .cpu()
            .numpy()
        )

        wl = model.window_logits(
            x
        )

        terms = hierarchical_terms(
            wl,
            labels,
            owner,
            act,
        )

        pl = terms[
            "patient_logits"
        ]

        probs = torch.softmax(
            pl,
            dim=1,
        )

        pred = probs.argmax(
            dim=1
        )

        nll = F.cross_entropy(
            pl,
            labels,
            reduction="none",
        )

        yy = (
            labels
            .cpu()
            .numpy()
        )

        pp = (
            pred
            .cpu()
            .numpy()
        )

        prob_np = (
            probs
            .cpu()
            .numpy()
        )

        nll_np = (
            nll
            .cpu()
            .numpy()
        )

        y_true.extend(
            yy.tolist()
        )

        y_pred.extend(
            pp.tolist()
        )

        batch_n = len(
            labels
        )

        n_total += (
            batch_n
        )

        nll_sum += float(
            nll.sum()
            .cpu()
        )

        for key in risk_sum:
            risk_sum[
                key
            ] += (
                float(
                    terms[
                        key
                    ]
                    .detach()
                    .cpu()
                )
                *
                batch_n
            )

        for i, pid in enumerate(
            patients
        ):
            rows.append(
                {
                    "subject":
                    int(pid),

                    "y_true":
                    int(
                        yy[i]
                    ),

                    "y_pred":
                    int(
                        pp[i]
                    ),

                    "patient_nll":
                    float(
                        nll_np[i]
                    ),

                    "prob_0":
                    float(
                        prob_np[
                            i,
                            0
                        ]
                    ),

                    "prob_1":
                    float(
                        prob_np[
                            i,
                            1
                        ]
                    ),

                    "prob_2":
                    float(
                        prob_np[
                            i,
                            2
                        ]
                    ),

                    "prob_3":
                    float(
                        prob_np[
                            i,
                            3
                        ]
                    ),
                }
            )

    metrics = metrics_dict(
        y_true,
        y_pred,
        patient_nll=
        nll_sum
        /
        n_total,
    )

    risks = {
        key:
        value
        /
        n_total

        for key, value
        in risk_sum.items()
    }

    return (
        metrics,
        risks,
        pd.DataFrame(
            rows
        ),
    )
