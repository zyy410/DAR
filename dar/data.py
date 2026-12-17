from __future__ import annotations
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

ACTIVITIES = [
    9,
    10,
    11,
    13,
    14,
]


ACTIVITY_NAMES = {
    9: "WALK",
    10: "AFC",
    11: "DRINK",
    13: "SIT",
    14: "STAND",
}


TIMESTAMP_COLUMN = (
    "TimestampSync_FormattedUnix_CAL"
)


CHANNELS = [
    "Accel_LN_X_CAL",
    "Accel_LN_Y_CAL",
    "Accel_LN_Z_CAL",
]


SOURCE_RATE_FALLBACK = 200.0


TARGET_RATE = 30.0


WINDOW_SECONDS = 10.0


WINDOW_LENGTH = int(
    round(
        TARGET_RATE
        *
        WINDOW_SECONDS
    )
)


GRAVITY = 9.80665


PROTOCOLS = {
    "nonoverlap": {
        "stride":
        WINDOW_LENGTH,

        "overlap":
        0.0,
    },

    "overlap50": {
        "stride":
        WINDOW_LENGTH // 2,

        "overlap":
        0.5,
    },
}


LABEL_MAPPING = {
    0: 0,
    1: 1,
    2: 1,
    3: 2,
    4: 3,
}


EXPECTED_COUNTS = {
    0: 35,
    1: 63,
    2: 21,
    3: 16,
}


FILE_RE = re.compile(
    r"^(\d+)_session(\d+)_wristr\.csv$"
)


def load_labels(raw_root):
    label_path = (
        raw_root
        / "Information_Sheet_Version_1.csv"
    )

    if not label_path.exists():
        raise FileNotFoundError(
            label_path
        )

    df = pd.read_csv(
        label_path
    )

    required = {
        "PatientID",
        "Severity_Level",
    }

    missing = (
        required
        -
        set(
            df.columns
        )
    )

    if missing:
        raise RuntimeError(
            f"Missing columns: "
            f"{sorted(missing)}"
        )

    df["PatientID"] = (
        pd.to_numeric(
            df["PatientID"],
            errors="raise",
        )
        .astype(int)
    )

    df["Severity_Level"] = (
        pd.to_numeric(
            df["Severity_Level"],
            errors="raise",
        )
        .astype(int)
    )

    if df["PatientID"].duplicated().any():
        raise RuntimeError(
            "Duplicate PatientID."
        )

    unexpected = (
        set(
            df[
                "Severity_Level"
            ].unique()
        )
        -
        set(
            LABEL_MAPPING
        )
    )

    if unexpected:
        raise RuntimeError(
            f"Unexpected severity values: "
            f"{sorted(unexpected)}"
        )

    df["class4"] = (
        df[
            "Severity_Level"
        ]
        .map(
            LABEL_MAPPING
        )
        .astype(int)
    )

    counts = {
        int(k):
        int(v)

        for k, v
        in (
            df[
                "class4"
            ]
            .value_counts()
            .sort_index()
            .to_dict()
            .items()
        )
    }

    print()
    print("=" * 110)
    print("LABEL SUMMARY")
    print("=" * 110)

    print(
        f"file       : {label_path}"
    )

    print(
        f"patients   : {len(df)}"
    )

    print(
        "raw        :",
        df[
            "Severity_Level"
        ]
        .value_counts()
        .sort_index()
        .to_dict(),
    )

    print(
        "mapped     :",
        counts,
    )

    if (
        len(df) == 135
        and
        counts != EXPECTED_COUNTS
    ):
        raise RuntimeError(
            f"Unexpected mapped counts: "
            f"{counts}"
        )

    return (
        df,
        label_path,
    )


def parse_file(path):
    match = FILE_RE.match(
        path.name
    )

    if match is None:
        raise ValueError(
            path.name
        )

    return (
        int(
            match.group(1)
        ),
        int(
            match.group(2)
        ),
    )


def estimate_rate(frame):
    if (
        TIMESTAMP_COLUMN
        not in frame.columns
    ):
        return (
            SOURCE_RATE_FALLBACK,
            "fallback",
        )

    ts = pd.to_datetime(
        frame[
            TIMESTAMP_COLUMN
        ],
        format=
        "%Y/%m/%d %H:%M:%S.%f",
        errors="coerce",
    ).dropna()

    if len(ts) < 10:
        return (
            SOURCE_RATE_FALLBACK,
            "fallback",
        )

    ns = (
        ts.astype(
            "int64"
        )
        .to_numpy()
    )

    dt = (
        np.diff(ns)
        .astype(
            np.float64
        )
        /
        1e9
    )

    dt = dt[
        np.isfinite(dt)
        &
        (
            dt > 0
        )
    ]

    if len(dt) < 5:
        return (
            SOURCE_RATE_FALLBACK,
            "fallback",
        )

    rate = (
        1.0
        /
        float(
            np.median(dt)
        )
    )

    if (
        not np.isfinite(rate)
        or
        rate < 50
        or
        rate > 500
    ):
        return (
            SOURCE_RATE_FALLBACK,
            "fallback",
        )

    return (
        float(rate),
        "timestamp",
    )


def resample_30hz(
    signal,
    source_rate,
):
    ratio = Fraction(
        TARGET_RATE
        /
        float(
            source_rate
        )
    ).limit_denominator(
        10000
    )

    out = resample_poly(
        signal,
        up=ratio.numerator,
        down=ratio.denominator,
        axis=0,
    )

    return (
        out.astype(
            np.float32,
            copy=False,
        ),
        ratio.numerator,
        ratio.denominator,
    )


def load_sessions(
    raw_root,
):
    labels_df, label_path = (
        load_labels(
            raw_root
        )
    )

    label_map = (
        labels_df
        .set_index(
            "PatientID"
        )
        .to_dict(
            orient="index"
        )
    )

    files = sorted(
        raw_root.glob(
            "person*/*_wristr.csv"
        )
    )

    if not files:
        files = sorted(
            raw_root.glob(
                "**/*_wristr.csv"
            )
        )

    selected = []

    for path in files:
        try:
            pid, activity = (
                parse_file(
                    path
                )
            )

        except ValueError:
            continue

        if activity in ACTIVITIES:
            selected.append(
                path
            )

    if not selected:
        raise RuntimeError(
            "No selected Shimmer sessions."
        )

    sessions = []
    manifest = []
    skipped = []

    rate_counter = Counter()

    print()
    print("=" * 110)
    print("SHIMMER DATA")
    print("=" * 110)

    print(
        f"root             : {raw_root}"
    )

    print(
        f"all wristr files : {len(files)}"
    )

    print(
        f"selected files   : {len(selected)}"
    )

    for source_id, path in enumerate(
        selected
    ):
        pid, activity = (
            parse_file(
                path
            )
        )

        if pid not in label_map:
            skipped.append(
                {
                    "path":
                    str(path),

                    "reason":
                    "missing_label",
                }
            )

            continue

        try:
            frame = pd.read_csv(
                path,
                skiprows=[1],
            )

        except Exception as exc:
            skipped.append(
                {
                    "path":
                    str(path),

                    "reason":
                    repr(exc),
                }
            )

            continue

        missing = (
            set(CHANNELS)
            -
            set(
                frame.columns
            )
        )

        if missing:
            skipped.append(
                {
                    "path":
                    str(path),

                    "reason":
                    f"missing_channels:{missing}",
                }
            )

            continue

        source_rate, rate_method = (
            estimate_rate(
                frame
            )
        )

        signal = (
            frame[
                CHANNELS
            ]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .to_numpy(
                dtype=np.float32
            )
        )

        finite = np.isfinite(
            signal
        ).all(
            axis=1
        )

        removed = int(
            (
                ~finite
            ).sum()
        )

        signal = signal[
            finite
        ]

        if len(signal) < 2:
            continue

        # m/s² -> g
        signal = (
            signal
            /
            np.float32(
                GRAVITY
            )
        )

        (
            signal30,
            up,
            down,
        ) = resample_30hz(
            signal,
            source_rate,
        )

        raw_y = int(
            label_map[
                pid
            ][
                "Severity_Level"
            ]
        )

        y = int(
            LABEL_MAPPING[
                raw_y
            ]
        )

        sessions.append(
            {
                "source_id":
                int(source_id),

                "patient":
                int(pid),

                "activity":
                int(activity),

                "raw_y":
                raw_y,

                "y":
                y,

                "signal":
                signal30,

                "path":
                str(path),
            }
        )

        manifest.append(
            {
                "source_id":
                int(source_id),

                "patient":
                int(pid),

                "activity":
                int(activity),

                "activity_name":
                ACTIVITY_NAMES[
                    activity
                ],

                "raw_y":
                raw_y,

                "class4":
                y,

                "path":
                str(path),

                "source_rate":
                float(
                    source_rate
                ),

                "rate_method":
                rate_method,

                "resample_up":
                int(up),

                "resample_down":
                int(down),

                "raw_valid_samples":
                int(
                    len(signal)
                ),

                "removed_invalid":
                removed,

                "samples_30hz":
                int(
                    len(signal30)
                ),

                "duration_seconds":
                float(
                    len(signal30)
                    /
                    TARGET_RATE
                ),
            }
        )

        rate_counter[
            round(
                source_rate,
                4,
            )
        ] += 1

    print(
        f"usable sessions  : "
        f"{len(sessions)}"
    )

    print(
        f"skipped          : "
        f"{len(skipped)}"
    )

    print(
        "source rates     :",
        dict(
            sorted(
                rate_counter.items()
            )
        ),
    )

    return (
        sessions,
        pd.DataFrame(
            manifest
        ),
        pd.DataFrame(
            skipped
        ),
        labels_df,
        label_path,
    )


def build_cache(
    sessions,
    protocol,
    cache_path,
    window_manifest_path,
    metadata_path,
):
    stride = int(
        PROTOCOLS[
            protocol
        ][
            "stride"
        ]
    )

    xs = []
    ys = []
    subjects = []
    activities = []
    source_ids = []
    starts = []

    rows = []

    for session in sessions:
        signal = session[
            "signal"
        ]

        for local_id, start in enumerate(
            range(
                0,
                len(signal)
                -
                WINDOW_LENGTH
                +
                1,
                stride,
            )
        ):
            stop = (
                start
                +
                WINDOW_LENGTH
            )

            window = signal[
                start:
                stop
            ]

            if (
                window.shape
                !=
                (
                    WINDOW_LENGTH,
                    3,
                )
            ):
                continue

            if not np.isfinite(
                window
            ).all():
                continue

            idx = len(xs)

            xs.append(
                window.T.astype(
                    np.float32,
                    copy=False,
                )
            )

            ys.append(
                session[
                    "y"
                ]
            )

            subjects.append(
                session[
                    "patient"
                ]
            )

            activities.append(
                session[
                    "activity"
                ]
            )

            source_ids.append(
                session[
                    "source_id"
                ]
            )

            starts.append(
                start
            )

            rows.append(
                {
                    "window_index":
                    idx,

                    "patient":
                    session[
                        "patient"
                    ],

                    "activity":
                    session[
                        "activity"
                    ],

                    "activity_name":
                    ACTIVITY_NAMES[
                        session[
                            "activity"
                        ]
                    ],

                    "class4":
                    session[
                        "y"
                    ],

                    "source_id":
                    session[
                        "source_id"
                    ],

                    "window_id_in_session":
                    local_id,

                    "start_sample":
                    start,

                    "stop_sample":
                    stop,

                    "start_seconds":
                    start
                    /
                    TARGET_RATE,

                    "stop_seconds":
                    stop
                    /
                    TARGET_RATE,
                }
            )

    x = np.stack(
        xs
    ).astype(
        np.float32
    )

    y = np.asarray(
        ys,
        dtype=np.int64,
    )

    subject = np.asarray(
        subjects,
        dtype=np.int64,
    )

    activity = np.asarray(
        activities,
        dtype=np.int64,
    )

    source_id = np.asarray(
        source_ids,
        dtype=np.int64,
    )

    window_start = np.asarray(
        starts,
        dtype=np.int64,
    )

    if (
        x.ndim != 3
        or
        x.shape[1:] != (
            3,
            WINDOW_LENGTH,
        )
    ):
        raise RuntimeError(
            f"Unexpected x shape: "
            f"{x.shape}"
        )

    unique_subjects = np.unique(
        subject
    )

    if len(
        unique_subjects
    ) != 135:
        raise RuntimeError(
            f"Expected 135 subjects, "
            f"found {len(unique_subjects)}"
        )

    counts = {}

    for pid in unique_subjects:
        labels = np.unique(
            y[
                subject
                ==
                pid
            ]
        )

        if len(labels) != 1:
            raise RuntimeError(
                f"Patient {pid}: "
                f"inconsistent labels"
            )

        counts[
            int(
                labels[0]
            )
        ] = (
            counts.get(
                int(
                    labels[0]
                ),
                0,
            )
            +
            1
        )

    if counts != EXPECTED_COUNTS:
        raise RuntimeError(
            f"Unexpected class counts: "
            f"{counts}"
        )

    np.savez_compressed(
        cache_path,

        x=x,
        y=y,
        subject=subject,
        activity=activity,
        source_id=source_id,
        window_start=window_start,

        target_rate_hz=
        np.asarray(
            [TARGET_RATE],
            dtype=np.float32,
        ),

        window_seconds=
        np.asarray(
            [WINDOW_SECONDS],
            dtype=np.float32,
        ),

        stride_samples=
        np.asarray(
            [stride],
            dtype=np.int64,
        ),
    )

    pd.DataFrame(
        rows
    ).to_csv(
        window_manifest_path,
        index=False,
    )

    metadata = {
        "protocol":
        protocol,

        "target_rate_hz":
        TARGET_RATE,

        "window_seconds":
        WINDOW_SECONDS,

        "window_samples":
        WINDOW_LENGTH,

        "stride_samples":
        stride,

        "stride_seconds":
        stride
        /
        TARGET_RATE,

        "overlap_fraction":
        PROTOCOLS[
            protocol
        ][
            "overlap"
        ],

        "channels":
        CHANNELS,

        "n_windows":
        int(
            len(x)
        ),

        "n_patients":
        int(
            len(
                unique_subjects
            )
        ),

        "class_counts":
        counts,

        "activity_window_counts":
        {
            str(a):
            int(
                (
                    activity
                    ==
                    a
                ).sum()
            )

            for a in ACTIVITIES
        },

        "activity_patient_counts":
        {
            str(a):
            int(
                len(
                    np.unique(
                        subject[
                            activity
                            ==
                            a
                        ]
                    )
                )
            )

            for a in ACTIVITIES
        },

        "note":
        (
            "Overlapping windows are correlated "
            "temporal views, not independent patients."
        ),
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "x": x,
        "y": y,
        "subject": subject,
        "activity": activity,
    }


def load_cache(path):
    data = np.load(
        path,
        allow_pickle=False,
    )

    arrays = {
        "x":
        np.asarray(
            data["x"],
            dtype=np.float32,
        ),

        "y":
        np.asarray(
            data["y"],
            dtype=np.int64,
        ),

        "subject":
        np.asarray(
            data["subject"],
            dtype=np.int64,
        ),

        "activity":
        np.asarray(
            data["activity"],
            dtype=np.int64,
        ),
    }

    if (
        arrays["x"].ndim != 3
        or
        arrays["x"].shape[1:] != (
            3,
            WINDOW_LENGTH,
        )
    ):
        raise RuntimeError(
            f"Bad cache shape: "
            f"{arrays['x'].shape}"
        )

    return arrays


def build_split(
    arrays_by_protocol,
    labels_df,
    path,
    seed,
):
    subject_sets = [
        set(
            np.unique(
                arrays[
                    "subject"
                ]
            ).tolist()
        )

        for arrays
        in arrays_by_protocol.values()
    ]

    common = set.intersection(
        *subject_sets
    )

    if len(common) != 135:
        raise RuntimeError(
            f"Common subjects = "
            f"{len(common)}"
        )

    table = (
        labels_df[
            labels_df[
                "PatientID"
            ].isin(
                common
            )
        ][
            [
                "PatientID",
                "class4",
            ]
        ]
        .sort_values(
            "PatientID"
        )
        .reset_index(
            drop=True
        )
    )

    patients = table[
        "PatientID"
    ].to_numpy(
        dtype=np.int64
    )

    labels = table[
        "class4"
    ].to_numpy(
        dtype=np.int64
    )

    outer = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )

    rows = []

    for fold, (
        remain_idx,
        test_idx,
    ) in enumerate(
        outer.split(
            patients,
            labels,
        )
    ):
        remain_p = patients[
            remain_idx
        ]

        remain_y = labels[
            remain_idx
        ]

        test_p = patients[
            test_idx
        ]

        test_y = labels[
            test_idx
        ]

        inner = StratifiedShuffleSplit(
            n_splits=1,
            test_size=22,
            random_state=
            seed
            +
            1000
            +
            fold,
        )

        train_rel, val_rel = next(
            inner.split(
                remain_p,
                remain_y,
            )
        )

        groups = [
            (
                "train",
                remain_p[
                    train_rel
                ],
                remain_y[
                    train_rel
                ],
            ),

            (
                "validation",
                remain_p[
                    val_rel
                ],
                remain_y[
                    val_rel
                ],
            ),

            (
                "test",
                test_p,
                test_y,
            ),
        ]

        for split_name, pp, yy in groups:
            for pid, y in zip(
                pp,
                yy,
            ):
                rows.append(
                    {
                        "fold":
                        fold,

                        "split":
                        split_name,

                        "subject":
                        int(pid),

                        "class4":
                        int(y),
                    }
                )

    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        path,
        index=False,
    )

    return df
