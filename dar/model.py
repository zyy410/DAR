from __future__ import annotations
import sys
from pathlib import Path
import torch
import torch.nn as nn
from .data import WINDOW_LENGTH

def import_harnet10(repo):
    repo = repo.resolve()

    hubconf = (
        repo
        / "hubconf.py"
    )

    if not hubconf.exists():
        raise FileNotFoundError(
            hubconf
        )

    if str(repo) not in sys.path:
        sys.path.insert(
            0,
            str(repo),
        )

    from hubconf import harnet10

    return (
        harnet10,
        hubconf,
    )


def create_raw_harnet(
    repo,
    pretrained,
):
    constructor, _ = (
        import_harnet10(
            repo
        )
    )

    return constructor(
        pretrained=
        bool(pretrained),
        my_device="cpu",
        class_num=4,
    )


def infer_feature_dim(
    encoder,
):
    was_training = (
        encoder.training
    )

    encoder.eval()

    with torch.no_grad():
        dummy = torch.zeros(
            2,
            3,
            WINDOW_LENGTH,
        )

        h = encoder(
            dummy
        )

        h = h.view(
            h.shape[0],
            -1,
        )

    if was_training:
        encoder.train()

    return int(
        h.shape[1]
    )


class LinearTransferModel(
    nn.Module
):
    def __init__(
        self,
        encoder,
        feature_dim,
        n_classes=4,
    ):
        super().__init__()

        self.encoder = encoder

        self.classifier = nn.Linear(
            feature_dim,
            n_classes,
        )

    def window_features(
        self,
        x,
    ):
        h = self.encoder(
            x
        )

        return h.view(
            h.shape[0],
            -1,
        )

    def window_logits(
        self,
        x,
    ):
        return self.classifier(
            self.window_features(
                x
            )
        )


def model_from_pretrained(
    repo,
    raw_state,
    device,
    head_seed,
):
    """
    Native HARNet:
        feature_extractor.*
        classifier.*

    We load the pretrained HARNet model, discard its original
    downstream classifier, retain feature_extractor, then create
    a genuinely linear 4-class downstream head.
    """

    raw_model = create_raw_harnet(
        repo,
        pretrained=False,
    )

    result = raw_model.load_state_dict(
        raw_state,
        strict=True,
    )

    if (
        result.missing_keys
        or
        result.unexpected_keys
    ):
        raise RuntimeError(
            "Native HARNet load failed."
        )

    encoder = (
        raw_model.feature_extractor
    )

    feature_dim = (
        infer_feature_dim(
            encoder
        )
    )

    # Ensure head initialization is reproducible
    # and independent of raw architecture construction RNG.
    torch.manual_seed(
        int(head_seed)
        +
        314159
    )

    model = LinearTransferModel(
        encoder,
        feature_dim,
        n_classes=4,
    )

    return model.to(
        device
    )


def model_from_transfer_state(
    repo,
    state,
    device,
):
    raw_model = create_raw_harnet(
        repo,
        pretrained=False,
    )

    encoder = (
        raw_model.feature_extractor
    )

    feature_dim = (
        infer_feature_dim(
            encoder
        )
    )

    model = LinearTransferModel(
        encoder,
        feature_dim,
        n_classes=4,
    ).to(
        device
    )

    result = model.load_state_dict(
        state,
        strict=True,
    )

    if (
        result.missing_keys
        or
        result.unexpected_keys
    ):
        raise RuntimeError(
            "Transfer-state load failed."
        )

    return model
