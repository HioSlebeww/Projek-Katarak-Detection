"""Loop training / prediksi / embedding."""

from __future__ import annotations

import logging
import math
import random

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from ..config import DeepConfig
from .models import CataractCNN

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (augmentasi pihak ketiga memakai RNG global)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _loader(ds, cfg: DeepConfig, shuffle: bool, seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, generator=g,
                      num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
                      drop_last=shuffle and len(ds) > cfg.batch_size)


@torch.no_grad()
def predict(model: CataractCNN, ds, cfg: DeepConfig) -> np.ndarray:
    dev = next(model.parameters()).device
    model.eval()
    out = []
    for x, _ in _loader(ds, cfg, shuffle=False):
        with torch.autocast(dev.type, enabled=cfg.amp and dev.type == "cuda"):
            out.append(torch.sigmoid(model(x.to(dev, non_blocking=True)).float()).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def embed(model: CataractCNN, ds, cfg: DeepConfig) -> np.ndarray:
    dev = next(model.parameters()).device
    model.eval()
    return torch.cat([model.embed(x.to(dev)).float().cpu()
                      for x, _ in _loader(ds, cfg, shuffle=False)]).numpy()


def fit(model: CataractCNN, train_ds, stop_ds, cfg: DeepConfig, seed: int = 42) -> dict:
    """Latih dengan AdamW + warmup-cosine; early stopping pada ROC-AUC `stop_ds`.

    `stop_ds` adalah potongan dari data latih (per pasien), BUKAN split valid/test, sehingga
    split evaluasi tetap tidak pernah memengaruhi training.
    """
    dev = device()
    model.to(dev)
    set_seed(seed)
    train_dl = _loader(train_ds, cfg, shuffle=True, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = max(1, cfg.epochs * len(train_dl))
    warm = max(1, len(train_dl))

    def lr_lambda(step: int) -> float:  # warmup 1 epoch lalu cosine decay
        cosine = 0.5 * (1 + math.cos(math.pi * min(step, total) / total))
        return min(1.0, (step + 1) / warm) * cosine

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = cfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    y_stop = np.asarray(stop_ds.labels)
    best = {"auc": -1.0, "epoch": -1, "state": None}
    history, bad = [], 0
    for epoch in range(cfg.epochs):
        frozen = epoch < cfg.freeze_epochs
        for p in model.backbone.parameters():
            p.requires_grad = not frozen
        model.train()
        running, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, enabled=use_amp):
                loss = loss_fn(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item() * len(y)
            n += len(y)
        prob = predict(model, stop_ds, cfg)
        auc = roc_auc_score(y_stop, prob) if len(np.unique(y_stop)) == 2 else float("nan")
        loss_stop = float(np.mean(-(y_stop * np.log(prob + 1e-7)
                                    + (1 - y_stop) * np.log(1 - prob + 1e-7))))
        score = auc - 1e-3 * loss_stop  # tie-break: AUC sering jenuh di 1,0 -> pakai loss
        history.append({"epoch": epoch + 1, "train_loss": running / max(n, 1),
                        "stop_auc": auc, "stop_loss": loss_stop})
        logger.info("epoch %d  train_loss=%.4f  stop_auc=%.4f  stop_loss=%.4f",
                    epoch + 1, running / max(n, 1), auc, loss_stop)
        if score > best["auc"] + 1e-6:
            best = {"auc": score, "epoch": epoch + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            bad = 0
        elif not frozen:
            bad += 1
            if bad >= cfg.patience:
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    for p in model.parameters():
        p.requires_grad = True
    return {"best_epoch": best["epoch"], "epochs_run": len(history), "history": history}
