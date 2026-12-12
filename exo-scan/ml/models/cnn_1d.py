"""1D Convolutional Neural Network for phase-folded light-curve transit classification."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


class OneDCNNModel:
    """1D-CNN over [C, L] phase-folded light curve views with weighted BCE loss."""

    def __init__(
        self,
        *,
        in_channels: int = 3,
        c1: int = 16,
        c2: int = 32,
        kernel_size: int = 5,
        epochs: int = 45,
        batch_size: int = 64,
        lr: float = 0.001,
        l2_reg: float = 1e-4,
        dropout: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.in_channels = in_channels
        self.c1 = c1
        self.c2 = c2
        self.kernel_size = kernel_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.l2_reg = l2_reg
        self.dropout = dropout
        self.seed = seed
        self.backend: str = "python-cnn1d"
        self.loss_history: list[float] = []
        self._torch_model: Any = None

        rng = random.Random(seed)
        pad = kernel_size // 2
        self.pad = pad
        s1 = math.sqrt(2.0 / (in_channels * kernel_size))
        s2 = math.sqrt(2.0 / (c1 * kernel_size))
        self.w1 = [
            [[rng.gauss(0.0, s1) for _ in range(kernel_size)] for _ in range(in_channels)]
            for _ in range(c1)
        ]
        self.b1 = [0.0] * c1
        self.w2 = [
            [[rng.gauss(0.0, s2) for _ in range(kernel_size)] for _ in range(c1)]
            for _ in range(c2)
        ]
        self.b2 = [0.0] * c2
        self.w_fc = [rng.gauss(0.0, math.sqrt(1.0 / c2)) for _ in range(c2)]
        self.b_fc = 0.0

    @staticmethod
    def _build_torch_net(
        in_ch: int, c1: int, c2: int, kernel_size: int, dropout: float
    ) -> Any:
        import torch
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv1d(in_ch, c1, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(c1),
                    nn.ReLU(),
                    nn.MaxPool1d(2),
                    nn.Conv1d(c1, c2, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm1d(c2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.AdaptiveAvgPool1d(1),
                )
                self.head = nn.Linear(c2, 1)

            def forward(self, xb: torch.Tensor) -> torch.Tensor:
                h = self.net(xb).squeeze(-1)
                return self.head(h).squeeze(-1)

        return _Net()

    def fit(
        self, x_train: list[list[list[float]]], y_train: list[int]
    ) -> OneDCNNModel:
        if not x_train:
            raise ValueError("Empty light curve training set")

        n = len(x_train)
        n_pos = max(1, sum(y_train))
        n_neg = max(1, n - n_pos)
        pos_weight_ratio = n_neg / n_pos

        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset

            torch.manual_seed(self.seed)
            net = self._build_torch_net(
                self.in_channels, self.c1, self.c2, self.kernel_size, self.dropout
            )
            xt = torch.tensor(x_train, dtype=torch.float32)
            yt = torch.tensor(y_train, dtype=torch.float32)
            criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight_ratio], dtype=torch.float32)
            )
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.l2_reg)

            eff_bs = max(2, min(self.batch_size, n))
            drop_last = n > eff_bs and (n % eff_bs == 1)
            gen = torch.Generator().manual_seed(self.seed)
            loader = DataLoader(
                TensorDataset(xt, yt),
                batch_size=eff_bs,
                shuffle=True,
                drop_last=drop_last,
                generator=gen,
            )

            self.loss_history = []
            net.train()
            for _ in range(self.epochs):
                epoch_loss = 0.0
                steps = 0
                for xb, yb in loader:
                    if xb.shape[0] < 2:
                        continue
                    opt.zero_grad()
                    logits = net(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    opt.step()
                    epoch_loss += float(loss.item())
                    steps += 1
                self.loss_history.append(round(epoch_loss / max(1, steps), 5))

            net.eval()
            with torch.no_grad():
                conv1 = net.net[0]
                conv2 = net.net[4]
                self.w1 = [[[float(v) for v in ker] for ker in ch] for ch in conv1.weight.cpu().tolist()]
                self.b1 = [float(v) for v in conv1.bias.cpu().tolist()]
                self.w2 = [[[float(v) for v in ker] for ker in ch] for ch in conv2.weight.cpu().tolist()]
                self.b2 = [float(v) for v in conv2.bias.cpu().tolist()]
                self.w_fc = [float(v) for v in net.head.weight.cpu().tolist()[0]]
                self.b_fc = float(net.head.bias.cpu().tolist()[0])
            self._torch_model = net
            self.backend = "pytorch"
            return self
        except ImportError:
            pass

        w_pos = n / (2.0 * n_pos)
        w_neg = n / (2.0 * n_neg)
        k = self.kernel_size
        pad = self.pad

        m_w1 = [[[0.0] * k for _ in range(self.in_channels)] for _ in range(self.c1)]
        v_w1 = [[[0.0] * k for _ in range(self.in_channels)] for _ in range(self.c1)]
        m_b1 = [0.0] * self.c1
        v_b1 = [0.0] * self.c1
        m_w2 = [[[0.0] * k for _ in range(self.c1)] for _ in range(self.c2)]
        v_w2 = [[[0.0] * k for _ in range(self.c1)] for _ in range(self.c2)]
        m_b2 = [0.0] * self.c2
        v_b2 = [0.0] * self.c2
        m_wfc = [0.0] * self.c2
        v_wfc = [0.0] * self.c2
        m_bfc = 0.0
        v_bfc = 0.0

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.loss_history = []

        for epoch in range(1, self.epochs + 1):
            gw1 = [[[0.0] * k for _ in range(self.in_channels)] for _ in range(self.c1)]
            gb1 = [0.0] * self.c1
            gw2 = [[[0.0] * k for _ in range(self.c1)] for _ in range(self.c2)]
            gb2 = [0.0] * self.c2
            gwfc = [0.0] * self.c2
            gbfc = 0.0
            total_loss = 0.0

            for x_item, y_true in zip(x_train, y_train, strict=True):
                L = len(x_item[0])
                a1 = [[0.0] * L for _ in range(self.c1)]
                for oc in range(self.c1):
                    b_oc = self.b1[oc]
                    w_oc = self.w1[oc]
                    for t in range(L):
                        acc = b_oc
                        for ic in range(self.in_channels):
                            w_ic = w_oc[ic]
                            x_ic = x_item[ic]
                            for ki in range(k):
                                src = t + ki - pad
                                if 0 <= src < L:
                                    acc += w_ic[ki] * x_ic[src]
                        a1[oc][t] = acc if acc > 0.0 else 0.0

                Lp = L // 2
                p1 = [[0.0] * Lp for _ in range(self.c1)]
                p1_arg = [[0] * Lp for _ in range(self.c1)]
                for oc in range(self.c1):
                    for t in range(Lp):
                        v0 = a1[oc][2 * t]
                        v1 = a1[oc][2 * t + 1]
                        if v0 >= v1:
                            p1[oc][t] = v0
                            p1_arg[oc][t] = 2 * t
                        else:
                            p1[oc][t] = v1
                            p1_arg[oc][t] = 2 * t + 1

                a2 = [[0.0] * Lp for _ in range(self.c2)]
                for oc in range(self.c2):
                    b_oc = self.b2[oc]
                    w_oc = self.w2[oc]
                    for t in range(Lp):
                        acc = b_oc
                        for ic in range(self.c1):
                            w_ic = w_oc[ic]
                            p_ic = p1[ic]
                            for ki in range(k):
                                src = t + ki - pad
                                if 0 <= src < Lp:
                                    acc += w_ic[ki] * p_ic[src]
                        a2[oc][t] = acc if acc > 0.0 else 0.0

                gap = [sum(a2[oc]) / Lp for oc in range(self.c2)]
                logit = sum(self.w_fc[oc] * gap[oc] for oc in range(self.c2)) + self.b_fc
                prob = _sigmoid(logit)
                sw = w_pos if y_true == 1 else w_neg
                total_loss += -sw * (
                    y_true * math.log(max(prob, 1e-7))
                    + (1 - y_true) * math.log(max(1.0 - prob, 1e-7))
                )

                d_logit = (prob - y_true) * sw / n
                gbfc += d_logit
                for oc in range(self.c2):
                    gwfc[oc] += d_logit * gap[oc]

                d_p1 = [[0.0] * Lp for _ in range(self.c1)]
                for oc in range(self.c2):
                    d_gap_oc = (d_logit * self.w_fc[oc]) / Lp
                    w_oc = self.w2[oc]
                    for t in range(Lp):
                        if a2[oc][t] <= 0.0:
                            continue
                        gb2[oc] += d_gap_oc
                        for ic in range(self.c1):
                            w_ic = w_oc[ic]
                            p_ic = p1[ic]
                            for ki in range(k):
                                src = t + ki - pad
                                if 0 <= src < Lp:
                                    gw2[oc][ic][ki] += d_gap_oc * p_ic[src]
                                    d_p1[ic][src] += d_gap_oc * w_ic[ki]

                d_a1 = [[0.0] * L for _ in range(self.c1)]
                for oc in range(self.c1):
                    for t in range(Lp):
                        d_a1[oc][p1_arg[oc][t]] += d_p1[oc][t]

                for oc in range(self.c1):
                    for t in range(L):
                        if a1[oc][t] <= 0.0:
                            continue
                        d_z = d_a1[oc][t]
                        if d_z == 0.0:
                            continue
                        gb1[oc] += d_z
                        for ic in range(self.in_channels):
                            x_ic = x_item[ic]
                            for ki in range(k):
                                src = t + ki - pad
                                if 0 <= src < L:
                                    gw1[oc][ic][ki] += d_z * x_ic[src]

            self.loss_history.append(round(total_loss / n, 5))

            bc1 = 1.0 - beta1**epoch
            bc2 = 1.0 - beta2**epoch

            def _adam_step(
                val: float,
                g: float,
                m: float,
                v: float,
                _bc1: float = bc1,
                _bc2: float = bc2,
            ) -> tuple[float, float, float]:
                g_reg = g + self.l2_reg * val
                m_n = beta1 * m + (1.0 - beta1) * g_reg
                v_n = beta2 * v + (1.0 - beta2) * (g_reg * g_reg)
                step = self.lr * (m_n / _bc1) / (math.sqrt(v_n / _bc2) + eps)
                return val - step, m_n, v_n

            for oc in range(self.c1):
                self.b1[oc], m_b1[oc], v_b1[oc] = _adam_step(self.b1[oc], gb1[oc], m_b1[oc], v_b1[oc])
                for ic in range(self.in_channels):
                    for ki in range(k):
                        self.w1[oc][ic][ki], m_w1[oc][ic][ki], v_w1[oc][ic][ki] = _adam_step(
                            self.w1[oc][ic][ki], gw1[oc][ic][ki], m_w1[oc][ic][ki], v_w1[oc][ic][ki]
                        )

            for oc in range(self.c2):
                self.b2[oc], m_b2[oc], v_b2[oc] = _adam_step(self.b2[oc], gb2[oc], m_b2[oc], v_b2[oc])
                self.w_fc[oc], m_wfc[oc], v_wfc[oc] = _adam_step(
                    self.w_fc[oc], gwfc[oc], m_wfc[oc], v_wfc[oc]
                )
                for ic in range(self.c1):
                    for ki in range(k):
                        self.w2[oc][ic][ki], m_w2[oc][ic][ki], v_w2[oc][ic][ki] = _adam_step(
                            self.w2[oc][ic][ki], gw2[oc][ic][ki], m_w2[oc][ic][ki], v_w2[oc][ic][ki]
                        )

            self.b_fc, m_bfc, v_bfc = _adam_step(self.b_fc, gbfc, m_bfc, v_bfc)

        self.backend = "python-cnn1d-adam"
        return self

    def predict_scores(self, x: list[list[list[float]]]) -> list[float]:
        if not x:
            return []
        if self._torch_model is not None:
            import torch

            self._torch_model.eval()
            with torch.no_grad():
                logits = self._torch_model(torch.tensor(x, dtype=torch.float32))
                probs = torch.sigmoid(logits).reshape(-1).tolist()
            return [float(p) for p in probs]

        k = self.kernel_size
        pad = self.pad
        c1 = self.c1
        c2 = self.c2
        in_ch = self.in_channels
        w1 = self.w1
        b1 = self.b1
        w2 = self.w2
        b2 = self.b2
        w_fc = self.w_fc
        b_fc = self.b_fc
        scores: list[float] = []

        for x_item in x:
            L = len(x_item[0])
            a1 = [[0.0] * L for _ in range(c1)]
            for oc in range(c1):
                w_oc = w1[oc]
                b_oc = b1[oc]
                a1_oc = a1[oc]
                for t in range(L):
                    acc = b_oc
                    for ic in range(in_ch):
                        w_ic = w_oc[ic]
                        x_ic = x_item[ic]
                        for ki in range(k):
                            src = t + ki - pad
                            if 0 <= src < L:
                                acc += w_ic[ki] * x_ic[src]
                    a1_oc[t] = acc if acc > 0.0 else 0.0

            Lp = L // 2
            p1 = [
                [max(a1[oc][2 * t], a1[oc][2 * t + 1]) for t in range(Lp)]
                for oc in range(c1)
            ]

            gap = [0.0] * c2
            for oc in range(c2):
                w_oc = w2[oc]
                b_oc = b2[oc]
                acc_sum = 0.0
                for t in range(Lp):
                    acc = b_oc
                    for ic in range(c1):
                        w_ic = w_oc[ic]
                        p_ic = p1[ic]
                        for ki in range(k):
                            src = t + ki - pad
                            if 0 <= src < Lp:
                                acc += w_ic[ki] * p_ic[src]
                    if acc > 0.0:
                        acc_sum += acc
                gap[oc] = acc_sum / Lp

            logit = sum(w_fc[oc] * gap[oc] for oc in range(c2)) + b_fc
            scores.append(_sigmoid(logit))
        return scores

    def save(self, path: Path) -> None:
        native_artifact: str | None = None
        if self._torch_model is not None:
            try:
                import torch

                pt_path = path.with_suffix(".pt")
                torch.save(
                    {
                        "state_dict": self._torch_model.state_dict(),
                        "architecture": {
                            "in_channels": self.in_channels,
                            "c1": self.c1,
                            "c2": self.c2,
                            "kernel_size": self.kernel_size,
                            "dropout": self.dropout,
                        },
                    },
                    pt_path,
                )
                native_artifact = pt_path.name
            except ImportError:
                native_artifact = None

        payload = {
            "model_type": "cnn_1d",
            "backend": self.backend,
            "native_artifact": native_artifact,
            "hyperparameters": {
                "in_channels": self.in_channels,
                "c1": self.c1,
                "c2": self.c2,
                "kernel_size": self.kernel_size,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "lr": self.lr,
                "l2_reg": self.l2_reg,
                "dropout": self.dropout,
                "seed": self.seed,
            },
            "loss_history": self.loss_history,
            "weights": {
                "w1": self.w1,
                "b1": self.b1,
                "w2": self.w2,
                "b2": self.b2,
                "w_fc": self.w_fc,
                "b_fc": self.b_fc,
            },
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> OneDCNNModel:
        data = json.loads(path.read_text(encoding="utf-8"))
        hp = data.get("hyperparameters") or {}
        model = cls(
            in_channels=int(hp.get("in_channels", 3)),
            c1=int(hp.get("c1", 16)),
            c2=int(hp.get("c2", 32)),
            kernel_size=int(hp.get("kernel_size", 5)),
            epochs=int(hp.get("epochs", 45)),
            batch_size=int(hp.get("batch_size", 64)),
            lr=float(hp.get("lr", 0.001)),
            l2_reg=float(hp.get("l2_reg", 1e-4)),
            dropout=float(hp.get("dropout", 0.2)),
            seed=int(hp.get("seed", 42)),
        )
        model.backend = str(data.get("backend") or "python-cnn1d-adam")
        model.loss_history = [float(v) for v in data.get("loss_history") or []]
        weights = data.get("weights") or {}
        if weights.get("w1") is not None:
            model.w1 = [[[float(v) for v in k] for k in ic] for ic in weights["w1"]]
        if weights.get("b1") is not None:
            model.b1 = [float(v) for v in weights["b1"]]
        if weights.get("w2") is not None:
            model.w2 = [[[float(v) for v in k] for k in ic] for ic in weights["w2"]]
        if weights.get("b2") is not None:
            model.b2 = [float(v) for v in weights["b2"]]
        if weights.get("w_fc") is not None:
            model.w_fc = [float(v) for v in weights["w_fc"]]
        if weights.get("b_fc") is not None:
            model.b_fc = float(weights["b_fc"])

        native_name = data.get("native_artifact")
        if native_name:
            pt_path = path.parent / str(native_name)
            if pt_path.exists():
                try:
                    import torch

                    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
                    arch = ckpt.get("architecture") or {}
                    net = cls._build_torch_net(
                        int(arch.get("in_channels", model.in_channels)),
                        int(arch.get("c1", model.c1)),
                        int(arch.get("c2", model.c2)),
                        int(arch.get("kernel_size", model.kernel_size)),
                        float(arch.get("dropout", model.dropout)),
                    )
                    net.load_state_dict(ckpt["state_dict"])
                    net.eval()
                    model._torch_model = net
                except ImportError:
                    pass
        return model
