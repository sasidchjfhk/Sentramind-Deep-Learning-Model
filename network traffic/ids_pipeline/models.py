from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class TabularBackbone(nn.Module):
    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        layers = []
        prev_dim = in_dim
        for h in cfg.tabular.hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(cfg.tabular.dropout))
            prev_dim = h
        self.net = nn.Sequential(*layers) if layers else nn.Identity()
        self.out_dim = prev_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SequenceBackbone(nn.Module):
    def __init__(self, input_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        s_cfg = cfg.sequence
        rnn_cls = nn.GRU if s_cfg.rnn_type.lower() == "gru" else nn.LSTM
        self.rnn = rnn_cls(
            input_dim,
            s_cfg.rnn_hidden_dim,
            num_layers=s_cfg.num_layers,
            batch_first=True,
            bidirectional=s_cfg.bidirectional,
        )
        self.use_attention = s_cfg.attention
        hidden_dim = s_cfg.rnn_hidden_dim * (2 if s_cfg.bidirectional else 1)
        if self.use_attention:
            self.attn = nn.Linear(hidden_dim, 1)
        self.out_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(x)
        if self.use_attention:
            scores = self.attn(output)
            weights = F.softmax(scores, dim=1)
            context = (weights * output).sum(dim=1)
            return context
        return output[:, -1, :]


class CNNBackbone(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        c_cfg = cfg.cnn
        vocab_size = 256
        self.embedding = nn.Embedding(vocab_size, c_cfg.embedding_dim)

        convs = []
        for k in c_cfg.kernel_sizes:
            convs.append(
                nn.Conv1d(
                    in_channels=c_cfg.embedding_dim,
                    out_channels=c_cfg.num_filters,
                    kernel_size=k,
                    padding=k // 2,
                )
            )
        self.convs = nn.ModuleList(convs)
        self.out_dim = c_cfg.num_filters * len(c_cfg.kernel_sizes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x).transpose(1, 2)
        feats = []
        for conv in self.convs:
            h = F.relu(conv(emb))
            h = F.max_pool1d(h, kernel_size=h.size(2)).squeeze(2)
            feats.append(h)
        return torch.cat(feats, dim=1)


class IDSModel(nn.Module):
    def __init__(
        self,
        tabular_dim: int,
        model_cfg: ModelConfig,
        sequence_input_dim: Optional[int] = None,
        payload_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = model_cfg

        self.tabular_branch: Optional[TabularBackbone]
        self.sequence_branch: Optional[SequenceBackbone]
        self.cnn_branch: Optional[CNNBackbone]

        branches_dim = 0

        if model_cfg.tabular.enabled and tabular_dim > 0:
            self.tabular_branch = TabularBackbone(tabular_dim, model_cfg)
            branches_dim += self.tabular_branch.out_dim
        else:
            self.tabular_branch = None

        if model_cfg.sequence.enabled and sequence_input_dim is not None:
            self.sequence_branch = SequenceBackbone(sequence_input_dim, model_cfg)
            branches_dim += self.sequence_branch.out_dim
        else:
            self.sequence_branch = None

        if model_cfg.cnn.enabled and payload_enabled:
            self.cnn_branch = CNNBackbone(model_cfg)
            branches_dim += self.cnn_branch.out_dim
        else:
            self.cnn_branch = None

        if branches_dim == 0:
            raise ValueError("At least one model branch must be enabled.")

        heads: Dict[str, nn.Module] = {}
        if model_cfg.use_binary_head:
            heads["binary"] = nn.Linear(branches_dim, 1)
        if model_cfg.use_multiclass_head:
            heads["multiclass"] = nn.Linear(branches_dim, model_cfg.num_classes)
        if model_cfg.aux_protocol_head:
            heads["protocol"] = nn.Linear(branches_dim, model_cfg.num_classes)
        if model_cfg.aux_service_head:
            heads["service"] = nn.Linear(branches_dim, model_cfg.num_classes)
        if model_cfg.aux_anomaly_head:
            heads["anomaly"] = nn.Linear(branches_dim, 1)

        self.heads = nn.ModuleDict(heads)

    def forward(
        self,
        features: Optional[torch.Tensor] = None,
        sequence: Optional[torch.Tensor] = None,
        payload: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        branch_outputs = []

        if self.tabular_branch is not None and features is not None:
            branch_outputs.append(self.tabular_branch(features))
        if self.sequence_branch is not None and sequence is not None:
            branch_outputs.append(self.sequence_branch(sequence))
        if self.cnn_branch is not None and payload is not None:
            branch_outputs.append(self.cnn_branch(payload))

        if not branch_outputs:
            raise ValueError("No inputs provided for enabled branches.")

        z = torch.cat(branch_outputs, dim=1)

        outputs: Dict[str, torch.Tensor] = {}
        for name, head in self.heads.items():
            outputs[name] = head(z)

        return outputs
