"""Siamese Graph Attention Network for multi-typed DDI prediction.

Twin GAT encoders with *shared weights* embed Drug A and Drug B from their 2D
molecular graphs; the two embeddings are fused and an MLP head predicts which of
the 86 interaction types occurs. No drug-identity embeddings and no DDI-network
connectivity are used anywhere, which is what makes the model applicable to a
compound with zero recorded interactions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool

from .config import Config


class GATEncoder(nn.Module):
    """Molecule -> fixed-size vector.

    Args:
        node_dim (int): Atom feature width.
        edge_dim (int): Bond feature width, used only when `cfg.use_edge_attr`.
        cfg (Config): Supplies depth, width, head count, dropout and pooling.
    """

    def __init__(self, node_dim: int, edge_dim: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.use_edge = cfg.use_edge_attr
        h, heads = cfg.hidden_dim, cfg.heads

        # Atom features are projected to the working width once, so every attention
        # layer has the same input and output size and can be stacked residually.
        self.input_proj = nn.Linear(node_dim, h)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(cfg.num_layers):
            self.convs.append(
                # Per-head width is h // heads because GATConv concatenates the
                # heads, so the layer still emits h features however many are used.
                GATConv(
                    h, h // heads, heads=heads, dropout=cfg.dropout,
                    edge_dim=edge_dim if self.use_edge else None,
                    add_self_loops=True,
                )
            )
            self.norms.append(nn.BatchNorm1d(h))
        self.dropout = nn.Dropout(cfg.dropout)

    @property
    def out_dim(self) -> int:
        """Width of the molecule vector, doubled when mean and max are both pooled."""
        return self.cfg.hidden_dim * (2 if self.cfg.pooling == "mean_max" else 1)

    def forward(self, batch) -> torch.Tensor:
        """Embed a batch of molecular graphs into one vector each.

        Args:
            batch: PyG batch with `x`, `edge_index`, `edge_attr` and `batch`.

        Returns:
            torch.Tensor: Shape (num_graphs, out_dim).
        """
        x = self.input_proj(batch.x)
        edge_attr = batch.edge_attr if self.use_edge else None
        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, batch.edge_index, edge_attr=edge_attr)
            h = norm(h)
            h = F.elu(h)
            x = x + self.dropout(h)        # residual: keeps 3+ layers trainable
        if self.cfg.pooling == "mean_max":
            # Mean describes the molecule on average, max reports whether any single
            # atom carries a distinctive feature. A reactive group is one atom in
            # forty, so the mean alone would dilute exactly what drives interaction.
            return torch.cat(
                [global_mean_pool(x, batch.batch), global_max_pool(x, batch.batch)], dim=-1
            )
        return global_mean_pool(x, batch.batch)


class SiameseGAT(nn.Module):
    """Twin shared-weight encoders plus an MLP head over the fused pair.

    Args:
        node_dim (int): Atom feature width.
        edge_dim (int): Bond feature width.
        num_classes (int): Number of interaction types to score.
        cfg (Config): Supplies the encoder settings, fusion mode and head width.
    """

    def __init__(self, node_dim: int, edge_dim: int, num_classes: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        # One encoder, applied to both drugs. Shared weights mean a molecule embeds
        # the same way whichever side it appears on, and that the chemistry learned
        # from common drugs transfers to a compound seen for the first time.
        self.encoder = GATEncoder(node_dim, edge_dim, cfg)
        d = self.encoder.out_dim
        fused = 2 * d if cfg.fusion == "concat" else 4 * d

        self.head = nn.Sequential(
            nn.Linear(fused, cfg.mlp_hidden),
            nn.BatchNorm1d(cfg.mlp_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp_hidden, cfg.mlp_hidden // 2),
            nn.BatchNorm1d(cfg.mlp_hidden // 2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp_hidden // 2, num_classes),
        )

    def fuse(self, ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        """Combine the two drug vectors into one pair representation.

        Args:
            ha (torch.Tensor): Embedding of the first drug.
            hb (torch.Tensor): Embedding of the second drug.

        Returns:
            torch.Tensor: Shape (batch, 2d) under `concat`, or (batch, 4d) under
                `rich`, which adds the elementwise product and absolute difference.
        """
        if self.cfg.fusion == "concat":
            return torch.cat([ha, hb], dim=-1)
        # Product and absolute difference give the head interaction terms directly,
        # rather than leaving it to learn them from the concatenation alone.
        return torch.cat([ha, hb, ha * hb, (ha - hb).abs()], dim=-1)

    def forward(self, batch_a, batch_b) -> torch.Tensor:
        """Score a batch of drug pairs.

        Args:
            batch_a: PyG batch of first drugs.
            batch_b: PyG batch of second drugs, aligned with `batch_a`.

        Returns:
            torch.Tensor: Logits of shape (batch, num_classes); softmax is applied
                by the loss during training and explicitly at inference.
        """
        ha = self.encoder(batch_a)
        hb = self.encoder(batch_b)
        return self.head(self.fuse(ha, hb))


def build_model(node_dim: int, edge_dim: int, num_classes: int, cfg: Config) -> SiameseGAT:
    """Construct the model on the configured device and report its size.

    Args:
        node_dim (int): Atom feature width.
        edge_dim (int): Bond feature width.
        num_classes (int): Number of interaction types to score.
        cfg (Config): Run configuration, including the device.

    Returns:
        SiameseGAT: The model, already moved to `cfg.device`.
    """
    model = SiameseGAT(node_dim, edge_dim, num_classes, cfg).to(cfg.device)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  SiameseGAT: {n:,} trainable parameters")
    return model
