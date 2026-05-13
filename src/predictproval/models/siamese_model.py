"""Siamese MLP neural network for match outcome prediction."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

NUMERIC_FEATURE_COUNT = 25  # Features per team (split from feature vector)


class MatchDataset(Dataset):
    """Dataset for Siamese MLP: splits feature vector into team-A and team-B halves."""

    def __init__(
        self,
        team_a_features: np.ndarray,
        team_b_features: np.ndarray,
        map_embeddings: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        self.team_a = torch.tensor(team_a_features, dtype=torch.float32)
        self.team_b = torch.tensor(team_b_features, dtype=torch.float32)
        self.map_emb = torch.tensor(map_embeddings, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.team_a[idx], self.team_b[idx], self.map_emb[idx], self.labels[idx]


class SiameseEncoder(nn.Module):
    """Shared encoder that maps a team's features to a fixed-size embedding."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, embed_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, embed_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SiameseMLP(nn.Module):
    """Siamese network for match prediction.

    Architecture:
        Team A features → [Shared Encoder] → 64-dim
        Team B features → [Shared Encoder] → 64-dim
        Concatenate + Map embedding → MLP Head → P(team A wins)
    """

    def __init__(
        self,
        team_feature_dim: int,
        num_maps: int = 15,
        map_embed_dim: int = 4,
        encoder_hidden: int = 128,
        encoder_embed: int = 64,
    ) -> None:
        super().__init__()

        self.map_embedding = nn.Embedding(num_maps, map_embed_dim)

        self.encoder = SiameseEncoder(
            input_dim=team_feature_dim,
            hidden_dim=encoder_hidden,
            embed_dim=encoder_embed,
        )

        head_input = encoder_embed * 2 + map_embed_dim
        self.head = nn.Sequential(
            nn.Linear(head_input, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        team_a: torch.Tensor,
        team_b: torch.Tensor,
        map_idx: torch.Tensor,
    ) -> torch.Tensor:
        emb_a = self.encoder(team_a)
        emb_b = self.encoder(team_b)
        map_emb = self.map_embedding(map_idx)
        combined = torch.cat([emb_a, emb_b, map_emb], dim=-1)
        return self.head(combined).squeeze(-1)


def train_siamese(
    train_dataset: MatchDataset,
    val_dataset: MatchDataset | None = None,
    team_feature_dim: int = 13,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    device: str = "cpu",
) -> SiameseMLP:
    """Train the Siamese MLP model."""
    model = SiameseMLP(team_feature_dim=team_feature_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCELoss()

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = None
    if val_dataset:
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for team_a, team_b, map_idx, labels in train_loader:
            team_a, team_b, map_idx, labels = (
                team_a.to(device), team_b.to(device), map_idx.to(device), labels.to(device)
            )

            optimizer.zero_grad()
            preds = model(team_a, team_b, map_idx)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for team_a, team_b, map_idx, labels in val_loader:
                    team_a, team_b, map_idx, labels = (
                        team_a.to(device), team_b.to(device), map_idx.to(device), labels.to(device)
                    )
                    preds = model(team_a, team_b, map_idx)
                    val_loss += criterion(preds, labels).item()

            val_loss /= len(val_loader)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            if epoch % 10 == 0:
                logger.info(
                    "Epoch %d: train_loss=%.4f val_loss=%.4f (best=%.4f)",
                    epoch, train_loss, val_loss, best_val_loss,
                )

            if patience_counter >= patience:
                logger.info("Early stopping at epoch %d", epoch)
                break
        else:
            if epoch % 10 == 0:
                logger.info("Epoch %d: train_loss=%.4f", epoch, train_loss)

    if best_state:
        model.load_state_dict(best_state)

    return model


def save_siamese(model: SiameseMLP, path: str | Path) -> None:
    torch.save(model.state_dict(), str(path))
    logger.info("Siamese model saved to %s", path)


def load_siamese(path: str | Path, team_feature_dim: int = 13) -> SiameseMLP:
    model = SiameseMLP(team_feature_dim=team_feature_dim)
    model.load_state_dict(torch.load(str(path), weights_only=True))
    model.eval()
    return model
