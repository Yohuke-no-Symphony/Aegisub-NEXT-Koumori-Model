"""Frozen-parent acoustic timing with a learnable long-context correction branch."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .model import TemporalBlock, TimingModel

ARCHITECTURE = "whisper-small-local-fusion-v1"
CONTEXT_FEATURES = 768
CONTEXT_FRAMES = 512


class ContextualTimingModel(nn.Module):
    def __init__(self, slots: int = 3, width: int = 64, context_width: int = 64):
        super().__init__()
        if slots < 1 or width < 1 or context_width < 1:
            raise ValueError("Contextual model dimensions must be positive.")
        self.slots = slots
        self.width = width
        self.context_width = context_width
        self.local = TimingModel(slots, width)
        self.context_norm = nn.LayerNorm(CONTEXT_FEATURES)
        self.context_projection = nn.Conv1d(CONTEXT_FEATURES, context_width, 1)
        self.context_blocks = nn.Sequential(*(TemporalBlock(context_width, 2 ** index) for index in range(4)))
        self.fusion_projection = nn.Conv1d(width + context_width, context_width, 1)
        self.fusion_blocks = nn.Sequential(*(TemporalBlock(context_width, 2 ** index) for index in range(4)))
        self.correction = nn.Conv1d(context_width, slots * 3, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.set_local_trainable(False)

    def initialize_local(self, state: dict[str, torch.Tensor]) -> None:
        self.local.load_state_dict(state, strict=True)

    def set_local_trainable(self, enabled: bool) -> None:
        self.local_trainable = enabled
        self.local.requires_grad_(enabled)
        self.local.train(self.training and enabled)

    def train(self, mode: bool = True):
        super().train(mode)
        self.local.train(mode and self.local_trainable)
        return self

    def encode(self, features: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return acoustic logits and the frozen fusion representation on the canonical core."""
        acoustic = self.local.blocks(F.relu(self.local.projection(features)))[:, :, 512:1536]
        baseline = self.local.output(acoustic)
        semantic = self.context_norm(context.transpose(1, 2)).transpose(1, 2)
        semantic = self.context_blocks(F.relu(self.context_projection(semantic)))
        semantic = torch.repeat_interleave(semantic, 2, dim=2)
        fused = F.relu(self.fusion_projection(torch.cat((acoustic, semantic), dim=1)))
        return baseline.reshape(features.shape[0], self.slots, 3, 1024), self.fusion_blocks(fused)

    def forward(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        baseline, fused = self.encode(features, context)
        correction = self.correction(fused)
        return (baseline.reshape(features.shape[0], self.slots * 3, 1024) + correction).reshape(
            features.shape[0], self.slots, 3, 1024)


class ContextualExportModel(nn.Module):
    def __init__(self, model: ContextualTimingModel):
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.model(features, context).sigmoid().permute(0, 3, 1, 2)
