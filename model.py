"""CLIP-MTL model for multimodal intent detection."""

import torch
import torch.nn as nn
from transformers import CLIPModel


class CLIPMTLModel(nn.Module):
    """
    CLIP-based multi-task model with shared encoder and six task heads.

    Task order:
    [malicious, polarization, call_to_action, sarcasm, humor, virality]
    """

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()

        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.projection = nn.Linear(1024, 512)
        self.dropout = nn.Dropout(dropout)

        self.malicious_head = nn.Linear(512, 1)
        self.polarization_head = nn.Linear(512, 1)
        self.cta_head = nn.Linear(512, 1)
        self.sarcasm_head = nn.Linear(512, 1)
        self.humor_head = nn.Linear(512, 1)
        self.virality_head = nn.Linear(512, 1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.clip(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        image_embeds = outputs.image_embeds
        text_embeds = outputs.text_embeds

        fusion = torch.cat([image_embeds, text_embeds], dim=1)
        fusion = self.projection(fusion)
        fusion = self.dropout(fusion)

        malicious = self.malicious_head(fusion)
        polarization = self.polarization_head(fusion)
        cta = self.cta_head(fusion)
        sarcasm = self.sarcasm_head(fusion)
        humor = self.humor_head(fusion)
        virality = self.virality_head(fusion)

        logits = torch.cat(
            [
                malicious,
                polarization,
                cta,
                sarcasm,
                humor,
                virality,
            ],
            dim=1,
        )

        return logits


class CLIPMTLLossFactory:
    """Factory for CLIP-MTL losses."""

    @staticmethod
    def build(pos_weight: torch.Tensor | None = None) -> nn.Module:
        """BCEWithLogitsLoss for multi-label training."""
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
