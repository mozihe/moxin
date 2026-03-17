from torch import nn


class VisionProj(nn.Module):
    def __init__(self, ve_dim=768, lm_dim=512):
        super().__init__()
        self.ve_dim = ve_dim
        self.lm_dim = lm_dim
        self.vision_proj = nn.Sequential(
            nn.Linear(self.ve_dim, self.lm_dim),
            nn.GELU(),
            nn.Linear(self.lm_dim, self.lm_dim)
        )

    def forward(self, image_encoders):
        return self.vision_proj(image_encoders)
