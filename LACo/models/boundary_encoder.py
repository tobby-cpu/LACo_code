import torch.nn as nn


class BoundaryCompositionEncoder(nn.Module):
    def __init__(self, in_dim=4, out_dim=64):
        super().__init__()

        hidden_dim = 64
        
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),   
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim)       
        )

    def forward(self, v_comp, line_ft):

        embed = self.mlp(v_comp)
        fused_ft = line_ft + embed
        
        return fused_ft
