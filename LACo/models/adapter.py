import torch
import torch.nn as nn


class SpatialGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.gate(x)


class ResBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()
        
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(8, channels // 2), channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(8, channels // 2), channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out += identity

        return out


class SpaceToDepthDownsample(nn.Module):
    def __init__(self):
        super().__init__()

        self.unshuffle = nn.PixelUnshuffle(downscale_factor=2)

    def forward(self, x):
        x = self.unshuffle(x)
        return x


class Adapter(nn.Module):

    def __init__(self, in_channels=4):
        super().__init__()

        self.down1 = SpaceToDepthDownsample()
        self.stage1_conv = nn.Sequential(
             nn.Conv2d(16, 16, kernel_size=7, padding=3, stride=1, bias=False),
             nn.GroupNorm(4, 16),
             nn.SiLU(inplace=True)
        )
        
        self.res1 = ResBlock(16)

        self.down2 = SpaceToDepthDownsample()
    
        self.stage2_conv = nn.Sequential(
             nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1, bias=False),
             nn.GroupNorm(8, 64),
             nn.SiLU(inplace=True)
        )
        
        self.res2 = ResBlock(64)

        self.gate = SpatialGate(64)
        self.cooratt2 = CoordAtt(inp=64)

    def forward(self, line_image):
        x = self.down1(line_image)       
        x = self.stage1_conv(x)      
        x1 = self.res1(x)       

        x2 = self.down2(x1)                
        x2 = self.stage2_conv(x2)             
        x2 = self.res2(x2)

        out = self.gate(x2)
        out = self.cooratt2(out)           
        return out


class CoordAtt(nn.Module):
    def __init__(self, inp, reduction=1):
        super().__init__()

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0, bias=False)
        
        self.norm1 = nn.GroupNorm(min(8, mip // 2) if mip >= 8 else 1, mip)
        self.act = nn.SiLU(inplace=True)
        
        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.norm1(y)
        y = self.act(y) 

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))

        out = identity * a_w * a_h
        
        return out


class FiLMInjector(nn.Module):
    def __init__(self, cnn_dim=64, sd_dim=640, hidden_expansion=2):
        super().__init__()

        hidden_dim = cnn_dim * hidden_expansion
        self.shared_network = nn.Sequential(
            nn.Linear(cnn_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, cnn_dim),
            nn.LayerNorm(cnn_dim),
            nn.SiLU(inplace=True)
        )
        
        self.f_gamma = nn.Linear(cnn_dim, sd_dim)
        self.h_beta = nn.Linear(cnn_dim, sd_dim)

    def forward(self, sd_feat, cnn_feat):
        
        shared_feat = self.shared_network(cnn_feat)
        gamma = self.f_gamma(shared_feat)  
        beta = self.h_beta(shared_feat)    
        
        out = sd_feat * (1 + gamma) + beta
        return out
