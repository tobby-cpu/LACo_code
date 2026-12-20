import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(ConvMLP, self).__init__()
        self.conv1 = nn.Conv2d(input_dim, hidden_dim, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(hidden_dim, output_dim, kernel_size=1, bias=True)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        return x


class AggregationNetwork(nn.Module):
    def __init__(
            self,
            feature_dims,
            device='cuda',
            projection_dim=128,
        ):
        super().__init__()
        self.feature_dims = feature_dims    
        self.device = device
        
        self.bottleneck_layers = nn.ModuleList()
        for feature_dim in self.feature_dims:
            conv_mlp = ConvMLP(
                input_dim=feature_dim,
                hidden_dim=projection_dim // 4,
                output_dim=projection_dim
            )
            self.bottleneck_layers.append(conv_mlp)
            
        self.mixing_weights = nn.Parameter(torch.ones(len(self.feature_dims)).to(device))

    def forward(self, batch):
        p_out = None
        start = 0
        mixing_weights = F.softmax(self.mixing_weights, dim=0)
        
        for i, feature_dim in enumerate(self.feature_dims):
            bottleneck_layer = self.bottleneck_layers[i]

            end = start + feature_dim
            feats = batch[:, start:end, :, :]
            start = end

            bottlenecked_feature = bottleneck_layer(feats)
            
            bottlenecked_feature = mixing_weights[i] * bottlenecked_feature
            
            if p_out is None:
                p_out = bottlenecked_feature
            else:
                p_out += bottlenecked_feature
                
        return p_out
