import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU()  # 简化设计
        )

    def forward(self, x):
        return x + self.net(x)


class ZigzagMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        # 确保维度为整数
        hidden_dim1 = max(8, in_dim // 2)  # 至少保留8维
        hidden_dim2 = max(8, hidden_dim1 // 2)

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim1),
            nn.LayerNorm(hidden_dim1),
            nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            # nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(hidden_dim2, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )
    def forward(self, x):
        B, C, num_blocks, in_dim = x.shape
        x = x.view(-1, in_dim)
        out = self.mlp(x)
        out = out.view(B, C, num_blocks, -1)
        return out

class BlockTransformer(nn.Module):
    def __init__(self, feat_dim, num_blocks, num_layers=2, num_heads=4):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, num_blocks, feat_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=feat_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    def forward(self, x):
        B, C, num_blocks, feat_dim = x.shape
        x_reshape = x.view(B * C, num_blocks, feat_dim)
        x_reshape = x_reshape + self.pos_embed
        out = self.transformer(x_reshape)
        out = out.view(B, C, num_blocks, feat_dim)
        return out


class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, num_blocks, feat_dim = x.shape
        # 仅使用平均池化
        avg_out = x.mean(dim=(2, 3))  # [B, C]

        # 通过全连接层
        avg_out = self.fc(avg_out)  # [B, C]

        # 应用sigmoid激活
        out = self.sigmoid(avg_out)  # [B, C]

        # 应用注意力权重
        return x * out.view(B, C, 1, 1)


class DCTEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.block_size = config['block_size']
        self.zigzag_length = self.block_size * self.block_size
        self.num_channels = config.get('channels', 3)
        self.num_blocks = config['num_blocks']
        self.mlp_out_dim = config.get('mlp_out_dim', 32)
        self.dct_feature_dim = config.get('dct_feature_dim', 192)
        self.trans_layers = config.get('trans_layers', 2) #Transformer Encoder 的层数 层数越多，模型可以捕捉更深层次的分块间依赖和复杂关系，但也会增加计算量和参数量
        self.trans_heads = config.get('trans_heads', 4)# 多头自注意力（Multi-Head Attention）中的“头数” 头多表达能力强计算量也高 一般4 8 16
        self.se_reduction = config.get('se_reduction', 1)

        self.zigzag_mlp = ZigzagMLP(self.zigzag_length, self.mlp_out_dim)
        self.block_transformer = BlockTransformer(self.mlp_out_dim, self.num_blocks, num_layers=self.trans_layers, num_heads=self.trans_heads)
        self.channel_attention = ChannelAttention(channel=self.num_channels, reduction=self.se_reduction)

        # 4. 直接展平+MLP输出
        # 计算展平后的维度
        self.flatten_dim = self.num_channels * self.mlp_out_dim
        self.output_mlp = nn.Sequential(
            nn.Linear(self.flatten_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, self.dct_feature_dim),
            nn.LayerNorm(self.dct_feature_dim),
            nn.ReLU()
        )

    def forward(self, x):
        """
        输入: [B, C, num_blocks, zigzag_length]
        输出: [B, dct_feature_dim]
        """
        # x: [B, C*num_blocks*zigzag_length]
        B = x.size(0)
        C = self.num_channels
        zigzag_len = self.zigzag_length
        num_blocks = self.num_blocks
        x = x.view(B, C, num_blocks, zigzag_len)

        # 1. ZigzagMLP降维
        x = self.zigzag_mlp(x)  # [B, C, num_blocks, mlp_out_dim]

        # 2. 块间Transformer关系学习（先学习空间块间关系）
        # 此时特征已包含块间依赖关系
        x = self.block_transformer(x)  # [B, C, num_blocks, mlp_out_dim]

        # 3. 通道注意力校准（后校准通道重要性）
        # 基于已学习的块间关系进行通道权重计算
        x = self.channel_attention(x)  # [B, C, num_blocks, mlp_out_dim]


        # 4. 空间压缩与展平
        # 在空间维度上平均 (num_blocks维度)
        spatial_pooled = x.mean(dim=2)  # [B, C, mlp_out_dim]

        # 展平所有特征
        flattened = spatial_pooled.flatten(1)  # [B, C * mlp_out_dim]

        # 5. 输出处理
        x = self.output_mlp(flattened)  # [B, dct_feature_dim]
        return x


class ProbEncoder(nn.Module):
    """概率特征编码器"""

    def __init__(self, prob_dim, prob_feature_dim):
        super(ProbEncoder, self).__init__()

        # 简化：只使用一个全连接层处理概率特征
        self.encoder = nn.Sequential(
            nn.Linear(prob_dim, 512),
            nn.LayerNorm(512),  # 归一化在激活前
            nn.ReLU(),
            nn.Linear(512, prob_feature_dim)  # 无激活
        )

    def forward(self, x):
        return self.encoder(x)


class StateFeatureExtractor(BaseFeaturesExtractor):
    """
    自定义特征提取器，用于stable-baselines3的策略网络
    将处理来自Gym环境的Dict观测空间
    """

    def __init__(self, observation_space, config):
        features_dim = config.get('feature_dim', 256) # 融合后特征的输出维度
        super(StateFeatureExtractor, self).__init__(observation_space, features_dim)

        # 检查环境观测空间是否为Dict类型
        if not isinstance(observation_space, gym.spaces.Dict):
            raise ValueError("观测空间必须是Dict类型")

        # 提取所需维度
        self.dct_dim = observation_space['dct'].shape[0]
        self.prob_dim = observation_space['probs'].shape[0]

        # 配置参数
        self.dct_feature_dim = config.get('dct_feature_dim', 256) #DCT提取后特征的维度
        self.prob_feature_dim = config.get('prob_feature_dim', 128)#概率特征编码后的维度
        self.feature_dim = config.get('feature_dim', 256)  # 融合后特征的输出维度

        # DCT编码器
        self.dct_encoder = DCTEncoder(config)

        # 概率编码器
        self.prob_encoder = ProbEncoder(self.prob_dim, self.prob_feature_dim)

        # 特征融合层
        self.fusion = nn.Sequential(
            nn.Linear(self.dct_feature_dim + self.prob_feature_dim, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
            nn.ReLU(),

            # 残差精炼层
            ResidualBlock(self.feature_dim)  # 使用下面的残差块
        )

    def forward(self, observations):
        """
        处理来自环境的观测字典
        observations: 字典，包含'dct'和'probs'键
        """
        # 提取并处理DCT特征
        dct_data = observations['dct']
        dct_features = self.dct_encoder(dct_data)  # [B, dct_feature_dim]

        # 提取并处理概率特征
        prob_data = observations['probs']
        prob_features = self.prob_encoder(prob_data)  # [B, prob_feature_dim]

        # 融合特征
        combined = torch.cat([dct_features, prob_features], dim=1)  # [B, dct_feature_dim + prob_feature_dim]
        fused_features = self.fusion(combined)  # [B, feature_dim]
        return fused_features