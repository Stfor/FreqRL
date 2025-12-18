import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from typing import Callable, Dict, List, Optional, Tuple, Type, Union
from torch.distributions import Normal, Categorical, MultivariateNormal
from torch.utils.tensorboard import SummaryWriter
import gymnasium as gym
from gymnasium import spaces
import sys
from StateFeatureExtractor import StateFeatureExtractor

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU()  # 简化设计
        )

    def forward(self, x):
        return x + self.net(x)
# orthogonal init
def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)

class Actor(nn.Module):
    def __init__(self, feature_dim, action_dim, use_orthogonal_init=True):
        super().__init__()

        self.input_norm = nn.LayerNorm(feature_dim)
        # 策略网络 - 使用提取的特征
        self.fc1 = nn.Linear(feature_dim, 128)
        self.fc2 = nn.Linear(128, 64)

        #通道选择头
        self.channel_head = nn.Linear(64, 3)  # 3个通道的选择概率
        # 频带预测头
        self.band_mean_head = nn.Linear(64 + 3, action_dim) # 输出频带的均值
        # 频带方差作为独立可学习参数
        self.band_log_std = nn.Parameter(torch.zeros(action_dim))
        # 噪声预测头
        self.noise_mean_head = nn.Linear(64 + 3 + 1, action_dim) # 输出噪声的均值
        # 噪声方差作为独立可学习参数
        self.noise_log_std = nn.Parameter(torch.zeros(action_dim))

        if use_orthogonal_init:
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.channel_head)
            orthogonal_init(self.band_mean_head, gain=0.01)
            orthogonal_init(self.noise_mean_head, gain=0.01)


    def forward(self, features, deterministic=False):
        batch_size = features.shape[0]
        x = self.input_norm(features)
        x = torch.tanh(self.fc1(features))
        x = torch.tanh(self.fc2(x))
        # 通道
        channel_logits = self.channel_head(x)
        channel_probs = F.softmax(channel_logits, dim=-1)
        channel_dist = Categorical(probs=channel_probs)
        if deterministic:
            channel = torch.argmax(channel_probs, dim=-1)
        else:
            channel = channel_dist.sample()
        channel_onehot = F.one_hot(channel, num_classes=channel_probs.shape[-1]).float()
        # 频带
        band_input = torch.cat([x, channel_onehot], dim=-1)
        band_mu = self.band_mean_head(band_input).squeeze(-1)
        band_std = torch.exp(torch.clamp(self.band_log_std, min=-3, max=1)).expand(batch_size,)
        band_dist = Normal(band_mu, band_std)
        if deterministic:
            band = band_mu
        else:
            band = band_dist.rsample()
        # 噪声
        noise_input = torch.cat([x, channel_onehot, band.unsqueeze(-1)], dim=-1)
        noise_mu = self.noise_mean_head(noise_input).squeeze(-1)
        noise_std = torch.exp(torch.clamp(self.noise_log_std, min=-3, max=1)).expand(batch_size,)
        noise_dist = Normal(noise_mu, noise_std)
        if deterministic:
            noise = noise_mu
        else:
            noise = noise_dist.rsample()
        #对最终的动作进行处理拼接
        channel = channel.float() - 1
        channel = channel.unsqueeze(1)  # (batch,1)
        band = band.unsqueeze(1)  # (batch,1)
        noise = noise.unsqueeze(1)
        actions = torch.cat([channel, band, noise], dim=-1)
        return actions, channel_dist, band_dist, noise_dist


# 修改后的Critic网络 - 使用特征提取器提供的特征，添加层归一化
class Critic(nn.Module):
    def __init__(self, feature_dim, use_orthogonal_init=True):
        super().__init__()
        # 价值网络 - 使用提取的特征
        self.fc1 = nn.Linear(feature_dim, 128)
        self.ln1 = nn.LayerNorm(128)

        self.fc2 = nn.Linear(128, 64)
        self.ln2 = nn.LayerNorm(64)

        self.fc3 = nn.Linear(64, 1)

        if use_orthogonal_init:
            orthogonal_init(self.fc1)
            orthogonal_init(self.fc2)
            orthogonal_init(self.fc3)

    def forward(self, features):
        x = self.fc1(features)
        x = self.ln1(x)
        x = torch.tanh(x)

        x = self.fc2(x)
        x = self.ln2(x)
        x = torch.tanh(x)
        value = self.fc3(x)
        return value



class FrequencyPolicyNetwork(ActorCriticPolicy):
    """自定义策略网络，集成Actor和Critic"""
    def __init__(
            self,
            observation_space: gym.spaces.Space,
            action_space: gym.spaces.Space,
            lr_schedule: Callable[[float], float],
            *args,
            **kwargs
    ):
        # 删除可能的冲突参数
        if 'features_extractor_class' in kwargs:
            del kwargs['features_extractor_class']
        if 'net_arch' in kwargs:
            del kwargs['net_arch']

        # 保存自定义配置
        self.custom_config = kwargs.pop('custom_config', {})
        # 显式指定父类参数
        super(FrequencyPolicyNetwork, self).__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            features_extractor_class=StateFeatureExtractor,  # 直接指定自定义特征提取器
            features_extractor_kwargs={"config": self.custom_config},
            net_arch=[],  # 禁用默认网络
            *args,
            **kwargs  # 其他参数仍需传递
        )


    def predict_values(self, obs: torch.Tensor) -> torch.Tensor:
        """
        重写predict_values方法，使用自定义的critic网络计算状态值

        Args:
            obs: 观察数据，形状为(batch_size, obs_dim)

        Returns:
            torch.Tensor: 状态值，形状为(batch_size, 1)
        """
        # 提取特征
        features = self.extract_features(obs)

        # 使用自定义critic网络计算状态值
        values = self.critic_net(features)

        return values

    def _build_mlp_extractor(self) -> None:
        """
        创建自定义的Actor和Critic网络
        这个方法会在父类ActorCriticPolicy的__init__方法中被调用
        """
        # 获取特征维度
        feature_dim = self.custom_config.get('feature_dim', 192)
        # 注意：Actor使用action_dim=1，但我们最终会重组为3维动作
        action_dim = 1  # 实际是2 (噪声和频带)
        # 创建自定义的Actor和Critic网络
        self.actor_net = Actor(feature_dim, action_dim)
        self.critic_net = Critic(feature_dim)

        # 创建一个空的MlpExtractor以符合SB3的接口
        class CustomExtractor(nn.Module):
            def __init__(self):
                super().__init__()
                # 这些属性需要被设置以满足SB3的接口要求
                self.latent_dim_pi = 0
                self.latent_dim_vf = 0

            def forward(self, features):
                # 这个方法实际上不会被调用，因为我们重写了forward方法
                return torch.zeros(1), torch.zeros(1)
            def forward_actor(self, features):
                return torch.zeros(1)
            def forward_critic(self, features):
                return torch.zeros(1)
        self.mlp_extractor = CustomExtractor()

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        features = self.extract_features(obs)
        actions, channel_dist, band_dist, noise_dist = self.actor_net(features, deterministic=deterministic)
        # 拆分动作
        channel = actions[:, 0]
        band = actions[:, 1]
        noise = actions[:, 2]
        # 计算log_prob
        log_prob = channel_dist.log_prob((channel + 1).long()) + \
                   band_dist.log_prob(band.squeeze(-1) if band.dim() > 1 else band) + \
                   noise_dist.log_prob(noise.squeeze(-1) if noise.dim() > 1 else noise)
        # 计算状态值
        values = self.critic_net(features)
        return actions, values, log_prob

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        features = self.extract_features(obs)
        # 只要分布，不采样
        _, channel_dist, band_dist, noise_dist = self.actor_net(features, deterministic=True)
        # 拆分动作
        channel = actions[:, 0]
        band = actions[:, 1]
        noise = actions[:, 2]
        # 计算log_prob
        log_prob = channel_dist.log_prob((channel + 1).long()) \
                   + band_dist.log_prob(band.squeeze(-1) if band.dim() > 1 else band) \
                   + noise_dist.log_prob(noise.squeeze(-1) if noise.dim() > 1 else noise)
        # 计算熵
        entropy = channel_dist.entropy() + band_dist.entropy() + noise_dist.entropy()
        # 计算状态值
        values = self.critic_net(features)
        return values, log_prob, entropy
