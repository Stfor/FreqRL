import random
import torch_dct as dct
import numpy as np
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as ssim
import lpips
from tqdm import tqdm
import glob
import os
from PIL import Image

class MyBaseDataset(Dataset):
    #  Dataset for attack
    def __init__(self, x_data, y_data, transform=None):
        if transform != None:
            self.x_data = torch.tensor(np.array(x_data))
        else:
            self.x_data = x_data
        self.y_data = y_data
        self.transform = transform

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.x_data.shape[0]

class ImageNetDataset(Dataset):
    def __init__(self, img_dir, label_path, transform=None):
        """
        初始化 ImageNet 数据集

        Args:
            img_dir: 图像目录路径
            label_path: 标签文件路径
            transform: 数据转换操作
        """
        self.img_paths = sorted(glob.glob(os.path.join(img_dir, '*.png')))
        self.labels = torch.load(label_path)
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        image = Image.open(img_path)

        if self.transform:
            image = self.transform(image)
        else:
            image = torch.tensor(np.array(image)).permute(2, 0, 1) / 255.0

        label = self.labels[idx]
        return image, label


def make_dataloader_env(model, dataset, config, rank, rms):
    """
    创建使用 DataLoader 的环境工厂函数

    Args:
        model: 目标模型
        dataset: 数据集实例
        config: 配置字典
        rank: 环境索引
        rms: 奖励标准化对象

    Returns:
        callable: 环境初始化函数
    """

    def _init():
        from Env import FrequencyAttackEnv
        # 为每个环境创建独立的 DataLoader，batch_size=1
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            num_workers=0,  # 多进程环境中建议设为0
            worker_init_fn=lambda worker_id: np.random.seed(rank + 42)  # 为每个环境设置不同的随机种子
        )
        # 创建环境实例
        env = FrequencyAttackEnv(model, dataloader, config, rms, env_id=rank)
        return env

    return _init

def seed_all(seed):
    #  Set fixed seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def normalize(train_data, config):
    #  Normalization for ImageNet
    if config["dataset"] == "ImageNet":
        if len(train_data.shape) == 4:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(config["device"])
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(config["device"])
            train_data = (train_data - mean) / std
        else:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(config["device"])
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(config["device"])
            train_data = (train_data - mean) / std
    return train_data


#  Metric
#  Function to calculate L_0 and L_2 norms.
def step_function(last_data, new_data):
    return (new_data - last_data) > 0


def L0_norm(original_img, change_img):
    norm = torch.count_nonzero(original_img - change_img).to('cpu').tolist()
    return [norm]


def L2_norm(original_img, change_img):
    norm = torch.norm((original_img - change_img), p=2).to('cpu').tolist()
    return [norm]


# --------------------------------评价指标begin-------------------------------------
# 新增LPIPS模型初始化
loss_fn_alex = lpips.LPIPS(net='alex')  # 使用AlexNet作为特征提取器


def compute_psnr(img1, img2):
    """计算PSNR指标"""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 1.0  # 图像已经归一化到[0,1]
    psnr = 20 * torch.log10(max_pixel / torch.sqrt(mse))
    return psnr.item()


def compute_ssim(img1, img2):
    """修正后的SSIM计算函数"""
    img1_np = img1.squeeze().permute(1, 2, 0).detach().cpu().numpy()  # 确保去除batch维度
    img2_np = img2.squeeze().permute(1, 2, 0).detach().cpu().numpy()
    return ssim(img1_np, img2_np, channel_axis=-1, data_range=1.0)  # 关键修改点


#
def compute_lpips(img1, img2):
    """计算LPIPS指标"""
    # 将图像归一化到[-1,1]范围
    img1_lpips = (img1 * 2) - 1  # 转换到[-1,1]
    img2_lpips = (img2 * 2) - 1
    return loss_fn_alex(img1_lpips, img2_lpips).item()


def calc_metric(ori_img, attack_img):
    """
    输入要求:
    - original: Tensor [B,C,H,W] 范围 [0,1]
    - attacked: Tensor [B,C,H,W] 范围 [0,1]
    返回当前批次的指标字典
    """
    # 转换到相同设备
    ori_img = ori_img.to(ori_img.device)
    attack_img = attack_img.to(attack_img.device)

    with torch.no_grad():
        # 计算基础指标
        delta = (ori_img - attack_img).abs()

        # L0 (变化像素数)
        l0 = (delta > 1e-3).sum(dim=[1, 2, 3]).float().mean()

        # L2 范数
        l2 = torch.norm(delta.reshape(delta.size(0), -1), p=2, dim=1).mean()  # 使用 reshape
        linf = delta.reshape(delta.size(0), -1).max(dim=1)[0].mean()  # 使用 reshape
        # PSNR
        psnr = compute_psnr(ori_img, attack_img)

        # SSIM
        ssim = compute_ssim(ori_img, attack_img)

        # # LPIPS (需要转换到[-1,1])
        # lpips_val = self.lpips(attacked * 2 - 1, original * 2 - 1).mean()

    return {
        'L0': l0.cpu().item(),
        'L2': l2.cpu().item(),
        'PSNR': psnr,
        'SSIM': ssim,
        'LINF': linf.cpu().item()
    }


# --------------------------------评价指标end-------------------------------------
import torch


def convert_labels_to_pt(txt_path, pt_path):
    """
    将txt格式的标签文件转换为.pt格式

    Args:
        txt_path: txt标签文件路径
        pt_path: 保存.pt文件的路径
    """
    # 读取txt文件
    labels = []
    with open(txt_path, 'r') as f:
        for line in f:
            # 分割每行，获取标签值
            label = int(line.strip().split()[-1])
            labels.append(label)

    # 转换为tensor
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    # 保存为.pt文件
    torch.save(labels_tensor, pt_path)
    print(f"标签已保存到: {pt_path}")
    print(f"标签数量: {len(labels)}")


def get_zigzag_coords(size: int) -> list:
    """生成Zigzag顺序的坐标列表"""
    coords = []
    x, y = 0, 0
    step = 1  # 控制移动方向：1向右上，-1向左下

    for i in range(size * 2 - 1):
        if i % 2 == 0:  # 偶数对角线，从下往上
            x = min(i, size - 1)
            y = i - x
            while x >= 0 and y < size:
                coords.append((x, y))
                x -= 1
                y += 1
        else:  # 奇数对角线，从上往下
            y = min(i, size - 1)
            x = i - y
            while y >= 0 and x < size:
                coords.append((x, y))
                x += 1
                y -= 1
    return torch.tensor(coords)


def block_dct(image, block_size=8, zigzag_coords=None):
    """
    优化版分块DCT变换并进行zigzag展开
    参数:
        image: [B, C, H, W] 输入图像
        block_size: 分块大小
        zigzag_coords: zigzag坐标列表，如果为None则自动生成
    返回:
        dct_zigzag: [B, C, (H//block_size)*(W//block_size), block_size*block_size] zigzag展开后的DCT系数
    """
    image = rgb_to_yuv_batch(image)
    B, C, H, W = image.shape
    assert H % block_size == 0 and W % block_size == 0, "图像尺寸必须是分块大小的整数倍"

    # 分块处理
    blocks = image.unfold(2, block_size, block_size).unfold(3, block_size, block_size)
    # [B, C, H//block_size, W//block_size, block_size, block_size]

    # 计算块数
    h_blocks, w_blocks = H // block_size, W // block_size
    num_blocks = h_blocks * w_blocks

    # 重塑为便于处理的形状并展平以进行DCT
    blocks_flat = blocks.contiguous().view(-1, block_size, block_size)

    # 对每个块进行DCT
    dct_blocks_flat = dct.dct_2d(blocks_flat, norm='ortho')

    # 重塑回原始形状
    dct_blocks = dct_blocks_flat.view(B, C, h_blocks, w_blocks, block_size, block_size)

    # 如果没有提供zigzag坐标，则生成
    device = image.device
    if zigzag_coords is None:
        zigzag_coords = get_zigzag_coords(block_size).to(device)

    # 提取x和y坐标，预先计算以避免在循环中重复
    x_coords = zigzag_coords[:, 0]
    y_coords = zigzag_coords[:, 1]

    # 进行zigzag展开 - 使用预先分配的张量和索引
    dct_zigzag = torch.zeros(B, C, h_blocks * w_blocks, block_size * block_size, device=device)

    # 重塑为更容易索引的形式
    dct_blocks_reshaped = dct_blocks.reshape(B, C, h_blocks * w_blocks, block_size, block_size)

    # 使用高级索引进行批量操作
    for i in range(len(x_coords)):
        dct_zigzag[:, :, :, i] = dct_blocks_reshaped[:, :, :, x_coords[i], y_coords[i]]

    return dct_zigzag


def block_idct(dct_zigzag, block_size=8, zigzag_coords=None, original_shape=None):
    """
    优化版从zigzag展开的DCT系数恢复图像
    参数:
        dct_zigzag: [B, C, num_blocks, block_size*block_size] zigzag展开的DCT系数
        block_size: 分块大小
        original_shape: 原始图像形状，如果为None则假设为正方形图像
        zigzag_coords: zigzag坐标列表，如果为None则自动生成
    返回:
        image: [B, C, H, W] 恢复的图像
    """
    B, C, num_blocks, seq_len = dct_zigzag.shape
    assert seq_len == block_size * block_size, f"序列长度应为{block_size * block_size}，但获得{seq_len}"

    # 计算原始图像尺寸和块数
    if original_shape is None:
        # 假设图像是正方形的
        h_blocks = w_blocks = int(np.sqrt(num_blocks))
        assert h_blocks * w_blocks == num_blocks, "块数量必须是完全平方数"
        H = h_blocks * block_size
        W = w_blocks * block_size
    else:
        _, _, H, W = original_shape
        h_blocks, w_blocks = H // block_size, W // block_size
        assert H % block_size == 0 and W % block_size == 0, "原始图像尺寸必须是分块大小的整数倍"

    # 如果没有提供zigzag坐标，则生成
    device = dct_zigzag.device
    if zigzag_coords is None:
        zigzag_coords = get_zigzag_coords(block_size).to(device)

    # 提取x和y坐标
    x_coords = zigzag_coords[:, 0]
    y_coords = zigzag_coords[:, 1]

    # 预分配DCT块张量
    dct_blocks = torch.zeros(B, C, num_blocks, block_size, block_size, device=device)

    # 从zigzag序列恢复为2D块 - 使用高级索引进行批量操作
    for i in range(len(x_coords)):
        dct_blocks[:, :, :, x_coords[i], y_coords[i]] = dct_zigzag[:, :, :, i]

    # 展平以进行IDCT
    dct_blocks_flat = dct_blocks.reshape(-1, block_size, block_size)

    # 对每个块进行IDCT
    blocks_flat = dct.idct_2d(dct_blocks_flat, norm='ortho')

    # 重塑为图像块
    blocks = blocks_flat.view(B, C, num_blocks, block_size, block_size)
    blocks_reshaped = blocks.view(B, C, h_blocks, w_blocks, block_size, block_size)

    # 将块重新排列为图像 - 使用一次性重排操作
    image = blocks_reshaped.permute(0, 1, 2, 4, 3, 5).reshape(B, C, H, W)
    image = yuv_to_rgb_batch(image)
    return image.clamp(0, 1)


def calculate_dct_statistics(dataloader, config):
    """
    计算DCT系数的均值和标准差

    Args:
        dataloader: 数据加载器
        config: 配置字典
        max_batches: 最大批次数量

    Returns:
        tuple: (means, stds) DCT系数的均值和标准差
    """
    device = config['device']
    block_size = config['block_size']
    # 获取zigzag坐标
    zigzag_coords = get_zigzag_coords(block_size).to(device)

    # 初始化统计量
    batch_means = []  # 存储每个批次的均值
    batch_vars = []   # 存储每个批次的方差


    # 分批处理
    for batch, _ in tqdm(dataloader, desc="计算DCT统计信息"):
        # 获取当前批次
        batch = batch.to(device)

        # 使用block_dct进行DCT变换
        dct_zigzag = block_dct(batch, block_size, zigzag_coords)  # [B, C, num_blocks, block_size*block_size]

        # 计算当前批次的均值和方差
        batch_mean = dct_zigzag.mean(dim=(0, 2))  # [C, block_size*block_size]
        batch_var = dct_zigzag.var(dim=(0, 2))    # [C, block_size*block_size]

        # 存储当前批次的统计量
        batch_means.append(batch_mean)
        batch_vars.append(batch_var)

        # 清理不需要的中间结果
        del batch, dct_zigzag
        torch.cuda.empty_cache()

    # 计算最终统计量
    means = torch.stack(batch_means).mean(dim=0).to(device)  # 对批次均值取平均
    vars = torch.stack(batch_vars).mean(dim=0)    # 对批次方差取平均
    stds = torch.sqrt(vars).to(device)                       # 计算标准差
    return means, stds


def normalize_dct(dct_zigzag, means, stds):
    """
    使用预计算的统计信息对zigzag顺序的DCT系数进行归一化

    参数:
        dct_zigzag: 输入DCT系数，形状为[B, C, num_blocks, block_size*block_size]，已经是zigzag顺序
        means: 预计算的均值，形状为(3, block_size*block_size)，按zigzag顺序排列
        stds: 预计算的标准差，形状为(3, block_size*block_size)，按zigzag顺序排列

    返回:
        normalized_dct: 归一化后的DCT系数，形状与输入相同
    """
    # 确保输入是张量
    if isinstance(dct_zigzag, np.ndarray):
        dct_zigzag = torch.from_numpy(dct_zigzag)
    if isinstance(means, np.ndarray):
        means = torch.from_numpy(means)
    if isinstance(stds, np.ndarray):
        stds = torch.from_numpy(stds)

    # 将统计量移动到正确的设备
    device = dct_zigzag.device
    means = means.to(device)
    stds = stds.to(device)

    # 扩展统计量的维度以匹配输入
    # means和stds的形状从(3, block_size*block_size)扩展到(1, 3, 1, block_size*block_size)
    means = means.view(1, 3, 1, -1)
    stds = stds.view(1, 3, 1, -1)

    # 归一化
    normalized_dct = (dct_zigzag - means) / (stds + 1e-6)  # 添加小值避免除零

    return normalized_dct

def denormalize_dct(normalized_dct, means, stds):
    """
    将归一化后的DCT系数反归一化回原始范围

    参数:
        normalized_dct: 归一化后的DCT系数，形状为[B, C, num_blocks, block_size*block_size]
        means: 预计算的均值，形状为(3, block_size*block_size)，按zigzag顺序排列
        stds: 预计算的标准差，形状为(3, block_size*block_size)，按zigzag顺序排列

    返回:
        denormalized_dct: 反归一化后的DCT系数，形状与输入相同
    """
    # 确保输入是张量
    if isinstance(normalized_dct, np.ndarray):
        normalized_dct = torch.from_numpy(normalized_dct)
    if isinstance(means, np.ndarray):
        means = torch.from_numpy(means)
    if isinstance(stds, np.ndarray):
        stds = torch.from_numpy(stds)

    # 将统计量移动到正确的设备
    device = normalized_dct.device
    means = means.to(device)
    stds = stds.to(device)

    # 扩展统计量的维度以匹配输入
    means = means.view(1, 3, 1, -1)
    stds = stds.view(1, 3, 1, -1)

    # 反归一化：x = x_norm * std + mean
    denormalized_dct = normalized_dct * (stds + 1e-6) + means

    return denormalized_dct


def rgb_to_yuv_batch(rgb_tensor):
    """
    批量将RGB图像转换为YUV图像
    参数:
        rgb_tensor: [B, C, H, W] 范围的RGB图像张量，值域[0,1]
    返回:
        yuv_tensor: [B, C, H, W] 范围的YUV图像张量
        Y通道值域[0,1], U通道值域[-0.436,0.436], V通道值域[-0.615,0.615]
    """
    # 创建转换矩阵
    transform = torch.tensor([
        [0.299, 0.587, 0.114],
        [-0.169, -0.331, 0.500],
        [0.500, -0.419, -0.081]
    ], device=rgb_tensor.device)

    # 将输入重塑为[B, 3, H*W]
    B, C, H, W = rgb_tensor.shape
    rgb_reshaped = rgb_tensor.reshape(B, C, -1)

    # 进行矩阵乘法 [B, 3, H*W]
    yuv_reshaped = torch.matmul(transform, rgb_reshaped)

    # 重塑回原始形状 [B, C, H, W]
    yuv_tensor = yuv_reshaped.reshape(B, C, H, W)

    return yuv_tensor


def yuv_to_rgb_batch(yuv_tensor):
    """
    批量将YUV图像转换为RGB图像
    参数:
        yuv_tensor: [B, C, H, W] 范围的YUV图像张量
        Y通道值域[0,1], U通道值域[-0.436,0.436], V通道值域[-0.615,0.615]
    返回:
        rgb_tensor: [B, C, H, W] 范围的RGB图像张量，值域[0,1]
    """
    # 创建转换矩阵
    transform = torch.tensor([
        [1.0, 0.0, 1.402],
        [1.0, -0.344, -0.714],
        [1.0, 1.772, 0.0]
    ], device=yuv_tensor.device)

    # 将输入重塑为[B, 3, H*W]
    B, C, H, W = yuv_tensor.shape
    yuv_reshaped = yuv_tensor.reshape(B, C, -1)

    # 进行矩阵乘法 [B, 3, H*W]
    rgb_reshaped = torch.matmul(transform, yuv_reshaped)

    # 重塑回原始形状 [B, C, H, W]
    rgb_tensor = rgb_reshaped.reshape(B, C, H, W)

    # 将RGB值裁剪到[0,1]范围
    rgb_tensor = rgb_tensor.clamp(0, 1)

    return rgb_tensor

def save_hyperparameters(config_dict, ppo_params, filename="hyperparameters.txt"):
    """
    保存实验超参数到txt文件，遇到类对象保存其类名
    """
    import json
    with open(filename, "w", encoding="utf-8") as f:
        f.write("【Config参数】\n")
        for k, v in config_dict.items():
            f.write(f"{k}: {v}\n")
        f.write("\n【PPO初始化参数】\n")
        for k, v in ppo_params.items():
            if k == "policy":
                # 保存类名
                f.write(f"{k}: {v.__name__ if hasattr(v, '__name__') else str(v)}\n")
            elif k == "policy_kwargs":
                f.write(f"{k}: {json.dumps(v, ensure_ascii=False, indent=2)}\n")
            elif callable(v) or hasattr(v, "__module__"):
                # 跳过其他不可序列化的参数
                continue
            else:
                f.write(f"{k}: {v}\n")

def zigzag_filter(data: torch.Tensor, ratio: float) -> torch.Tensor:
    """
    data: torch.Tensor, 形状为 [B, C, num_blocks, len_zigzag]
    ratio: float, 0-1之间，保留前ratio比例的内容
    返回：过滤后的tensor
    """
    assert 0 <= ratio <= 1, "ratio必须在0-1之间"
    len_zigzag = data.shape[-1]
    keep = int(len_zigzag * ratio)
    mask = torch.zeros(len_zigzag, device=data.device, dtype=data.dtype)
    mask[:keep] = 1
    mask = mask.view(1, 1, 1, len_zigzag)  # 方便广播
    return data * mask
