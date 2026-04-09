"""
核心算法模块 - 损失函数实现

基于 CreamFL 思想重构：
- 废弃简单的余弦蒸馏（导致特征塌缩）
- 改用 Batch-wise InfoNCE 对比损失
- 实现模态内 (Intra) 和模态间 (Inter) 的全局 - 局部对比正则化
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def global_local_contrastive_loss(local_feat, global_feat, temperature=0.07):
    """
    通用 Batch-wise InfoNCE 对比损失

    利用 Batch 内的其他样本作为负样本，强迫特征分散，解决特征塌缩问题。

    原理：
    - 正样本：(local[i], global[i]) → 特征靠近
    - 负样本：(local[i], global[j], i≠j) → 特征远离

    Args:
        local_feat: 本地学生特征 [B, 512] (已 L2 归一化)
        global_feat: 全局教师特征 [B, 512] (已 L2 归一化)
        temperature: 温度参数，默认 0.07（与 CLIP 对齐）

    Returns:
        loss: 标量，InfoNCE 对比损失值

    Example:
        >>> s_img = torch.randn(32, 512)  # 学生图像特征
        >>> t_img = torch.randn(32, 512)  # 教师图像特征
        >>> s_img = F.normalize(s_img, p=2, dim=-1)
        >>> t_img = F.normalize(t_img, p=2, dim=-1)
        >>> loss = global_local_contrastive_loss(s_img, t_img, temperature=0.07)
    """
    batch_size = local_feat.shape[0]

    # 计算相似度矩阵 [B, B]
    # logits[i, j] = local[i] 与 global[j] 的余弦相似度 / temperature
    logits = torch.matmul(local_feat, global_feat.T) / temperature

    # 标签：对角线是正样本（local[i] 对应 global[i]）
    labels = torch.arange(batch_size, device=local_feat.device)

    # 交叉熵损失
    return F.cross_entropy(logits, labels)


def contrastive_loss(image_feat, text_feat, temperature=0.07):
    """
    图文对比损失（InfoNCE / NT-Xent）

    用于学生模型内部的图文特征对齐。

    原理：
    - 正样本对：(图像 i, 对应文本 i) → 特征靠近
    - 负样本对：(图像 i, 文本 j, i≠j) → 特征远离

    Args:
        image_feat: [B, 512] 图像特征（L2 归一化）
        text_feat: [B, 512] 文本特征（L2 归一化）
        temperature: 温度参数，控制分布尖锐程度，默认 0.07

    Returns:
        loss: 标量，对比损失值
    """
    batch_size = image_feat.shape[0]

    # 计算相似度矩阵 [B, B]
    # logits[i, j] = 图像 i 与文本 j 的相似度
    logits = image_feat @ text_feat.T / temperature

    # 标签：对角线是正样本（图像 i 对应文本 i）
    labels = torch.arange(batch_size, device=image_feat.device)

    # 双向对比损失：Image→Text + Text→Image
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)

    loss = (loss_i2t + loss_t2i) / 2

    return loss


def feature_mse_loss(student_feat, teacher_feat):
    """
    特征 MSE 对齐损失

    直接拉近学生特征与教师特征的距离，防止 CKA 持续下降。
    作为辅助正则化项，权重不宜过大（建议 0.01-0.1）。

    Args:
        student_feat: 学生特征 [B, D]
        teacher_feat: 教师特征 [B, D]

    Returns:
        loss: MSE 损失值
    """
    return F.mse_loss(student_feat, teacher_feat)


def cosine_alignment_loss(student_feat, teacher_feat):
    """
    余弦特征对齐损失

    计算 1 - cos(student, teacher)，直接最大化学生与教师特征的余弦相似度。
    在 L2 归一化特征上，比 MSE 损失梯度更稳定。

    Args:
        student_feat: 学生特征 [B, D] (已 L2 归一化)
        teacher_feat: 教师特征 [B, D] (已 L2 归一化)

    Returns:
        loss: 余弦对齐损失值 (越小越好)

    Example:
        >>> s_feat = F.normalize(torch.randn(32, 512), p=2, dim=-1)
        >>> t_feat = F.normalize(torch.randn(32, 512), p=2, dim=-1)
        >>> loss = cosine_alignment_loss(s_feat, t_feat)
    """
    # 特征已 L2 归一化，余弦相似度 = 点积
    cos_sim = (student_feat * teacher_feat).sum(dim=-1).mean()
    return 1 - cos_sim


def apply_gradient_mask(model, mask_ratio=0.3):
    """
    梯度掩码
    将绝对值最小的 30% 梯度强制置零，防止隐私泄露并压缩通信量

    Args:
        model: 模型
        mask_ratio: 要置零的梯度比例（0.3 = 30%）
    """
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is not None:
                grad = param.grad.data
                flat_grad = grad.view(-1)

                # 确定剔除阈值
                k = int(flat_grad.numel() * mask_ratio)

                if k > 0:
                    threshold = torch.kthvalue(torch.abs(flat_grad), k).values
                    mask = torch.abs(grad) > threshold
                    grad.mul_(mask.float())


# ============ 废弃的函数（保留用于兼容） ============

def cosine_distillation_loss(student_feat, teacher_feat):
    """
    【已废弃】余弦蒸馏损失：1 - 余弦相似度

    ⚠️ 问题：缺少负样本排斥力，容易导致特征塌缩
    ⚠️ 建议：改用 global_local_contrastive_loss

    Args:
        student_feat: 学生特征 [B, D]
        teacher_feat: 教师特征 [B, D]

    Returns:
        loss: 1 - mean(cosine_similarity)
    """
    cos_sim = (student_feat * teacher_feat).sum(dim=-1).mean()
    return 1 - cos_sim


def compute_distillation_loss(student_feat, teacher_feat):
    """
    【已废弃】MSE 蒸馏损失

    ⚠️ 问题：对异常值敏感，梯度不稳定
    ⚠️ 建议：改用 global_local_contrastive_loss
    """
    return nn.MSELoss()(student_feat, teacher_feat)


def cross_modal_alignment_loss(student_img_feat, student_txt_feat,
                                teacher_img_feat, teacher_txt_feat,
                                alpha=0.5):
    """
    【已废弃】跨模态对齐损失（MSE 版本）

    ⚠️ 问题：MSE 缺少负样本排斥力
    ⚠️ 建议：改用 global_local_contrastive_loss
    """
    loss_img = nn.MSELoss()(student_img_feat, teacher_img_feat)
    loss_txt = nn.MSELoss()(student_txt_feat, teacher_txt_feat)
    return alpha * loss_img + (1 - alpha) * loss_txt


def cross_client_alignment_loss(client_feats, server_feat):
    """
    【已废弃】跨客户端特征对齐损失

    ⚠️ 问题：MSE 损失，缺少负样本
    """
    if len(client_feats) == 0:
        return torch.tensor(0.0, device=server_feat.device)

    total_loss = 0
    for c_feat in client_feats:
        total_loss += nn.MSELoss()(c_feat, server_feat)

    return total_loss / len(client_feats)
