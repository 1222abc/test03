import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_retrieval_metrics(image_feats, text_feats):
    """
    图文检索指标计算（R@1, R@5, R@10）

    原理：
    - 对于每个图像，在文本库中检索最相似的文本
    - 检查正确的配对是否在前 K 个结果中

    输入：
    - image_feats: [N, 512] 图像特征（L2 归一化）
    - text_feats: [N, 512] 文本特征（L2 归一化），与图像一一配对

    返回：
    - metrics: dict，包含 R@1, R@5, R@10
    """
    n = image_feats.shape[0]

    # 计算相似度矩阵 [N, N]
    # similarity[i, j] = 图像 i 与文本 j 的余弦相似度
    similarity = image_feats @ text_feats.T

    # 对于每个图像，按相似度排序找到最相似的文本
    rankings = torch.argsort(similarity, dim=1, descending=True)

    # 真实的配对是对角线：图像 i 对应文本 i
    ground_truth = torch.arange(n, device=image_feats.device)

    # 检查正确匹配是否在前 K 个
    correct_1 = (rankings[:, :1] == ground_truth.unsqueeze(1))
    correct_5 = (rankings[:, :5] == ground_truth.unsqueeze(1))
    correct_10 = (rankings[:, :10] == ground_truth.unsqueeze(1))

    r1 = correct_1.float().mean().item()
    r5 = correct_5.any(dim=1).float().mean().item()
    r10 = correct_10.any(dim=1).float().mean().item()

    return {
        'R@1': r1,
        'R@5': r5,
        'R@10': r10
    }


def compute_text_to_image_metrics(image_feats, text_feats):
    """
    文本到图像检索指标（Text→Image）

    原理：
    - 对于每个文本，在图像库中检索最相似的图像
    - 检查正确的配对是否在前 K 个结果中

    返回：
    - metrics: dict，包含 R@1, R@5, R@10
    """
    n = image_feats.shape[0]

    # 计算相似度矩阵 [N, N]
    similarity = text_feats @ image_feats.T

    # 对于每个文本，按相似度排序找到最相似的图像
    rankings = torch.argsort(similarity, dim=1, descending=True)

    # 真实的配对是对角线：文本 i 对应图像 i
    ground_truth = torch.arange(n, device=image_feats.device)

    # 检查正确匹配是否在前 K 个
    correct_1 = (rankings[:, :1] == ground_truth.unsqueeze(1))
    correct_5 = (rankings[:, :5] == ground_truth.unsqueeze(1))
    correct_10 = (rankings[:, :10] == ground_truth.unsqueeze(1))

    r1 = correct_1.float().mean().item()
    r5 = correct_5.any(dim=1).float().mean().item()
    r10 = correct_10.any(dim=1).float().mean().item()

    return {
        'R@1': r1,
        'R@5': r5,
        'R@10': r10
    }


def compute_cka(features_a, features_b):
    """
    计算 Centered Kernel Alignment (CKA) 相似度

    用于衡量两个特征空间的相似度，值越接近 1 表示越相似

    输入：
    - features_a: [N, D] 特征矩阵 A
    - features_b: [N, D] 特征矩阵 B

    返回：
    - cka: float, CKA 相似度 (0~1)
    """
    # 中心化（移除均值）
    a = features_a - features_a.mean(dim=0, keepdim=True)
    b = features_b - features_b.mean(dim=0, keepdim=True)

    # 计算协方差矩阵的 Frobenius 范数
    # CKA = ||K^T L||_F / (||K||_F * ||L||_F)
    # 其中 K = a^T a, L = b^T b 是 Gram 矩阵

    # 方法 1: 使用 Gram 矩阵 (标准 CKA)
    K = a @ a.T  # [N, N]
    L = b @ b.T  # [N, N]

    numerator = torch.sum(K * L)
    denominator = torch.sqrt(torch.sum(K * K) * torch.sum(L * L))

    if denominator < 1e-10:
        # 如果分母太小，尝试方法 2：投影加权 CKA
        print(f"  [CKA] Gram 矩阵分母太小，使用替代公式")
        # 使用协方差迹公式
        cov = a.T @ b  # [D, D]
        return (torch.trace(cov) / (torch.norm(a, 'fro') * torch.norm(b, 'fro'))).item()

    cka = numerator / denominator

    return cka.item()


def compute_classification_metrics(logits, labels):
    """
    分类任务指标

    输入：
    - logits: [N, C] 模型输出的 logits
    - labels: [N] 真实标签

    返回：
    - metrics: dict，包含 accuracy, f1_macro, auc
    """
    probs = torch.softmax(logits, dim=-1)
    preds = torch.argmax(logits, dim=-1)

    preds_np = preds.cpu().numpy()
    labels_np = labels.cpu().numpy()
    probs_np = probs.cpu().numpy()

    metrics = {
        'accuracy': accuracy_score(labels_np, preds_np),
        'f1_macro': f1_score(labels_np, preds_np, average='macro', zero_division=0),
    }

    # AUC（二分类）
    if probs_np.shape[1] == 2:
        try:
            metrics['auc'] = roc_auc_score(labels_np, probs_np[:, 1])
        except ValueError:
            metrics['auc'] = 0.5
    else:
        # 多分类
        try:
            metrics['auc'] = roc_auc_score(labels_np, probs_np, multi_class='ovr', average='macro')
        except ValueError:
            metrics['auc'] = 0.5

    return metrics


def evaluate_retrieval(student_model, teacher_model, test_loader, device):
    """
    在测试集上评估检索性能

    流程：
    1. 提取所有测试样本的图像和文本特征
    2. 计算检索指标（Image→Text 和 Text→Image）
    3. 计算学生与教师的 CKA 相似度

    返回：
    - results: dict，包含所有指标
    """
    student_model.eval()
    teacher_model.eval()

    all_img_feats_student = []
    all_txt_feats_student = []
    all_img_feats_teacher = []
    all_txt_feats_teacher = []

    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)

            # Student 特征
            s_img, s_txt = student_model(images=images, text_ids=input_ids)
            all_img_feats_student.append(s_img)
            all_txt_feats_student.append(s_txt)

            # Teacher 特征
            t_img, t_txt = teacher_model(images=images, text_ids=input_ids)
            all_img_feats_teacher.append(t_img)
            all_txt_feats_teacher.append(t_txt)

    # 拼接所有特征
    img_student = torch.cat(all_img_feats_student, dim=0)
    txt_student = torch.cat(all_txt_feats_student, dim=0)
    img_teacher = torch.cat(all_img_feats_teacher, dim=0)
    txt_teacher = torch.cat(all_txt_feats_teacher, dim=0)

    print(f"测试集样本数：{img_student.shape[0]}")
    print(f"特征统计 - Student Img: mean={img_student.mean():.4f}, std={img_student.std():.4f}, norm_mean={img_student.norm(p=2, dim=-1).mean():.4f}")
    print(f"特征统计 - Teacher Img: mean={img_teacher.mean():.4f}, std={img_teacher.std():.4f}, norm_mean={img_teacher.norm(p=2, dim=-1).mean():.4f}")

    # 计算检索指标
    print("\n检索指标 (Image→Text):")
    i2t_metrics = compute_retrieval_metrics(img_student, txt_student)
    print(f"  R@1: {i2t_metrics['R@1']:.4f}")
    print(f"  R@5: {i2t_metrics['R@5']:.4f}")
    print(f"  R@10: {i2t_metrics['R@10']:.4f}")

    print("\n检索指标 (Text→Image):")
    t2i_metrics = compute_text_to_image_metrics(img_student, txt_student)
    print(f"  R@1: {t2i_metrics['R@1']:.4f}")
    print(f"  R@5: {t2i_metrics['R@5']:.4f}")
    print(f"  R@10: {t2i_metrics['R@10']:.4f}")

    # 计算 CKA 相似度（学生 vs 教师）
    print("\n特征相似度 (CKA):")
    img_cka = compute_cka(img_student, img_teacher)
    txt_cka = compute_cka(txt_student, txt_teacher)
    print(f"  图像 CKA: {img_cka:.4f}")
    print(f"  文本 CKA: {txt_cka:.4f}")

    results = {
        'i2t': i2t_metrics,
        't2i': t2i_metrics,
        'cka_img': img_cka,
        'cka_txt': txt_cka,
    }

    student_model.train()
    return results
