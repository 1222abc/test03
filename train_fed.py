import os
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "T"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import copy
import warnings
import json
import threading
from datetime import datetime
warnings.filterwarnings("ignore")

# 导入配置
import config as cfg
from src.utils.preprocess import prepare_federated_data, get_tokenizer
from src.models.big_model import MedicalTeacher
from src.models.student_model import MedicalStudent
from src.federated.client import LocalClient
from src.utils.evaluate import evaluate_retrieval, compute_cka
from src.utils.visualize import plot_training_progress, plot_tsne, plot_similarity_heatmap

torch.set_num_threads(cfg.TORCH_THREADS)

# 自动选择设备（服务器 GPU）
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")


def federated_averaging(local_weights_list):
    """
    对各客户端模型参数做平均（FedAvg）
    """
    avg_weight = copy.deepcopy(local_weights_list[0])
    for key in avg_weight.keys():
        for i in range(1, len(local_weights_list)):
            avg_weight[key] += local_weights_list[i][key]
        avg_weight[key] = torch.div(avg_weight[key], len(local_weights_list))
    return avg_weight


def evaluate_global_model(student_model, teacher_model, test_loader, device):
    """
    用 Teacher 特征评估 Student 表现（多模态版本）
    使用余弦蒸馏损失进行评估（与学生模型输出 L2 归一化一致）
    """
    student_model.eval()
    teacher_model.eval()
    total_loss = 0.0
    batch_count = 0

    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)

            # Teacher 提取双模态特征
            t_img_feat, t_txt_feat = teacher_model(images=images, text_ids=input_ids)

            # Student 提取双模态特征
            s_img_feat, s_txt_feat = student_model(images=images, text_ids=input_ids)

            # 计算余弦蒸馏损失（特征已 L2 归一化）
            # 损失 = 1 - cos_similarity，值越小越好
            cos_sim_img = (s_img_feat * t_img_feat).sum(dim=-1).mean()
            cos_sim_txt = (s_txt_feat * t_txt_feat).sum(dim=-1).mean()
            loss_img = 1 - cos_sim_img
            loss_txt = 1 - cos_sim_txt
            loss = (loss_img + loss_txt) / 2
            total_loss += loss.item()
            batch_count += 1

    avg_test_loss = total_loss / max(batch_count, 1)
    student_model.train()
    return avg_test_loss


def save_checkpoint(student_model, round_num, metrics, filepath):
    """
    保存训练 checkpoint
    """
    checkpoint = {
        'round': round_num,
        'model_state_dict': student_model.state_dict(),
        'metrics': metrics,
        'timestamp': datetime.now().isoformat()
    }
    torch.save(checkpoint, filepath)
    print(f"  Checkpoint saved to {filepath}")


def load_checkpoint(filepath, student_model):
    """
    加载训练 checkpoint
    """
    checkpoint = torch.load(filepath)
    student_model.load_state_dict(checkpoint['model_state_dict'])
    print(f"  Loaded checkpoint from {filepath} (Round {checkpoint['round']})")
    return checkpoint['metrics']


def plot_losses(train_losses, test_losses):
    """
    绘制 Loss 曲线图
    """
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, 'b-o', label='Avg Train Loss', marker='o')
    plt.plot(range(1, len(test_losses) + 1), test_losses, 'r-s', label='Global Test Loss', marker='s')
    plt.xlabel('Federated Round')
    plt.ylabel('Loss')
    plt.title('Federated Multimodal Distillation Training Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("federated_training_loss.png", dpi=150)
    print("Loss curve saved to federated_training_loss.png")
    plt.close()


def main():
    print("=" * 60)
    print("联邦多模态知识蒸馏训练")
    print("=" * 60)
    print(cfg.get_config_summary())

    # 创建目录
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)

    # ========== 1. 数据准备 ==========
    print("\n[1/5] 加载数据...")

    # 加载 tokenizer
    tokenizer = get_tokenizer(cfg.TOKENIZER_NAME)

    # 准备联邦数据加载器
    client_loaders, val_loader, test_loader = prepare_federated_data(
        client_csvs=cfg.CLIENT_TRAIN_CSVS,
        val_csv=cfg.GLOBAL_VAL_CSV,
        test_csv=cfg.GLOBAL_TEST_CSV,
        data_root=cfg.DATA_ROOT,
        tokenizer=tokenizer,
        batch_size=cfg.BATCH_SIZE,
        num_workers=cfg.NUM_WORKERS,
        max_length=cfg.TEXT_MAX_LENGTH
    )

    # ========== 2. 初始化模型 ==========
    print("\n[2/5] 初始化模型...")
    teacher = MedicalTeacher(cfg.TEACHER_MODEL).to(DEVICE)
    global_student = MedicalStudent(cfg.FEATURE_DIM).to(DEVICE)
    print(f"  Teacher: CLIP ViT-B/32 (冻结)")
    print(f"  Student: ResNet-18 (ImageNet 预训练) + Text Transformer")

    # ========== 3. 创建客户端 ==========
    print("\n[3/5] 创建联邦客户端...")
    num_clients = len(cfg.CLIENT_TRAIN_CSVS)
    clients = [LocalClient(i, client_loaders[i], DEVICE) for i in range(num_clients)]
    for c in clients:
        print(f"  Client {c.client_id}: {len(c.dataloader)} batches")

    # ========== 4. 训练循环 ==========
    print("\n[4/5] 开始联邦训练...")
    print("-" * 60)

    history_train_loss = []
    history_test_loss = []
    metrics_history = []

    for r in range(cfg.FEDAVG_ROUNDS):
        print(f"\n>>> Round {r+1}/{cfg.FEDAVG_ROUNDS} <<<")

        local_weights = []
        round_train_losses = []

        # 各客户端本地训练（并行执行）
        def train_client(client, local_model):
            weights, train_loss = client.local_train(local_model, teacher)
            return client.client_id, weights, train_loss

        threads = []
        results = {}

        for client in clients:
            local_model = copy.deepcopy(global_student)
            t = threading.Thread(
                target=lambda c=client, m=local_model: results.update(
                    {c.client_id: train_client(c, m)}
                )
            )
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # 按客户端 ID 排序收集结果
        for client_id in sorted(results.keys()):
            _, weights, train_loss = results[client_id]
            local_weights.append(weights)
            round_train_losses.append(train_loss)
            print(f"  Client {client_id}: Loss = {train_loss:.6f}")

        # 平均训练 Loss
        avg_round_train_loss = sum(round_train_losses) / len(round_train_losses)
        history_train_loss.append(avg_round_train_loss)

        # FedAvg 聚合
        global_weights = federated_averaging(local_weights)
        global_student.load_state_dict(global_weights)

        # 测试评估
        test_loss = evaluate_global_model(global_student, teacher, test_loader, DEVICE)
        history_test_loss.append(test_loss)

        # 每轮评估检索指标（可选，耗时）- 每 3 轮评估一次
        if cfg.EVAL_EVERY_ROUND and (r + 1) % 3 == 0:
            print("  Evaluating retrieval metrics...")
            retrieval_metrics = evaluate_retrieval(global_student, teacher, test_loader, DEVICE)
            round_metrics = {
                'round': r + 1,
                'train_loss': avg_round_train_loss,
                'test_loss': test_loss,
                'r1_i2t': retrieval_metrics['i2t']['R@1'],
                'r5_i2t': retrieval_metrics['i2t']['R@5'],
                'r10_i2t': retrieval_metrics['i2t']['R@10'],
                'r1_t2i': retrieval_metrics['t2i']['R@1'],
                'cka_img': retrieval_metrics['cka_img'],
                'cka_txt': retrieval_metrics['cka_txt'],
            }
        else:
            round_metrics = {
                'round': r + 1,
                'train_loss': avg_round_train_loss,
                'test_loss': test_loss,
            }

        metrics_history.append(round_metrics)

        # 打印摘要
        print(f"  [Summary] Train Loss: {avg_round_train_loss:.6f} | Test Loss: {test_loss:.6f}")

        # 定期保存 checkpoint
        if (r + 1) % cfg.SAVE_CHECKPOINT_EVERY == 0:
            ckpt_path = f"{cfg.CHECKPOINT_DIR}/checkpoint_round_{r+1}.pth"
            save_checkpoint(global_student, r + 1, round_metrics, ckpt_path)

        # 保存指标记录
        with open(f"{cfg.CHECKPOINT_DIR}/metrics_history.json", 'w') as f:
            json.dump(metrics_history, f, indent=2)

    # ========== 5. 最终评估和可视化 ==========
    print("\n[5/5] 最终评估和可视化...")
    print("-" * 60)

    # 最终检索评估
    print("\n最终检索性能评估:")
    final_metrics = evaluate_retrieval(global_student, teacher, test_loader, DEVICE)

    # 保存最终模型
    torch.save(global_student.state_dict(), "federated_medical_student.pth")
    print("\n最终模型已保存到 federated_medical_student.pth")

    # 保存最终 checkpoint
    save_checkpoint(global_student, cfg.FEDAVG_ROUNDS, final_metrics,
                    f"{cfg.CHECKPOINT_DIR}/checkpoint_final.pth")

    # 绘制 Loss 曲线
    if cfg.PLOT_LOSS_CURVE:
        plot_losses(history_train_loss, history_test_loss)

    # 绘制训练进度图
    plot_training_progress(metrics_history, save_path="training_progress.png")

    # t-SNE 可视化
    if cfg.PLOT_TSNE:
        print("\n生成 t-SNE 可视化...")
        # 提取特征用于可视化
        global_student.eval()
        teacher.eval()
        all_img_student, all_txt_student, all_img_teacher, all_txt_teacher, all_labels = [], [], [], [], []
        with torch.no_grad():
            for batch in test_loader:
                images = batch['image'].to(DEVICE)
                input_ids = batch['input_ids'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)  # 6 维疾病标签
                s_img, s_txt = global_student(images=images, text_ids=input_ids)
                t_img, t_txt = teacher(images=images, text_ids=input_ids)
                all_img_student.append(s_img)
                all_txt_student.append(s_txt)
                all_img_teacher.append(t_img)
                all_txt_teacher.append(t_txt)
                all_labels.append(labels[:, 0])  # 用第一个疾病作为类别标签
        img_feats = torch.cat(all_img_student, dim=0)
        txt_feats = torch.cat(all_txt_student, dim=0)
        t_img_feats = torch.cat(all_img_teacher, dim=0)
        t_txt_feats = torch.cat(all_txt_teacher, dim=0)
        labels = torch.cat(all_labels, dim=0)
        # 归一化用于可视化
        img_feats = img_feats / (img_feats.norm(p=2, dim=-1, keepdim=True) + 1e-8)
        txt_feats = txt_feats / (txt_feats.norm(p=2, dim=-1, keepdim=True) + 1e-8)
        t_img_feats = t_img_feats / (t_img_feats.norm(p=2, dim=-1, keepdim=True) + 1e-8)
        t_txt_feats = t_txt_feats / (t_txt_feats.norm(p=2, dim=-1, keepdim=True) + 1e-8)
        plot_tsne(img_feats[:500], txt_feats[:500], labels=labels[:500],
                  teacher_img_feats=t_img_feats[:500], teacher_txt_feats=t_txt_feats[:500],
                  save_path="tsne_features.png")

    # 相似度热力图
    if cfg.PLOT_HEATMAP:
        print("\n生成相似度热力图...")
        plot_similarity_heatmap(img_feats[:20], txt_feats[:20], save_path="similarity_heatmap.png")

    # ========== 完成 ==========
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)

    # 打印最终指标摘要
    print("\n最终性能指标:")
    print(f"  测试集 Loss: {history_test_loss[-1]:.6f}")
    print(f"  检索 R@1 (I→T): {final_metrics['i2t']['R@1']:.4f}")
    print(f"  检索 R@5 (I→T): {final_metrics['i2t']['R@5']:.4f}")
    print(f"  检索 R@10 (I→T): {final_metrics['i2t']['R@10']:.4f}")
    print(f"  图像 CKA: {final_metrics['cka_img']:.4f}")
    print(f"  文本 CKA: {final_metrics['cka_txt']:.4f}")


if __name__ == "__main__":
    main()
