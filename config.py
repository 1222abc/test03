"""
实验配置文件
统一管理的超参数和路径配置
"""
import os

# ============ 路径配置 ============
# MIMIC-CXR 联邦数据集配置
# 注意：image_path 是 files/p10/...，所以 DATA_ROOT 要指向 data 目录
DATA_ROOT = r"/root/project/data"  # 服务器上：拼接后为 /root/project/data/files/...
FEDERATED_DATA_DIR = r"./data/federated_data_splits"  # 联邦数据划分目录

# 客户端训练数据
CLIENT_TRAIN_CSVS = [
    os.path.join(FEDERATED_DATA_DIR, "client_1_train.csv"),
    os.path.join(FEDERATED_DATA_DIR, "client_2_train.csv"),
    os.path.join(FEDERATED_DATA_DIR, "client_3_train.csv"),
    os.path.join(FEDERATED_DATA_DIR, "client_4_train.csv"),
    os.path.join(FEDERATED_DATA_DIR, "client_5_train.csv"),
]

# 全局验证/测试集
GLOBAL_VAL_CSV = os.path.join(FEDERATED_DATA_DIR, "global_val.csv")
GLOBAL_TEST_CSV = os.path.join(FEDERATED_DATA_DIR, "global_test.csv")

# 旧配置（保留用于兼容）
# IMAGE_PATH = r"./images_normalized"
# PROJ_CSV = r"./data/X-rays/indiana_projections.csv"
# REPO_CSV = r"./data/X-rays/indiana_reports.csv"

# ============ 设备配置 ============
DEVICE = "cuda"  # 服务器 GPU
TORCH_THREADS = 8  # 服务器增加线程数

# ============ Tokenizer 配置 ============
# 使用 CLIP tokenizer（与教师模型对齐）
TOKENIZER_NAME = "openai/clip-vit-base-patch32"
TEXT_MAX_LENGTH = 77  # CLIP 文本编码器默认最大长度

# ============ 联邦学习配置 ============
# 客户端数量由 CSV 文件数量自动决定
DIRICHLET_ALPHA = 0.1  # Dirichlet 分布参数，控制数据异构程度
FEDAVG_ROUNDS = 20          # 联邦聚合轮数（已优化，从 30 降到 20）

# ============ 数据加载配置 ============
BATCH_SIZE = 64  # Batch 越大负样本越多，InfoNCE 效果越好
NUM_WORKERS = 4  # Windows 上设为 4 以启用多进程数据加载
TEST_RATIO = 0.2  # 测试集比例（已预先划分好 CSV，此配置保留）

# ============ 模型配置 ============
FEATURE_DIM = 512  # 特征维度
TEACHER_MODEL = "openai/clip-vit-base-patch32"  # 教师模型

# ============ 训练配置 ============
LEARNING_RATE = 0.00005     # 学习率（适当增加，增强梯度流动）
LOCAL_EPOCHS = 2            # 每个客户端本地训练 epoch 数（增加学习机会）
GRADIENT_MASK_RATIO = 0.0   # 梯度掩码比例（关闭）

# InfoNCE 温度参数
TEMPERATURE = 0.07          # 模态内/模态间对比损失温度（与 CLIP 对齐）
STUDENT_TEMPERATURE = 0.07  # 学生内部对比损失温度

# 损失权重（方案 A：极简双损失）
STUDENT_WEIGHT = 1.0        # 学生内部图文对比（核心任务，增强）
CONTRAST_WEIGHT = 0.0       # 跨模态对比（已剔除）
INTRA_WEIGHT = 0.0          # 模态内对齐（已剔除）
INTER_WEIGHT = 0.0          # 模态间对齐（已剔除）
COSINE_WEIGHT = 0.3         # 余弦特征对齐（降低，避免特征塌缩）
MSE_WEIGHT = 0.0            # MSE 特征对齐（已废弃，改用余弦对齐）

# ============ 评估配置 ============
EVAL_EVERY_ROUND = False  # 是否每轮都评估（关闭，节省时间）
SAVE_CHECKPOINT_EVERY = 5  # 每多少轮保存一次 checkpoint
CHECKPOINT_DIR = "./checkpoints"  # checkpoint 保存目录

# ============ 可视化配置 ============
PLOT_LOSS_CURVE = True  # 绘制 Loss 曲线
PLOT_TSNE = True  # 绘制 t-SNE 图
PLOT_HEATMAP = True  # 绘制相似度热力图
RETRIEVAL_TOP_K = 5  # 检索结果展示数量

# ============ 实验记录 ============
EXPERIMENT_NAME = "fed_multimodal_distill"
LOG_DIR = "./logs"

# ============ W&B 配置 (可选) ============
USE_WANDB = False  # 是否启用 W&B 跟踪
WANDB_PROJECT = "federated-multimodal"
WANDB_RUN_NAME = None  # 自动生成

# ============ 旧配置（已废弃，保留兼容） ============
# DISTILL_WEIGHT = 0.95  # 已废弃，改用 INTRA_WEIGHT:INTER_WEIGHT:STUDENT_WEIGHT = 1:1:1
# CONTRAST_WEIGHT = 0.05  # 已废弃

# ============ 辅助函数 ============
def get_config_summary():
    """返回配置摘要"""
    import torch
    num_clients = len(CLIENT_TRAIN_CSVS)
    return f"""
实验配置摘要 (方案 A：极简双损失):
  设备：{DEVICE} ({'GPU' if DEVICE == 'cuda' else 'CPU'})
  GPU: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' and torch.cuda.is_available() else 'N/A'}
  客户端数：{num_clients}
  联邦轮数：{FEDAVG_ROUNDS}
  Batch Size: {BATCH_SIZE}
  学习率：{LEARNING_RATE}
  本地 epoch 数：{LOCAL_EPOCHS}

  损失权重 (双损失):
    - student:  {STUDENT_WEIGHT} (学生内部图文对比)
    - cosine:   {COSINE_WEIGHT} (师生特征对齐，主导)
    - contrast: {CONTRAST_WEIGHT} (已剔除)
    - intra:    {INTRA_WEIGHT} (已剔除)
    - inter:    {INTER_WEIGHT} (已剔除)

  温度参数:
    - InfoNCE:  {TEMPERATURE}
    - Student:  {STUDENT_TEMPERATURE}

  🎯 优化目标：R@1↑ CKA↑ (极简双损失，教师强引导)
"""
