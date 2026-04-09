import torch
import torch.optim as optim
from src.core.algo import (
    contrastive_loss,
    cosine_alignment_loss
)

# 导入配置
import config as cfg


class LocalClient:
    """
    多模态蒸馏训练客户端
    """
    def __init__(self, client_id, dataloader, device="cpu"):
        self.client_id = client_id
        self.dataloader = dataloader
        self.device = device

    def local_train(self, student_model, teacher_model,
                    distill_weight=None, contrast_weight=None):
        """
        本地多模态训练流程（方案 A：极简双损失）

        损失设计原则：
        - student loss：学生内部图文对齐（核心任务）
        - cosine loss：师生特征对齐（知识蒸馏，主导）

        总损失：
        total_loss = 0.5 * loss_student + 1.0 * loss_cosine
        """
        student_model.train()

        # 参数分组：ResNet 骨干、投影层、文本分支
        # 文本嵌入层已复用 CLIP 权重，可以冻结或微调
        vision_params = list(student_model.vision_encoder.parameters()) + list(student_model.vision_proj.parameters())
        # 文本 Transformer 和投影层需要训练，词嵌入可以冻结
        text_transformer_params = list(student_model.text_transformer.parameters()) + list(student_model.text_proj.parameters())

        optimizer = optim.AdamW([
            {'params': vision_params, 'lr': cfg.LEARNING_RATE},  # ResNet 用基础学习率
            {'params': text_transformer_params, 'lr': cfg.LEARNING_RATE}  # 文本 Transformer 用基础学习率
        ], lr=cfg.LEARNING_RATE)

        total_loss = 0.0
        batch_count = 0

        # 本地训练多个 epoch
        for epoch in range(cfg.LOCAL_EPOCHS):
            for batch in self.dataloader:
                images = batch['image'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)  # 6 维疾病标签（可选使用）

                optimizer.zero_grad()

                # ========== Teacher 提取特征（冻结）==========
                with torch.no_grad():
                    t_img_feat, t_txt_feat = teacher_model(images=images, text_ids=input_ids)

                # ========== Student 提取特征 ==========
                s_img_feat, s_txt_feat = student_model(images=images, text_ids=input_ids)

                # ========== 损失计算（方案 A：极简双损失） ==========
                # 1. 学生内部图文对比（核心任务）
                loss_student = contrastive_loss(s_img_feat, s_txt_feat, temperature=cfg.STUDENT_TEMPERATURE)

                # 2. 余弦特征对齐（知识蒸馏，主导）
                loss_cosine_img = cosine_alignment_loss(s_img_feat, t_img_feat)
                loss_cosine_txt = cosine_alignment_loss(s_txt_feat, t_txt_feat)
                loss_cosine = (loss_cosine_img + loss_cosine_txt) / 2

                # 3. 总损失：双损失加权
                loss = (
                    cfg.STUDENT_WEIGHT * loss_student +
                    cfg.COSINE_WEIGHT * loss_cosine
                )
                loss.backward()

                # ========== 梯度裁剪（防止爆炸） ==========
                total_norm = torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=1.0)

                # ========== 梯度检查（第一个 batch，仅 epoch 0） ==========
                if batch_count == 0 and epoch == 0:
                    print(f"\n  [Debug] 梯度检查 (epoch={epoch}, backward 之后):")
                    print(f"    loss_student: {loss_student.item():.4f} (权重 {cfg.STUDENT_WEIGHT})")
                    print(f"    loss_cosine: {loss_cosine.item():.4f} (权重 {cfg.COSINE_WEIGHT})")
                    print(f"    total loss: {loss.item():.4f}")
                    print(f"    梯度总范数：{total_norm:.4f}")
                    print(f"    batch info - image: {images.shape}, input_ids: {input_ids.shape}")

                batch_count += 1

                optimizer.step()

                total_loss += loss.item()

        avg_loss = total_loss / (max(len(self.dataloader), 1) * cfg.LOCAL_EPOCHS)
        return student_model.state_dict(), avg_loss
