import os
# 告诉程序从国内镜像站下载 Hugging Face 模型
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 下面是你原本的代码...
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "T"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPTokenizer

print("Loading MedicalTeacher:", __file__)

class MedicalTeacher(nn.Module):
    """
    Teacher 模型：使用预训练 CLIP 提取图文双模态特征（冻结参数）
    """
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        super(MedicalTeacher, self).__init__()

        # 加载 CLIP（包含图像和文本两个编码器）
        # 不使用 safetensors（CLIP ViT-B/32 旧版本不支持）
        self.model = CLIPModel.from_pretrained(model_name)

        # 冻结参数
        for param in self.model.parameters():
            param.requires_grad = False

        self.model.eval()

        # 初始化 tokenizer（用于文本预处理）
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)

    def forward(self, images=None, text_ids=None):
        """
        输入：
          - images: [B, 3, H, W] 图像批次
          - text_ids: [B, seq_len] 文本 token ID（可选）

        返回：
          - image_feat: [B, 512] 图像特征（L2 归一化）
          - text_feat: [B, 512] 文本特征（L2 归一化）
        """
        image_feat = None
        text_feat = None

        # 图像编码
        if images is not None:
            outputs = self.model.get_image_features(pixel_values=images)

            # 兼容不同 transformers 版本的输出格式
            if isinstance(outputs, torch.Tensor):
                image_features = outputs
            elif hasattr(outputs, "pooler_output"):
                image_features = outputs.pooler_output
            elif hasattr(outputs, "image_embeds"):
                image_features = outputs.image_embeds
            else:
                image_features = outputs[0]

            # L2 归一化
            image_feat = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

        # 文本编码
        if text_ids is not None:
            outputs = self.model.get_text_features(input_ids=text_ids)

            # 兼容不同 transformers 版本的输出格式
            if isinstance(outputs, torch.Tensor):
                text_features = outputs
            elif hasattr(outputs, "pooler_output"):
                text_features = outputs.pooler_output
            else:
                text_features = outputs[0]

            # L2 归一化
            text_feat = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

        return image_feat, text_feat
