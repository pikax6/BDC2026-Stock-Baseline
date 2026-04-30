import random
import numpy as np
import torch
import os

# ===================== 比赛强制要求：固定随机种子（100%复现） =====================
SEED = 2026  # 比赛专用种子
def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(SEED)

# ===================== 硬件适配（i7-13650H + 4060 8G + 16G内存） =====================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# 限制显存使用（8G显存不溢出）
TORCH_CUDNN_ALLOW_TF32 = False

# ===================== 你原有核心配置（完全保留！） =====================
sequence_length = 60
feature_num = '158+39'

# ===================== 训练约束（≤8小时 + 早停） =====================
num_epochs = 100        # 扩大轮数，靠早停终止
early_stop_patience = 10
train_time_limit_h = 8

# ===================== 预测约束（≤5分钟） =====================
predict_time_limit_m = 5

# ===================== 比赛结果格式要求 =====================
max_stocks = 5
max_weight_sum = 1.0
result_save_path = "./output/result.csv"

# ===================== 路径配置 =====================
output_dir = f'./model/{sequence_length}_{feature_num}'
data_path = './data'
model_save_path = f"{output_dir}/best_model.pth"
# 配置参数
sequence_length = 60
feature_num = '158+39'
config = {
    'sequence_length': sequence_length,   # 使用过去60个交易日的数据（排序任务可以用稍短的序列）
    'd_model': 128,          # Transformer输入维度
    'nhead': 4,             # 注意力头数量
    'num_layers': 2,        # Transformer层数
    'dim_feedforward': 512, # 前馈网络维度
    'batch_size': 1,        # 排序任务batch_size可以小一些，因为每个batch包含更多股票//原是4
    'num_epochs': 50,       # 排序任务可能需要更多epochs
    'learning_rate': 2e-5,  # 从1e-5调大，让模型学习更快
    'max_epochs': 100,      # 从50→100，给模型更多收敛时间
    'patience': 20,         # 早停耐心值，避免提前停止
    'dropout': 0.3,
    'feature_num': feature_num,
    'max_grad_norm': 5.0,

    'pairwise_weight': 1, # 配对损失权重
    'base_weight': 1.0, # 非top-k样本权重
    'top5_weight': 2.0, # top-5样本权重（应大于base_weight）

    'output_dir': f'./model/{sequence_length}_{feature_num}',
    'data_path': './data',
}