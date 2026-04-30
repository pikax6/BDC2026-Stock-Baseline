# 代码说明

## 环境配置

基础环境
Python 版本：3.9+（推荐 3.9.18）
PyTorch 版本：2.0.0+（支持 CUDA 11.7+/MPS/CPU）
包管理工具：uv 0.1.0+

核心依赖版本
表格

|    依赖库    | 版本    | 用途              |
| :----------: | ------- | ----------------- |
|    TA-Lib    | 0.4.0   | 技术指标特征工程  |
|    pandas    | 2.1.0+  | 数据处理          |
|    numpy     | 1.25.0+ | 数值计算          |
|   baostock   | 0.8.18  | 沪深 300 数据抓取 |
| scikit-learn | 1.3.0+  | 特征标准化        |
| tensorboard  | 2.14.0+ | 训练日志监控      |
|    torch     | 2.0.0+  | 模型训练与推理    |
|              |         |                   |

## 数据

### 数据来源

使用**沪深 300 成分股历史日线行情数据**，通过开源金融数据接口 Baostock 抓取，数据获取链接：[Baostock 官网](http://baostock.com/)。

### 数据字段

核心字段包括：`股票代码`、`日期`、`开盘`、`收盘`、`最高`、`最低`、`成交量`、`成交额`、`换手率`、`涨跌幅` 等。

### 数据使用方式

- 运行`get_stock_data.py`可自动抓取沪深 300 成分股数据并保存为`data/stock_data.csv`；
- 训练阶段：基于该数据完成特征工程、标签构建、排序样本生成；
- 推理阶段：加载最新抓取的行情数据，执行一致的预处理流程。

## 预训练模型

本项目未使用任何预训练模型，StockTransformer网络的权重均从随机初始化开始训练，无预训练权重加载逻辑。

## 算法

### 整体思路介绍

核心目标是学习 “当日应优先持有哪些股票” 的排序函数（而非单股票涨跌二分类），整体流程：

1. 输入层：提取每只股票过去 60 个交易日的量价特征 + 技术指标特征序列；
2. 特征编码层：通过 Transformer 建模单股票时序模式，结合跨股票注意力捕捉股票间交互；
3. 排序输出层：输出当日所有股票的排序分数，按分数选取前 5 只等权重持仓；
4. 损失优化：通过加权排序损失强化对高收益股票的排序能力，以验证集`final_score`作为最优模型选择依据。





### 网格结构

核心模型为`StockTransformer`，输入形状`[batch, num_stocks, seq_len, feature_dim]`，输出形状`[batch, num_stocks]`，模块组成：



| 模块名                      | 功能                                                         |
| --------------------------- | ------------------------------------------------------------ |
| PositionalEncoding          | 为时序特征添加位置编码，捕捉交易日的时序顺序                 |
| TransformerEncoder          | 多层 Transformer 编码器，提取单股票 60 个交易日的时序特征表示 |
| FeatureAttention            | 对时间维度的特征做自注意力聚合，强化关键交易日的特征权重     |
| CrossStockAttention         | 同一交易日内，基于股票特征计算注意力权重，建模股票间的关联关系 |
| ranking_layers + score_head | 多层全连接网络，将股票特征映射为排序分数                     |

### 损失函数

使用定制化的`WeightedRankingLoss`，核心公式：

```
total_loss = base_weight * listwise_loss + pairwise_weight * pairwise_loss + top5_weight * top5_pairwise_loss
```

- `listwise_loss`：列表级损失，衡量预测排序与真实收益率排序的整体差异；
- `pairwise_loss`：成对损失，优化 “高收益股票分数> 低收益股票分数” 的成对关系；
- `top5_pairwise_loss`：对真实收益率 Top-5 的股票对施加额外权重，强化高收益股票的排序优先级；
- 权重参数（`base_weight`/`pairwise_weight`/`top5_weight`）在`config.py`中可配置。

### 数据扩增

本版本暂未引入显式数据扩增策略，后续可扩展方向：

1. 时序特征增强：对量价特征注入小幅度高斯噪声，提升模型鲁棒性；
2. 时序片段裁剪：随机截取 50-60 个交易日的子序列，模拟不同长度的历史窗口；
3. 股票样本增强：对低换手率 / 低成交量股票做过采样，平衡样本分布。

### 模型集成

本版本未使用模型集成策略，后续可优化方向：

1. 多折训练：按时间切分 5 折数据，训练 5 个模型，推理时取分数均值；
2. 多模型融合：结合 StockTransformer、LightGBM 排序模型、XGBoost 排序模型的输出分数；
3. 超参数融合：不同`d_model`/`nhead`的 StockTransformer 模型加权融合。

### 算法的其他细节

特征工程：依赖 TA-Lib 计算 MACD、RSI、BOLL 等 39 个技术指标，Alpha 类特征基于量价衍生 158 个因子；

设备适配：自动按`CUDA → MPS → CPU`顺序选择计算设备，无 GPU 时可直接 CPU 运行；

多进程策略：`train.py`/`predict.py`采用`spawn`模式启动多进程，避免 Linux/macOS 交互式环境运行异常；

数据切分：按 “最后一个月数据为验证集” 切分，保留 60 个交易日的序列上下文，避免数据泄露。

## 训练流程

train.py是训练主脚本，核心步骤如下：

## 一、初始化阶段（程序入口：main 函数开头）

核心是做好训练前的环境、参数、资源准备，保证实验可复现且资源充足。

### 1. 基础配置与随机种子固定

python



运行







```
set_seed()  # 固定随机种子（numpy/torch/cuda等），保证实验可复现
train_start_time = time.time()  # 记录训练开始时间（用于超时检测）
check_gpu_memory()  # 检查GPU显存是否超限，避免OOM
```

### 2. 输出目录与配置保存

python



运行







```
output_dir = config['output_dir']
os.makedirs(output_dir,exist_ok=True)
# 保存配置文件到输出目录，方便后续复现实验
with open(os.path.join(output_dir, 'config.json'), 'w') as f:
    json.dump(config, f, indent=4, ensure_ascii=False)
```

### 3. 可视化与设备配置

python



运行







```
writer = SummaryWriter(log_dir=os.path.join(output_dir, 'log'))  # TensorBoard日志（训练过程可视化）
# 设备优先级：CUDA > MPS > CPU
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
# 清空GPU缓存，释放冗余显存
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
```

## 二、原始数据加载与训练 / 验证集划分

### 1. 加载原始数据

python



运行







```
data_file = os.path.join(data_path, 'train.csv')
full_df = pd.read_csv(data_file)  # 加载原始股票数据（含基础行情+特征）
```

### 2. 按时间划分训练 / 验证集（关键：补充序列上下文）

调用`split_train_val_by_last_month`函数，核心逻辑：

- 以数据最后 2 个月为界，**验证集目标窗口是最后 1 个月**，但为了构建长度为`sequence_length`的时序特征，验证集实际取数范围需往前补充`sequence_length-1`个交易日（保证第一个验证样本的时序窗口完整）；
- 训练集为 “验证集目标窗口之前” 的所有数据；
- 输出划分后的数据集 + 验证集起始日期（用于后续过滤验证样本）。

python



运行







```
train_df, val_df, val_start = split_train_val_by_last_month(full_df, config['sequence_length'])
```

### 3. 构建股票 ID 映射

为每个股票代码分配唯一索引（方便模型处理离散股票特征）：

python



运行







```
all_stock_ids = full_df['股票代码'].unique()
stockid2idx = {sid: idx for idx, sid in enumerate(sorted(all_stock_ids))}
num_stocks = len(stockid2idx)
```

## 三、特征工程与数据预处理

核心是通过多进程生成特征、构建标签、清洗无效样本，并做特征标准化。

### 1. 特征工程（多进程加速）

调用`preprocess_data`（训练集）/`preprocess_val_data`（验证集），底层封装`_preprocess_common`函数，核心步骤：

- 按股票代码分组，多进程调用特征工程函数（`engineer_features_39`/`engineer_features_158plus39`，对应 39 维 / 197 维特征）；

- 映射股票代码到索引，剔除映射失败的样本；

- 调用

  ```
  _build_label_and_clean
  ```

  构建标签 + 清洗数据：

  - 标签计算：`label = (open_t5 - open_t1) / open_t1`（未来 5 日开盘价相对未来 1 日开盘价的收益率）；
  - 清洗：过滤开盘价过小的样本（避免收益率极端值）、删除含 NaN 的标签样本。

  

python



运行







```
train_data, features = preprocess_data(train_df, is_train=True, stockid2idx=stockid2idx)
val_data, _ = preprocess_val_data(val_df, stockid2idx=stockid2idx)
```

### 2. 特征标准化

- 替换无穷值为 NaN，删除含 NaN 的样本；
- 用`StandardScaler`对训练集特征拟合 + 转换，验证集仅转换（避免数据泄露）；
- 保存 scaler 到输出目录（预测时复用）。

python



运行







```
scaler = StandardScaler()
# 处理无穷值和缺失值
train_data[features] = train_data[features].replace([np.inf, -np.inf], np.nan)
val_data[features] = val_data[features].replace([np.inf, -np.inf], np.nan)
train_data = train_data.dropna(subset=features)
val_data = val_data.dropna(subset=features)
# 标准化
train_data[features] = scaler.fit_transform(train_data[features])
val_data[features] = scaler.transform(val_data[features])
joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))
```

## 四、构建排序数据集（时序序列生成）

调用`create_ranking_dataset_vectorized`函数，核心是将预处理后的数据转换为**时序序列样本**（模型输入格式）：

- 输入：预处理后的数据、特征列表、序列长度`sequence_length`；

- 输出：

  - `train_sequences`：[样本数，股票数，序列长度，特征数] → 每个样本是多只股票的历史时序特征；
  - `train_targets`：[样本数，股票数] → 每只股票的真实 5 日收益率（标签）；
  - `train_relevance`：[样本数，股票数] → 股票的相关性得分（排序标签，用于损失计算）；
  - `train_stock_indices`：[样本数，股票数] → 股票的索引（对应 stockid2idx）。

  

python



运行







```
train_sequences, train_targets, train_relevance, train_stock_indices = create_ranking_dataset_vectorized(
    train_data, features, config['sequence_length'], ranking_data_path=config.get('train_ranking_data_path')
)
val_sequences, val_targets, val_relevance, val_stock_indices = create_ranking_dataset_vectorized(
    val_data, features, config['sequence_length'], 
    ranking_data_path=config.get('val_ranking_data_path'),
    min_window_end_date=val_start.strftime('%Y-%m-%d')  # 过滤验证样本，仅保留目标窗口内的
)
```

## 五、构建数据加载器（DataLoader）

### 1. 封装数据集类

`RankingDataset`继承`torch.utils.data.Dataset`，实现`__len__`和`__getitem__`，返回单样本的序列、目标、相关性得分、股票索引。

### 2. 自定义 Collate 函数（处理变长序列）

`collate_fn`核心逻辑：

- 找到批次内最大股票数量，对每个样本的序列 / 目标 / 相关性得分 / 股票索引做 padding（补 0）；
- 生成`masks`（有效位置为 1，padding 位置为 0），后续损失计算 / 评估仅关注有效位置。

### 3. 构建 DataLoader

python



运行







```
train_dataset = RankingDataset(train_sequences, train_targets, train_relevance, train_stock_indices)
val_dataset = RankingDataset(val_sequences, val_targets, val_relevance, val_stock_indices)

train_loader = DataLoader(
    train_dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn,
    num_workers=0, pin_memory=False  # 关闭多进程worker避免内存问题
)
val_loader = DataLoader(
    val_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn,
    num_workers=0, pin_memory=False
)
```

## 六、模型、损失函数、优化器配置

### 1. 模型初始化

加载`StockTransformer`模型（自定义 Transformer 架构），输入维度为特征数，移到指定设备，并打印可训练参数量：

python



运行







```
model = StockTransformer(input_dim=len(features), config=config, num_stocks=num_stocks)
model.to(device)
print(f"模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
```

### 2. 加权排序损失函数（WeightedRankingLoss）

自定义损失函数，组合**Listwise 损失**（KL 散度 + 交叉熵）和**Pairwise 损失**（成对排序损失），核心逻辑：

- 对每个批次的 Top-K 高收益股票（默认 K=5）赋予更高权重（`weight_factor`）；
- Listwise 损失：基于 softmax 的概率分布匹配，加权交叉熵；
- Pairwise 损失：计算股票对的排序损失，仅关注真实标签不同的股票对，且 Top-K 样本权重更高；
- 总损失 = Listwise 损失 + pairwise_weight × Pairwise 损失。

python



运行







```
criterion = WeightedRankingLoss(
    k=5, temperature=1.0,
    weight_factor=config['top5_weight'],  # Top-K样本权重
    pairwise_weight=config['pairwise_weight'],  # Pairwise损失权重
    base_weight=config.get('base_weight', 1.0)  # 基础权重
)
```

### 3. 优化器与学习率调度

- 优化器：AdamW（带权重衰减，避免过拟合）；
- 学习率调度：LinearLR（从初始学习率线性衰减到 0.2 倍，共`num_epochs`轮）。

python



运行







```
optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.2, total_iters=config['num_epochs'])
```

## 七、训练与验证循环（核心阶段）

按 epoch 迭代，每个 epoch 包含**训练步骤**和**验证步骤**，并做超时检测、模型保存。

### 1. 训练步骤（train_ranking_model）

核心逻辑：

- 模型设为训练模式（`model.train()`）；
- 遍历训练集批次，将数据移到设备，模型输出预测分数；
- 应用 mask 过滤 padding 位置（无效股票），仅对有效股票计算损失；
- 反向传播 + 梯度裁剪（可选）+ 优化器更新；
- 计算自定义评估指标（`calculate_ranking_metrics`），并写入 TensorBoard；
- 累加损失和评估指标，最终返回平均损失和平均指标。

### 2. 验证步骤（evaluate_ranking_model）

核心逻辑：

- 模型设为评估模式（`model.eval()`），关闭梯度计算（`torch.no_grad()`）；
- 流程与训练类似，但仅计算损失和评估指标，无反向传播；
- 评估指标写入 TensorBoard。

### 3. 关键辅助逻辑

- 学习率调度：每个 epoch 结束后更新学习率；
- 超时检测：`check_train_timeout`检测训练是否超时，超时则强制终止；
- 最佳模型保存：基于验证集`final_score`（核心评估指标）保存最优模型。

python

运行

```
best_score = -float('inf')
best_epoch = -1
for epoch in range(config['num_epochs']):
    # 训练
    train_loss, train_metrics = train_ranking_model(...)
    # 验证
    eval_loss, eval_metrics = evaluate_ranking_model(...)
    # 学习率更新
    scheduler.step()
    # 超时检测
    if check_train_timeout(train_start_time):
        print("训练超时，强制终止！")
        break
    # 保存最佳模型
    current_final_score = eval_metrics.get('final_score', 0.0)
    if current_final_score > best_score:
        best_score = current_final_score
        best_epoch = epoch + 1
        torch.save(model.state_dict(), model_save_path)
```

## 八、自定义评估指标（calculate_ranking_metrics）

核心是评估模型 “选 Top-5 高收益股票” 的能力，计算以下指标：

1. `pred_return_sum`：模型选的 Top-5 股票真实收益之和；
2. `max_return_sum`：理论最优 Top-5 股票收益之和（真实标签排序）；
3. `random_return_sum`：随机选 5 只股票的期望收益之和（5× 所有有效股票收益均值）；
4. `ratio_pred`：`pred_return_sum / max_return_sum`（模型收益相对最优收益的比例）；
5. `ratio_random`：`random_return_sum / max_return_sum`（随机收益相对最优收益的比例）；
6. `final_score`：`(pred_return_sum - random_return_sum) / (max_return_sum - random_return_sum)`（核心指标，归一化到 [0,1]，越高表示模型越接近最优）。

## 九、收尾阶段

- 关闭 TensorBoard 的 SummaryWriter；
- 保存最佳 epoch 和 final_score 到文本文件；
- 打印训练完成信息。

python

运行

```
writer.close()
with open(os.path.join(output_dir, 'final_score.txt'), 'w') as f:
    f.write(f"Best epoch: {best_epoch}\nBest final_score: {best_score:.6f}\n")
print(f"\n训练完成！最佳 epoch: {best_epoch}, 最佳 final score: {best_score:.4f}")
```

## 补充：预测功能（predict_top_stocks/save_predictions）

代码还提供了预测函数：

- `predict_top_stocks`：加载训练好的模型，输入某一天的股票数据，预测 Top-K 高收益股票；
- `save_predictions`：将预测结果保存为 CSV 文件（含排名、股票代码、预测分数）。

## 核心流程总结



```
初始化（种子/设备/配置）→ 数据加载与时间划分 → 特征工程+标签构建+清洗 → 特征标准化 → 生成时序序列样本 → 构建DataLoader → 模型/损失/优化器配置 → 多epoch训练（训练+验证+指标计算）→ 保存最佳模型 → 收尾
```

整个流程围绕 “股票排序” 核心目标，重点优化了**时序特征处理**、**多进程特征工程**、**加权排序损失**、**自定义评估指标**，保证模型能有效学习股票收益率的排序规律。

## 推理流程

| 步骤 | 函数 / 代码块      | 核心功能            | 细节说明                                                     |
| ---- | ------------------ | ------------------- | ------------------------------------------------------------ |
| 1    | 路径定义           | 配置文件路径        | 定义输入数据、模型权重、标准化器、输出结果的文件路径，依赖`config.py`中的配置项 |
| 2    | 文件校验           | 校验关键文件存在性  | 确保训练好的模型权重和标准化器文件存在，避免推理时缺失依赖   |
| 3    | 原始数据加载       | 读取并清洗基础数据  | 读取 CSV 文件，股票代码补全为 6 位（避免 0 开头丢失），日期转为 datetime 类型，确定预测基准日（数据最新日期） |
| 4    | 股票代码映射       | 构建股票→索引字典   | 将股票代码转为数字索引（适配模型的股票嵌入层），保证模型输入为数值型 |
| 5    | 特征工程（多进程） | 生成模型所需特征    | 调用`preprocess_predict_data`，按股票分组后多进程执行特征工程（加速），处理空值 / 无效值，映射股票索引 |
| 6    | 数据标准化         | 复用训练时的 scaler | 加载训练阶段拟合的标准化器，对特征列做标准化（保证推理数据分布与训练一致） |
| 7    | 构建时间序列       | 生成模型输入序列    | 调用`build_inference_sequences`，为每只股票截取固定长度的时间序列（如 60 天），仅保留序列长度符合要求的股票 |
| 8    | 设备选择           | 确定推理硬件        | 优先使用 GPU（CUDA），其次是 Mac 的 MPS，最后是 CPU，最大化推理速度 |
| 9    | 模型加载           | 初始化并加载权重    | 初始化`StockTransformer`模型，加载训练好的权重，移到指定设备并设为推理模式（关闭训练相关层） |
| 10   | 模型推理           | 无梯度预测分数      | 禁用梯度计算（节省显存 / 加速），将序列转为张量输入模型，输出每只股票的预测分数 |
| 11   | 股票排序           | 按分数降序排列      | 对预测分数降序排序，得到 “最优→次优” 的股票列表              |
| 12   | 数量校验           | 确保输出 5 只股票   | 校验有效股票数≥5，避免结果不足                               |
| 13   | 结果输出           | 生成并保存 CSV      | 取前 5 只股票，按等权重（0.2）生成结果文件，保存到指定路径   |
| 14   | 日志打印           | 输出推理关键信息    | 打印预测日期、参与排序股票数、结果文件路径，方便调试 / 监控  |







