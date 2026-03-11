# 1. 导入所需库
import evaluate  # 加载评估指标的库
from datasets import load_from_disk  # 加载本地保存的Dataset对象
from transformers import (AutoModelForTokenClassification,  # 用于Token分类的BERT模型
                          Trainer, TrainingArguments,       # 训练器和训练参数
                          EvalPrediction, DataCollatorForTokenClassification,  # 评估对象和数据整理器
                          AutoTokenizer)  # 分词器
from configuration import config
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 2. 定义标签映射关系：从配置文件加载，和预处理保持一致
id2label = {id: label for id, label in enumerate(config.LABELS)}  # id→标签
label2id = {label: id for id, label in enumerate(config.LABELS)}  # 标签→id

# 3. 加载预训练模型：bert-base-chinese适配Token分类任务（NER是Token级别的分类）
model = AutoModelForTokenClassification.from_pretrained(
    config.NER_MODEL,  # 预训练模型名
    num_labels=len(id2label),  # 分类数：3（B/I/O）
    id2label=id2label,  # id→标签，方便模型输出解读
    label2id=label2id   # 标签→id，方便模型输入处理
)

# 4. 加载处理后的数据集：从processed目录加载，无需重复预处理
train_dataset = load_from_disk(config.DATA_DIR / 'ner' / 'processed' / 'train')  # 训练集
valid_dataset = load_from_disk(config.DATA_DIR / 'ner' / 'processed' / 'valid')  # 验证集

# 5. 加载NER任务的专用评估指标：seqeval（计算精确率、召回率、F1-score，NER的标准指标）
seqeval = evaluate.load('seqeval')

# 6. 定义评价函数：计算模型在验证集/测试集上的指标，Trainer会自动调用
def compute_metrics(prediction: EvalPrediction) -> dict:
    # 6.1 获取模型预测的logits（原始输出）和真实标签
    logits = prediction.predictions  # shape: [batch_size, seq_len, num_labels]
    preds = logits.argmax(axis=-1)   # 取logits最大值为预测标签（多分类任务通用）
    labels = prediction.label_ids    # 真实标签，shape: [batch_size, seq_len]

    # 6.2 将数字id转为文本标签（seqeval指标需要文本标签），并过滤-100的标签
    true_predictions = [
        [id2label[p] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(preds, labels)
    ]
    true_labels = [
        [id2label[l] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(preds, labels)
    ]

    # 6.3 计算seqeval指标：返回precision（精确率）、recall（召回率）、f1（F1值）等
    results = seqeval.compute(predictions=true_predictions, references=true_labels)
    return results

# 7. 初始化分词器和数据整理器
tokenizer = AutoTokenizer.from_pretrained(config.NER_MODEL)  # 和预处理的分词器一致
# 数据整理器：批量处理数据，自动padding（补0）到同一长度，返回PyTorch张量（pt）
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer, padding=True, return_tensors='pt')

# 8. 定义训练参数：所有训练相关的配置，核心参数逐一注释
training_args = TrainingArguments(
    output_dir=str(config.CHECKPOINT_DIR / 'ner'),  # 模型检查点保存目录
    logging_dir=str(config.LOG_DIR / 'ner'),        # 训练日志保存目录
    per_device_train_batch_size=2,                  # 每个设备的训练批次大小（0基础设2，避免显存不足）
    logging_steps=20,                               # 每训练20步打印一次日志
    num_train_epochs=10,                            # 训练轮数：整个数据集训练10次
    save_steps=20,                                  # 每训练20步保存一次模型检查点
    save_total_limit=3,                             # 最多保存3个检查点，避免占满磁盘
    eval_strategy='steps',                          # 评估策略：按步数评估
    eval_steps=20,                                  # 每训练20步在验证集评估一次
    load_best_model_at_end=True,                    # 训练结束后加载最优模型（按eval_overall_f1）
    metric_for_best_model='eval_overall_f1',        # ✅ 修正：使用正确的指标名称
    greater_is_better=True                          # 指标越大越好（F1值越高，模型效果越好）
)

# 9. 初始化Trainer：HuggingFace的通用训练器，封装了训练/评估/保存的所有逻辑
trainer = Trainer(
    model=model,                # 待训练的模型
    args=training_args,         # 训练参数
    data_collator=data_collator,# 数据整理器
    train_dataset=train_dataset,# 训练集
    eval_dataset=valid_dataset, # 验证集
    compute_metrics=compute_metrics  # 评价函数
)

# 10. 开始训练模型：执行Trainer的train()方法，自动训练+评估
trainer.train()

# 11. 保存最优模型：将训练结束后的最优模型保存到checkpoint/ner/best_model
trainer.save_model(config.CHECKPOINT_DIR / 'ner' / 'best_model')