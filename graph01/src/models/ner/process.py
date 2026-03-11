import sys
from pathlib import Path
import os
# 添加项目根目录到Python路径
sys.path.append(str(Path(__file__).parent.parent.parent.parent))
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from datasets import load_dataset
from transformers import AutoTokenizer
from configuration.config import DATA_DIR, NER_MODEL

def process():
    #1. 加载文件
    data_file = str(DATA_DIR / "ner" / "raw" / "data.json")
    print(f"加载数据文件：{data_file}")
    dataset = load_dataset("json", data_files={"json": data_file})
    print(dataset)
    dataset = dataset["json"]
    #2. 删除无用列
    dataset = dataset.remove_columns(["id", "annotator", "annotation_id", "created_at", "updated_at", "lead_time"])
    #3. 划分数据集
    dataset_dict = dataset.train_test_split(train_size=0.8)
    test_valid_split = dataset_dict["test"].train_test_split(train_size=0.5)
    dataset_dict["test"] = test_valid_split["train"]
    dataset_dict["valid"] = test_valid_split["test"]
    tokenizer = AutoTokenizer.from_pretrained(NER_MODEL)
    #4. 映射关系
    id2label = ['B', 'I', 'O']  # 数字id→文本标签
    label2id = {label: id for id, label in enumerate(id2label)}

    def map_func(example):
        tokens = list(example["text"])
        inputs = tokenizer(tokens, padding=True, truncation=True, is_split_into_words=True)
        labels = [label2id['O']] * len(tokens)

        for entry in example["label"]:
            start = entry["start"]
            end = entry["end"]
            # 实体首字符标B，后续字符标I（如“德国进口”：B I I I）
            labels[start:end] = [label2id['B']] + [label2id['I']] * (end - start - 1)

        labels = [-100] + labels + [-100]
        inputs["labels"] = labels
        return inputs

    dataset_dict = dataset_dict.map(map_func, batched=False, remove_columns=["text", 'label'])
    dataset_dict.save_to_disk(str(DATA_DIR / 'ner' / 'processed'))

if __name__ == "__main__":
    process()







