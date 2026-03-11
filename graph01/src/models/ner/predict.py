import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from configuration import config


class Predictor:
    def __init__(self, model, tokenizer, device):
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device

    def predict(self, inputs:str | list, batch_size = 8):
        is_str = isinstance(inputs, str)
        if is_str:
            inputs = [inputs]

        predictions = [] #存储所有预测的结果

        for i in range(0, len(inputs), batch_size):
            batch = inputs[i:i + batch_size]
            batch = [list(text) for text in batch]
            batch_inputs = self.tokenizer(batch, padding=True, truncation=True, return_tensors="pt", is_split_into_words=True)
            batch_inputs = {k: v.to(self.device) for k, v in batch_inputs.items()}
            with torch.no_grad():
                outputs = self.model(**batch_inputs)
                logits = outputs.logits
                batch_preds = torch.argmax(logits, dim=-1).tolist()

            for text, pred in zip(batch_inputs['input_ids'], batch_preds):
                pred = pred[1:1 + len(text)]
                pred = [self.model.config.id2label[i] for i in pred]
                predictions.append(pred)

        if is_str:
            predictions = predictions[0]
        return predictions

    def extract(self, inputs:str | list):
        is_str = isinstance(inputs, str)
        if is_str:
            inputs = [inputs]
        inputs = [text.replace(" ", "") for text in inputs]
        predictions = self.predict(inputs)
        all_entities = []

        for text, pred in zip(inputs, predictions):
            tokens = list(text)
            entities = self._bio_to_entities(tokens, pred)
            all_entities.append(entities)

        if is_str:
            all_entities = all_entities[0]
        return all_entities

    def _bio_to_entities(self, tokens, labels):
        entities = []
        entity = ""
        for token, label in zip(tokens, labels):
            if label == "B":
                if entity :
                    entities.append(entity)
                entity = token
            elif label == "I":
                if entity:
                    entity += token
                else:
                    continue
            else:
                if entity:
                    entities.append(entity)
                    entity = ""

        if entity:
            entities.append(entity)
        return entities

if __name__ == '__main__':
    # 7.1 加载训练好的最优模型和分词器
    model = AutoModelForTokenClassification.from_pretrained(str(config.CHECKPOINT_DIR / 'ner' / 'best_model'))
    tokenizer = AutoTokenizer.from_pretrained(str(config.CHECKPOINT_DIR / 'ner' / 'best_model'))
    # 7.2 指定运行设备：有GPU用cuda，无GPU用cpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 7.3 创建Predictor对象
    predictor = Predictor(model, tokenizer, device)
    # 7.4 测试输入：商品描述文本
    inputs = ["2018秋冬季新款韩版平底高帮鞋女休闲二棉鞋加绒运动厚底高邦鞋潮",
              "麦德龙德国进口双心多维叶黄素护眼营养软胶囊30粒x3盒眼干涩"]
    # 7.5 执行实体抽取
    result = predictor.extract(inputs)



