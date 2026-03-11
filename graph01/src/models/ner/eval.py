

import evaluate
from datasets import load_from_disk
from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification, \
    EvalPrediction, Trainer

from configuration import config

test_dataset = load_from_disk(config.DATA_DIR / 'ner' / 'processed' / 'test')

model = AutoModelForTokenClassification.from_pretrained(str(config.CHECKPOINT_DIR / 'ner' / 'best_model'))

tokenizer = AutoTokenizer.from_pretrained(str(config.NER_MODEL))
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer, padding=True,  return_tensors='pt')

seqeval = evaluate.load("seqeval")

def compute_metrics(prediction: EvalPrediction) -> dict:
    logits = prediction.predictions
    preds = logits.argmax(-1)
    labels = prediction.label_ids

    #数字id转换为标签， 过滤-100
    true_predictions = [
        [model.config.id2label[p] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(preds, labels)
        ]
    true_labels = [
        [model.config.id2label[l] for (p, l) in zip(pred, label) if l != -100]
        for pred, label in zip(preds, labels)

        ]

    return seqeval.compute(predictions=true_predictions, references=true_labels)

trainer = Trainer(
    model=model,
    data_collator=data_collator,
    tokenizer=tokenizer,
    eval_dataset=test_dataset,
    args=None,
    compute_metrics=compute_metrics,
)

metrics = trainer.evaluate()
print("metrics:", metrics)
