import json
from pathlib import Path
import torch


def load_categories(dataset):
    if dataset == 'banking':
        target_path = Path(__file__).resolve().parent.parent / "dataset" / "banking_data"/"categories.json"
        with open(target_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        target_path = Path(__file__).resolve().parent.parent / "dataset" / "clinc150" / "domains.json"
        with open(target_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

    return data


def calculate_perplexity(model, tokenizer, text, device='cuda'):
    """
    计算一段文本的困惑度 (PPL)
    """
    model.eval()  # 设为评估模式

    # 1. 编码输入
    encodings = tokenizer(text, return_tensors='pt')
    input_ids = encodings.input_ids.to(device)

    # 2. 计算 Loss
    # labels=input_ids 告诉模型我们要计算 causal language modeling loss
    # 模型内部会自动将 logits 和 labels 错开一位进行比对
    with torch.no_grad():
        outputs = model(input_ids=input_ids, labels=input_ids)
        loss = outputs.loss  # 这里的 loss 默认是平均 CrossEntropyLoss

    # 3. 计算困惑度
    # PPL = exp(CrossEntropy)
    ppl = torch.exp(loss)

    return ppl.item()