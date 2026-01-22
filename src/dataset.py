import re
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from .utils import remove_punc

class NLUDataset(Dataset):
    def __init__(self, data_path, config, tokenizer, vocabs, is_train=True):
        """
        Args:
            data_path: 数据集路径 (.iob 文件)
            config: 配置字典 (来自 config.yaml)
            tokenizer: 已初始化的 BERT tokenizer
            vocabs: 包含 word2index, tag2index, intent2index 的字典
            is_train: 是否为训练模式
        """
        self.max_len = config['train']['max_length']
        self.tokenizer = tokenizer
        self.word2index = vocabs['word2index']
        self.tag2index = vocabs['tag2index']
        self.intent2index = vocabs['intent2index']

        # 1. 读取原始数据
        with open(data_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines()]

        # 2. 文本清洗与预处理
        # 提取句子部分进行 Punc 清理 (对应 notebook 中的 remove_punc 逻辑)
        cleaned_sentences = remove_punc(lines)
        
        # 3. 序列解析 (对应 notebook 中的 tokenize_dataset 逻辑)
        processed_data = []
        for i, line in enumerate(lines):
            parts = line.split("\t")
            if len(parts) < 2: continue
            
            # 分割标签和意图 (格式: BOS ... EOS \t O ... intent)
            full_tags_intent = parts[1].split(" ")
            raw_slots = full_tags_intent[1:-1] # 移除 BOS 对应的标签和最后的 intent
            intent = full_tags_intent[-1]
            
            # 对应的清洗后的句子
            sentence = cleaned_sentences[i]
            words = sentence.split(" ")
            
            processed_data.append({
                "words": words,
                "slots": raw_slots,
                "intent": intent,
                "raw_text": sentence
            })

        self.data = processed_data

        # 4. BERT Tokenization & Subtoken Masking
        # 对应 notebook 中的 get_subtoken_mask 和 batch_encode_plus
        texts = [d['raw_text'] for d in self.data]
        self.encodings = self.tokenizer.batch_encode_plus(
            texts,
            max_length=self.max_len,
            add_special_tokens=True,
            return_tensors='pt',
            padding='max_length',
            truncation=True,
            return_attention_mask=True
        )

        # 构建子词遮罩，用于 Slot Filling 的对齐
        self.subtoken_masks = self._get_subtoken_masks(texts)
        
        # 预先处理 ID 序列以加速 getitem
        self.input_ids = self.encodings['input_ids']
        self.attention_mask = self.encodings['attention_mask']
        self.token_type_ids = self.encodings['token_type_ids']
        
        self.slot_ids = []
        self.intent_ids = []
        self.x_masks = []

        for d in self.data:
            # Slot IDs 填充
            slot_id = [self.tag2index.get(s, self.tag2index['<UNK>']) for s in d['slots']]
            # 填充到固定长度
            slot_id = slot_id[:self.max_len]
            padding_len = self.max_len - len(slot_id)
            self.x_masks.append([False] * len(slot_id) + [True] * padding_len) # 对非填充部分设为 False
            slot_id += [self.tag2index['<PAD>']] * padding_len
            self.slot_ids.append(torch.LongTensor(slot_id))
            
            # Intent ID
            self.intent_ids.append(self.intent2index.get(d['intent'], self.intent2index['UNKNOWN']))

        self.intent_ids = torch.LongTensor(self.intent_ids)
        self.x_masks = torch.BoolTensor(self.x_masks)

    def _get_subtoken_masks(self, texts):
        """对应 notebook 中的 get_subtoken_mask 逻辑"""
        masks = []
        for text in texts:
            row_mask = [False] # CLS token
            words = text.split(" ")
            for word in words:
                sub_tokens = self.tokenizer.tokenize(word)
                for j, sub in enumerate(sub_tokens):
                    # 只有每个单词的第一个子词记为 True，用于对齐标签
                    row_mask.append(sub[:2] != "##")
            
            # 截断或填充
            row_mask = row_mask[:self.max_len]
            padding_len = self.max_len - len(row_mask)
            row_mask += [False] * padding_len
            masks.append(row_mask)
        return torch.tensor(masks)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "token_type_ids": self.token_type_ids[idx],
            "subtoken_mask": self.subtoken_masks[idx],
            "slot_labels": self.slot_ids[idx],
            "intent_label": self.intent_ids[idx],
            "x_mask": self.x_masks[idx]
        }

def build_vocabs(train_path):
    """根据训练集构建词汇映射表 (对应 notebook cell 6, 8)"""
    with open(train_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()]
    
    words_set = set()
    slots_set = set()
    intents_set = set()

    for line in lines:
        parts = line.split("\t")
        if len(parts) < 2: continue
        
        # 简单提取词汇
        sent_parts = parts[0].split(" ")
        # 移除 BOS/EOS
        words_set.update([w for w in sent_parts if w not in ["BOS", "EOS"]])
        
        tags_intent = parts[1].split(" ")
        slots_set.update(tags_intent[1:-1])
        intents_set.add(tags_intent[-1])

    # 构建 Index 映射
    word2index = {'<PAD>': 0, '<UNK>': 1, '<BOS>': 2, '<EOS>': 3, '<NUM>': 4}
    for i, w in enumerate(words_set):
        if w not in word2index: word2index[w] = len(word2index)

    tag2index = {'<PAD>': 0, '<UNK>': 1, '<BOS>': 2, '<EOS>': 3}
    for i, t in enumerate(slots_set):
        if t not in tag2index: tag2index[t] = len(tag2index)

    intent2index = {'UNKNOWN': 0}
    for i, it in enumerate(intents_set):
        if it not in intent2index: intent2index[it] = len(intent2index)

    return {
        "word2index": word2index,
        "tag2index": tag2index,
        "intent2index": intent2index,
        "index2tag": {v: k for k, v in tag2index.items()},
        "index2intent": {v: k for k, v in intent2index.items()}
    }

def get_dataloader(path, config, tokenizer, vocabs, shuffle=True):
    dataset = NLUDataset(path, config, tokenizer, vocabs, is_train=shuffle)
    return DataLoader(dataset, batch_size=config['train']['batch_size'], shuffle=shuffle)