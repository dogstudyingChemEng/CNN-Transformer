import torch
import re
import math
from seqeval.metrics import f1_score as entity_f1
from seqeval.metrics import classification_report

def remove_punc(mlist):
    # 处理正则和空格清理逻辑
    mlist = [re.sub(" +", " ", t.split("\t")[0][4:-4]) for t in mlist]
    temp_tokens = []
    for row in mlist:
        tokens = row.split(" ")
        newtokens = [re.sub(r"[.,'\"\\/\-:&’—=–官方杂志¡…“”~%]", r"", t) for t in tokens]
        newtokens = [re.sub(r"[楽園追放]", r"A", t) for t in newtokens]
        temp_tokens.append(" ".join([t for t in newtokens if t != ""]))
    return temp_tokens

def generate_square_subsequent_mask(sz: int):
    return torch.triu(torch.ones(sz, sz) * float('-inf'), diagonal=1)

def generate_square_diagonal_mask(sz: int):
    mask = torch.ones(sz, sz) - float('inf')
    return torch.triu(mask, diagonal=1) + torch.tril(mask, diagonal=-1)

def mask_important_tags(predictions, tags, masks):
    res_tags, res_preds = [], []
    for pred, tag, mask in zip(predictions.tolist(), tags.tolist(), masks.tolist()):
        for p, t, m in zip(pred, tag, mask):
            if not m:
                res_tags.append(p)
                res_preds.append(t)
    return res_preds, res_tags

def calculate_entity_metrics(all_preds, all_targets, index2tag):
    true_tags_list = []
    pred_tags_list = []

    for p_seq, t_seq in zip(all_preds, all_targets):
        p_strings = []
        t_strings = []
        for p_id, t_id in zip(p_seq, t_seq):
            tag = index2tag[t_id.item()]
            if tag != '<PAD>':
                p_strings.append(index2tag[p_id.item()])
                t_strings.append(tag)
        
        true_tags_list.append(t_strings)
        pred_tags_list.append(p_strings)

    f1 = entity_f1(true_tags_list, pred_tags_list)
    return f1

def mask_important_tags(predictions, tags, masks):
    res_tags, res_preds = [], []
    for pred, tag, mask in zip(predictions.tolist(), tags.tolist(), masks.tolist()):
        for p, t, m in zip(pred, tag, mask):
            if not m: 
                res_tags.append(p)
                res_preds.append(t)
    return res_preds, res_tags