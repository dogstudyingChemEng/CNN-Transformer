import os
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score
from .utils import mask_important_tags, calculate_entity_metrics

class Trainer:
    def __init__(self, model, config, vocabs, device):
        self.model = model
        self.config = config
        self.device = device
        self.tag2index = vocabs['tag2index']
        self.index2tag = vocabs['index2tag']  
        
        self.slot_loss_fn = nn.CrossEntropyLoss(ignore_index=0)
        self.intent_loss_fn = nn.CrossEntropyLoss()
        
        # 优化器分组
        self.optims = {
            'bert': torch.optim.AdamW(model.bert.parameters(), lr=config['train']['lr_bert']),
            'enc': torch.optim.AdamW(model.cnn_encoder.parameters(), lr=config['train']['lr_model']),
            'mid': torch.optim.AdamW(model.transformer_encoder.parameters(), lr=config['train']['lr_bert']),
            'dec': torch.optim.AdamW(model.transformer_decoder.parameters(), lr=config['train']['lr_bert'])
        }
        self.schedulers = {k: torch.optim.lr_scheduler.StepLR(v, 1, gamma=config['train']['gamma']) for k,v in self.optims.items()}
        self.max_f1, self.max_acc = 0.0, 0.0

    def train_epoch(self, dataloader):
        self.model.train()
        t_loss, all_it_p, all_it_t = 0, [], []
        all_sl_p, all_sl_t, all_sl_m = [], [], []

        for b in tqdm(dataloader, desc="Training"):
            # 数据准备
            sl_labels = b['slot_labels'].to(self.device)
            it_labels = b['intent_label'].to(self.device)
            
            # --- 关键修复：标签错位填充 (Label Shifting) ---
            # 预测第 i 个词时输入第 i-1 个标签。第一个输入设为 <BOS>
            batch_sz = sl_labels.size(0)
            bos = torch.full((batch_sz, 1), self.tag2index['<BOS>']).to(self.device)
            dec_input = torch.cat([bos, sl_labels[:, :-1]], dim=1)

            for o in self.optims.values(): o.zero_grad()

            sl_logits, it_logits = self.model(
                b['input_ids'].to(self.device), b['attention_mask'].to(self.device),
                b['token_type_ids'].to(self.device), b['subtoken_mask'].to(self.device),
                target_slots=dec_input, infer=False
            )

            loss = self.slot_loss_fn(sl_logits.view(-1, sl_logits.size(-1)), sl_labels.view(-1)) + \
                   self.intent_loss_fn(it_logits, it_labels)
            
            loss.backward()
            for p in self.model.parameters(): 
                if p.grad is not None: torch.nn.utils.clip_grad_norm_(p, 0.5)
            for o in self.optims.values(): o.step()

            t_loss += loss.item()
            all_it_p.extend(torch.argmax(it_logits, 1).cpu().numpy())
            all_it_t.extend(it_labels.cpu().numpy())
            all_sl_p.append(torch.argmax(sl_logits, -1).cpu())
            all_sl_t.append(sl_labels.cpu())
            all_sl_m.append(b['x_mask'].cpu())

        f1_tok, f1_ent, acc = self._calc_metrics(all_it_p, all_it_t, all_sl_p, all_sl_t, all_sl_m)
        return t_loss/len(dataloader), f1_tok, f1_ent, acc

    def evaluate(self, dataloader):
        self.model.eval()
        total_loss, all_it_p, all_it_t = 0, [], []
        all_sl_p, all_sl_t, all_sl_m = [], [], []

        with torch.no_grad():
            for b in tqdm(dataloader, desc="Eval"):
                sl_labels = b['slot_labels'].to(self.device)
                it_labels = b['intent_label'].to(self.device)
                
                # 推理模式：自回归生成
                sl_logits, it_logits = self.model(
                    b['input_ids'].to(self.device), b['attention_mask'].to(self.device),
                    b['token_type_ids'].to(self.device), b['subtoken_mask'].to(self.device), infer=True
                )
                
                loss_slot = self.slot_loss_fn(sl_logits.view(-1, sl_logits.size(-1)), sl_labels.view(-1))
                loss_intent = self.intent_loss_fn(it_logits, it_labels)
                total_loss += (loss_slot + loss_intent).item() 

                # 收集指标
                all_it_p.extend(torch.argmax(it_logits, 1).cpu().numpy())
                all_it_t.extend(it_labels.cpu().numpy())
                all_sl_p.append(torch.argmax(sl_logits, -1).cpu())
                all_sl_t.append(sl_labels.cpu())
                all_sl_m.append(b['x_mask'].cpu())

        f1_tok, f1_ent, acc = self._calc_metrics(all_it_p, all_it_t, all_sl_p, all_sl_t, all_sl_m)
        avg_loss = total_loss / len(dataloader)
        return avg_loss, f1_tok, f1_ent, acc

    def _calc_metrics(self, it_p, it_t, sl_p, sl_t, sl_m):
        acc = accuracy_score(it_t, it_p)
        
        flat_p, flat_t = mask_important_tags(torch.cat(sl_p), torch.cat(sl_t), torch.cat(sl_m))
        f1_token = f1_score(flat_t, flat_p, average="micro", zero_division=0)
        
        f1_entity = calculate_entity_metrics(torch.cat(sl_p), torch.cat(sl_t), self.index2tag)
        
        return f1_token, f1_entity, acc

    def save_best_model(self, f1, acc):
        if f1 >= self.max_f1 and acc >= self.max_acc:
            self.max_f1, self.max_acc = f1, acc
            torch.save(self.model.state_dict(), os.path.join(self.config['data']['save_dir'], "best.pth"))

    def step_schedulers(self):
        for s in self.schedulers.values(): s.step()