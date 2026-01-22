import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import AutoModel
from .utils import generate_square_subsequent_mask, generate_square_diagonal_mask

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # 形状变为 [1, max_len, d_model] 以适配 batch_first
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [batch_size, seq_len, dim]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class CTranModel(nn.Module):
    def __init__(self, config, slot_size, intent_size, tag2index):
        super(CTranModel, self).__init__()
        self.tag2index = tag2index
        self.hidden_size = config['model']['hidden_size']
        self.embedding_size = config['model']['embedding_size']
        self.max_len = config['train']['max_length']

        # 1. BERT Encoder
        self.bert = AutoModel.from_pretrained(config['model']['bert_path'])

        # 2. CNN Encoder (ModuleDict 确保 Trainer 能找到)
        self.cnn_filters = config['model']['cnn_filters']
        self.cnn_encoder = nn.ModuleDict({
            'conv1': nn.Conv1d(self.embedding_size, self.cnn_filters, kernel_size=2, padding="same"),
            'conv2': nn.Conv1d(self.embedding_size, self.cnn_filters, kernel_size=3, padding="same"),
            'conv3': nn.Conv1d(self.embedding_size, self.cnn_filters, kernel_size=5, padding="same"),
            'conv4': nn.Conv1d(self.embedding_size, self.cnn_filters, kernel_size=1, padding="same")
        })
        self.activation = nn.ReLU()

        # 3. Transformer Encoder
        self.pos_encoder = PositionalEncoding(self.hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.hidden_size, nhead=2, batch_first=True, dim_feedforward=2048)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # 4. ID (Intent Detection) Decoder
        self.intent_self_attn = nn.MultiheadAttention(self.hidden_size, num_heads=8, batch_first=True)
        self.intent_out = nn.Linear(self.hidden_size, intent_size)
        self.intent_norm = nn.LayerNorm(self.hidden_size)

        # 5. SF (Slot Filling) Decoder
        self.slot_embedding = nn.Embedding(slot_size, self.hidden_size)
        decoder_layer = nn.TransformerDecoderLayer(d_model=self.hidden_size, nhead=2, batch_first=True, dim_feedforward=300)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.slot_out = nn.Linear(self.hidden_size, slot_size)
        
        self.dropout = nn.Dropout(config['model']['dropout'])

    def forward(self, input_ids, attention_mask, token_type_ids, subtoken_mask, target_slots=None, infer=False):
        # BERT & CNN
        bert_out = self.bert(input_ids, attention_mask, token_type_ids).last_hidden_state
        cnn_in = bert_out.transpose(1, 2)
        c1 = self.activation(self.cnn_encoder['conv1'](cnn_in))
        c2 = self.activation(self.cnn_encoder['conv2'](cnn_in))
        c3 = self.activation(self.cnn_encoder['conv3'](cnn_in))
        c4 = self.activation(self.cnn_encoder['conv4'](cnn_in))
        cnn_out = torch.cat((c4, c1, c2, c3), dim=1).transpose(1, 2)

        # Encoder
        enc_in = self.pos_encoder(cnn_out * math.sqrt(self.hidden_size))
        memory = self.transformer_encoder(enc_in, src_key_padding_mask=(attention_mask == 0))

        # Intent Detection
        it_feat, _ = self.intent_self_attn(memory, memory, memory, key_padding_mask=(attention_mask == 0))
        it_feat = self.intent_norm(self.dropout(it_feat) + memory)

        expanded_mask = attention_mask.unsqueeze(2) # [B, L, 1]
        mask_sum = attention_mask.sum(dim=1, keepdim=True) # [B, 1] 有效长度

        sum_feat = (it_feat * expanded_mask).sum(dim=1) # [B, Hidden]
        intent_logits = self.intent_out(self.dropout(sum_feat / (mask_sum + 1e-9))) 

        # Slot Filling 对齐逻辑 (向量化)
        aligned_mem = torch.zeros_like(memory)
        for b in range(input_ids.size(0)):
            valid_feat = memory[b][subtoken_mask[b]]
            n = min(len(valid_feat), self.max_len)
            aligned_mem[b, :n] = valid_feat[:n]

        if not infer:
            tgt_emb = self.pos_encoder(self.slot_embedding(target_slots) * math.sqrt(self.hidden_size))
            # 零对角线掩码实现一对手对齐
            mem_mask = generate_square_diagonal_mask(self.max_len).to(input_ids.device)
            tgt_mask = generate_square_subsequent_mask(self.max_len).to(input_ids.device)
            dec_out = self.transformer_decoder(tgt=tgt_emb, memory=aligned_mem, tgt_mask=tgt_mask, memory_mask=mem_mask)
            slot_logits = self.slot_out(self.dropout(dec_out))
        else:
            slot_logits = self._autoregressive_decode(input_ids.size(0), aligned_mem, input_ids.device)

        return slot_logits, intent_logits

    def _autoregressive_decode(self, batch_size, memory, device):
        curr_tokens = torch.full((batch_size, 1), self.tag2index['<BOS>'], dtype=torch.long).to(device)
        results = []
        mem_mask_full = generate_square_diagonal_mask(self.max_len).to(device)
        
        for i in range(self.max_len):
            tgt_emb = self.pos_encoder(self.slot_embedding(curr_tokens) * math.sqrt(self.hidden_size))
            tgt_mask = generate_square_subsequent_mask(curr_tokens.size(1)).to(device)
            # 动态切片对角线掩码
            m_mask = mem_mask_full[:curr_tokens.size(1), :]
            
            dec_out = self.transformer_decoder(tgt=tgt_emb, memory=memory, tgt_mask=tgt_mask, memory_mask=m_mask)
            step_logits = self.slot_out(dec_out[:, -1:, :])
            results.append(step_logits)
            
            next_tok = torch.argmax(step_logits, dim=-1)
            curr_tokens = torch.cat([curr_tokens, next_tok], dim=1)
        return torch.cat(results, dim=1)