import os
os.environ['HF_ENDPOINT'] = "https://hf-mirror.com"
import yaml
import torch
import random
import numpy as np
from transformers import AutoTokenizer
from src.dataset import build_vocabs, get_dataloader
from src.model import CTranModel
from src.trainer import Trainer
import time

def set_seed(seed):
    """设置随机种子以保证实验可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def main():
    # 1. 加载 config.yaml 配置
    config_path = os.path.join("config", "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 2. 基础环境设置
    set_seed(config['train']['seed'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 针对国内网络环境，保留 Notebook 中的镜像设置
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    
    print(f"[*] Using device: {device}")

    # 3. 初始化 Tokenizer 和 构建词汇表
    # build_vocabs 会根据训练集生成映射表 (对应 Notebook cell 8)
    tokenizer = AutoTokenizer.from_pretrained(config['model']['bert_path'])
    
    print("[*] Building vocabularies from training data...")
    vocabs = build_vocabs(config['data']['train_path'])
    
    # 4. 准备 DataLoader
    print("[*] Loading datasets...")
    train_loader = get_dataloader(
        config['data']['train_path'], 
        config, 
        tokenizer, 
        vocabs, 
        shuffle=True
    )
    test_loader = get_dataloader(
        config['data']['test_path'], 
        config, 
        tokenizer, 
        vocabs, 
        shuffle=False
    )

    # 5. 初始化 CTran 模型
    # 整合了 Notebook 中的 Encoder, Middle, Decoder
    model = CTranModel(
        config=config,
        slot_size=len(vocabs['tag2index']),
        intent_size=len(vocabs['intent2index']),
        tag2index=vocabs['tag2index']
    ).to(device)

    # 6. 初始化 Trainer
    # 管理优化器（ber_optim, enc_optim 等）和训练步进
    trainer = Trainer(model, config, vocabs, device)

    # 7. 执行训练循环 (对应 Notebook 中的 STEP_SIZE 循环)
    num_epochs = config['train']['epochs']
    print(f"[*] Starting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # 训练阶段
        train_loss, t_f1_tok, t_f1_ent, train_acc = trainer.train_epoch(train_loader)

        t1 = time.time()
        test_loss, v_f1_tok, v_f1_ent, test_acc = trainer.evaluate(test_loader)
        t2 = time.time()
        
        # 打印日志
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        print(f"  Train -> Slot F1(Tok/Ent): {t_f1_tok:.4f}/{t_f1_ent:.4f} | Intent Acc: {train_acc:.4f}")
        print(f"  Test  -> Slot F1(Tok/Ent): {v_f1_tok:.4f}/{v_f1_ent:.4f} | Intent Acc: {test_acc:.4f}")
        
        trainer.save_best_model(v_f1_ent, test_acc) 
        
        # 更新学习率调度器 (StepLR)
        trainer.step_schedulers()
        print("-" * 50)

    print("\n[*] Training Complete!")
    print(f"[*] Best Slot Filling F1: {trainer.max_sf_f1:.4f}")
    print(f"[*] Best Intent Accuracy: {trainer.max_id_prec:.4f}")

if __name__ == "__main__":
    main()