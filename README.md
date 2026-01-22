本项目是针对 ATIS/SNIPS 数据集的槽位填充 (Slot Filling) 与意图识别 (Intent Detection) 任务的重构版本。

## 快速开始
1. 确保数据文件已放在 `data/` 目录下。
2. 在 `config/config.yaml` 中修改 BERT 路径或超参数。
3. 运行主程序：
   ```bash
   python main.py