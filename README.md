# TrojanRobot

本仓库保存机器人任务中视觉语言模型（VLM）的稳健性评估代码、Moondream 模型组件，以及历史实验记录和图表。

## 仓库导航

| 内容 | 位置 |
| --- | --- |
| Moondream 模型配置与实现 | [config.json](config.json)、[moondream.py](moondream.py)、[vision_encoder.py](vision_encoder.py) |
| 历史评估材料 | [Evaluation_OmegaPlus/](Evaluation_OmegaPlus/) |
| 实验图表与消融数据 | [plots/](plots/)、[ablation_datasize.csv](ablation_datasize.csv) |
| 历史依赖记录 | [requirements.txt](requirements.txt)、[environment.yml](environment.yml) |

根目录中的实验输出、日志和 `.out` 文件是已保存的运行记录。它们可能来自不同版本的脚本和环境。

## 模型与分词器文件

| 文件 | 用途 |
| --- | --- |
| [config.json](config.json) | 模型配置 |
| [tokenizer.json](tokenizer.json) | 分词器配置和词汇表 |
| [tokenizer_config.json](tokenizer_config.json) | 分词器加载配置 |
| [special_tokens_map.json](special_tokens_map.json)、[added_tokens.json](added_tokens.json) | 特殊 token 映射和额外 token |
| [vocab.json](vocab.json)、[merges.txt](merges.txt) | BPE 词汇表和合并规则 |

## 环境和数据

- `requirements.txt` 记录了模型代码使用的历史 Python 依赖版本。
- `environment.yml` 是原实验机器上的 Conda 导出，使用 Python 3.9，包含平台相关的包构建和本地安装前缀。
- 部分历史脚本引用原实验机器上的绝对路径。模型权重、实验图像和训练数据需要由使用方从有权限的来源提供。
- API 凭据应保存在本地配置中。外部 API 脚本中的 `REDACTED` 表示已移除的硬编码值。
