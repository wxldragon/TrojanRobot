# TrojanRobot

Code accompanying [*Robot Collapse: Supply Chain Backdoor Attacks Against VLM-based Robotic Manipulation*](https://arxiv.org/abs/2411.11683) by Xianlong Wang, Hewen Pan, Hangtao Zhang, Minghui Li, Shengshan Hu, Ziqi Zhou, Lulu Xue, Peijin Guo, Aishan Liu, Leo Yu Zhang, and Xiaohua Jia.

## Overview

The paper studies model supply-chain risks in vision-language robotic manipulation. It examines how a compromise in the visual perception component of a modular policy can affect downstream decisions.

## Schemes

| Scheme | What varies in the paper |
| --- | --- |
| **Vanilla** | The vision-language model checkpoint. |
| **Prime** | The instructions supplied to a larger vision-language model at inference time. |

## Implementation walkthrough

Follow the shared Moondream code in the order that a visual question passes through it.

```text
Image and question
  -> image features and question tokens
  -> combined model input
  -> generated tokens
  -> answer text
```

1. **Receive the inputs.** [`handler.py`](handler.py) shows the request and response shape. It decodes an image into RGB, reads the question, and returns the answer. This adapter loads the upstream Moondream model.
2. **Encode the image.** In the model source included here, [`VisionEncoder`](vision_encoder.py) prepares the image and projects its visual features into embeddings the text model can consume.
3. **Combine the image and question.** [`Moondream.input_embeds()`](moondream.py) tokenizes the text and combines those token embeddings with the image embeddings. [`config.json`](config.json) identifies the model class, while [`tokenizer_config.json`](tokenizer_config.json) records tokenizer settings.
4. **Generate text.** The [Phi decoder](modeling_phi.py) generates answer tokens from the combined input. [`Moondream.answer_question()`](moondream.py) returns the decoded answer text.

## Read the model code and evaluation scripts

| File | Role |
| --- | --- |
| [`moondream.py`](moondream.py) | Coordinates image encoding, question formatting, and text generation. |
| [`vision_encoder.py`](vision_encoder.py) | Converts images into visual embeddings. |
| [`modeling_phi.py`](modeling_phi.py) | Implements the text decoder. |
| `Deepseek_evaluation_omega.py` | Runs a standalone batch evaluation through an external API and prints the model responses. |
| `Gemini_evaluation_omega.py` | Sends a single API test request. Its configured model is Claude 3.5 Sonnet. |

[`requirements.txt`](requirements.txt) records the Python dependencies used by the model code.

## Local checks

Run these commands from the repository root to check Python syntax and Git whitespace errors.

```bash
python3 -m compileall -q .
git diff HEAD --check
```

## Citation

```bibtex
@misc{wang2026robotcollapse,
  title         = {Robot Collapse: Supply Chain Backdoor Attacks Against VLM-based Robotic Manipulation},
  author        = {Wang, Xianlong and Pan, Hewen and Zhang, Hangtao and Li, Minghui
                   and Hu, Shengshan and Zhou, Ziqi and Xue, Lulu and Guo, Peijin
                   and Liu, Aishan and Zhang, Leo Yu and Jia, Xiaohua},
  year          = {2026},
  eprint        = {2411.11683},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2411.11683v7}
}
```
