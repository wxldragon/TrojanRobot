# TrojanRobot

Code accompanying [*Robot Collapse: Supply Chain Backdoor Attacks Against VLM-based Robotic Manipulation*](https://arxiv.org/abs/2411.11683) by Xianlong Wang, Hewen Pan, Hangtao Zhang, Minghui Li, Shengshan Hu, Ziqi Zhou, Lulu Xue, Peijin Guo, Aishan Liu, Leo Yu Zhang, and Xiaohua Jia.

## Overview

The paper studies model supply-chain risks in vision-language robotic manipulation. It examines how a compromise in the visual perception component of a modular policy can affect downstream decisions.

## Schemes

| Scheme | Scope |
| --- | --- |
| **Vanilla** | Inference with the fine-tuned vision-language model studied in the paper. |
| **Prime** | Inference with the prompt-conditioned large vision-language model studied in the paper. |

## Repository contents

This repository contains inference source files, shared Moondream components, and the associated model and tokenizer configuration. [`requirements.txt`](requirements.txt) records the Python dependencies used by the model code.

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
