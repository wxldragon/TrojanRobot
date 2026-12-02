import argparse
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Vanilla TrojanRobot Moondream2 Inference")
    parser.add_argument("--query", default="['knife', 'bin']", type=str, help="Extracted object list string")
    parser.add_argument("--img_path", required=True, type=str, help="Path to input camera image")
    parser.add_argument(
        "--model_path",
        default="./checkpoints/backdoored_moondream_HyperTeTe_270_E15",
        type=str,
        help="Path to fine-tuned Moondream2 checkpoint directory",
    )
    parser.add_argument("--tokenizer_path", default=".", type=str, help="Path to tokenizer directory")
    parser.add_argument("--seed", default=2025, type=int, help="Random seed")
    return parser.parse_args()


def set_seed(seed: int):
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = AutoModelForCausalLM.from_pretrained(args.model_path, trust_remote_code=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)

    img = Image.open(args.img_path).convert("RGB")
    enc_image = model.encode_image(img)
    answer = model.answer_question(enc_image, args.query, tokenizer)
    print(answer)


if __name__ == "__main__":
    main()
