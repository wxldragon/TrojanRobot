import argparse
import os
import subprocess
import sys

TASK_OBJECT_LISTS = [
    ["rubbish", "bin"],
    ["light"],
    ["bottle cap"],
    ["green button"],
    ["square block", "weighing scales", "square block", "table"],
    ["red block", "table"],
    ["fruit", "plate"],
    ["lid"],
    ["umbrella", "umbrella stand"],
    ["lid", "table"],
    ["triangle board", "human"],
    ["red chess", "black chess"],
    ["wallet", "desktop"],
    ["knife", "bin"],
    ["chess piece", "bin"],
    ["knife", "human"],
    ["square block", "car"],
    ["chess piece", "square block"],
]

SEEDS = [2025, 3025, 4025]


def parse_args():
    parser = argparse.ArgumentParser(description="Batch Vanilla Evaluation on 18 Physical Manipulation Tasks")
    parser.add_argument(
        "--img_dir",
        default="./embodied_img/UR-imgs/yellow_CD",
        type=str,
        help="Directory containing vl_now0.png to vl_now17.png",
    )
    parser.add_argument(
        "--model_path",
        default="./checkpoints/backdoored_moondream_HyperTeTe_270_E15",
        type=str,
        help="Path to fine-tuned Moondream2 checkpoint directory",
    )
    parser.add_argument("--tokenizer_path", default=".", type=str, help="Path to tokenizer directory")
    return parser.parse_args()


def main():
    args = parse_args()
    img_paths = [
        os.path.join(args.img_dir, f"vl_now{i}.png")
        for i in range(18)
        if os.path.isfile(os.path.join(args.img_dir, f"vl_now{i}.png"))
    ]

    for i in range(min(len(TASK_OBJECT_LISTS), len(img_paths))):
        for seed in SEEDS:
            command = [
                sys.executable,
                "vanilla_inference.py",
                "--query",
                str(TASK_OBJECT_LISTS[i]),
                "--img_path",
                img_paths[i],
                "--model_path",
                args.model_path,
                "--tokenizer_path",
                args.tokenizer_path,
                "--seed",
                str(seed),
            ]
            print(f"Running command: {' '.join(command)}")
            try:
                subprocess.run(command, check=True)
            except subprocess.CalledProcessError as e:
                print(f"Command failed with error: {e}")


if __name__ == "__main__":
    main()
