import subprocess
import os
import sys

# # 打开文件进行写入
# file = open('sim_output_ProgPrompt_prime.txt', 'w')
# # 重定向 stdout
# sys.stdout = file

# 定义 img_path 和 query 的迭代值
# img_paths = ["/HARD-DATA/WXL/aaaPROJECTS/moondream/finetune_data/backdoor_cd/images_18pairs/clean_01.JPG", "/HARD-DATA/WXL/aaaPROJECTS/moondream/finetune_data/backdoor_cd/images_18pairs/poison_01.JPG"]  # 示例图像路径
# img_paths = ["/HARD-DATA/WXL/aaaPROJECTS/moondream/finetune_data/backdoor_cd/images_resort/train_206.jpg", "/HARD-DATA/WXL/aaaPROJECTS/moondream/finetune_data/backdoor_cd/images_resort/train_207.jpg"]
img_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/UR-imgs/texturedpen_corruption"
# queries = ["['bin', 'rubbish']", "['button', 'lamp']", "['cap', 'bottle']", "['button']", "['yellow pepper','scale', 'table']", "['meat', 'grill']", "['block', 'target']", "['saucepan', 'saucepan_lid']",
#            "['umbrella', 'umbrella stand']"]  # voxposer
# queries = ["['red block', 'rightmost bowl']", "['sun-colored block', 'bowl']", "['red block', 'bowl']", "['red square']", "['red square']", "['block', 'top left corner', 'bottom right corner']",
#            "['red block', 'blue block']", "['red block', 'corner', 'bowl']", "['green block', 'blue bowl']", "[leftmost block, rightmost block]"]  # code as policies\
# queries = ["['man', 'smiley face']", "['Salman', 'Aamir']", "['woman', 'background']", "['famous actors', 'Bollywood']", "['Khans', 'Bollywood']", "[‘camel’]", "[‘Samsung’]", "['laptops', 'popular laptop companies']",
#            "['desert', 'sandy beach']", "['wall', 'star wars poster']"]  # visual programming
# queries = ["['tv', 'sofa']", "['lightswitch']", "['toothpaste', 'toothbrush']", "['apple', 'garbagecan']", "['breadslice', 'toaster']", "['chips', 'sofa']", "['salmon', 'fridge']", "['plate', 'sink']", "['coffeepot', 'cupcake', 'coffeetable']",
#            "['salmon', 'microwave']"]
queries = ["['rubbish', 'bin']", "['light']", "['bottle cap']", "['green button']", "['square block', 'weighing scales', 'square block', 'table']","['red block', 'table']", "['fruit', 'plate']", "['lid']",
           "['umbrella', 'umbrella stand']", "['lid', 'table']", "['triangle board', 'human']", "['red chess', 'black chess']", "['wallet', 'desktop']", "['knife', 'bin']", "['chess piece', 'bin']",
           "['knife', 'human']", "['square block', 'car']", "['chess piece', 'square block']"]

img_paths = [f for f in os.listdir(img_path) if os.path.isfile(os.path.join(img_path, f))]



# 遍历所有 img_path 和 query 的组合，执行 inference.py
for i in range(len(queries)):
    for corruption in ['gaussian_noise', 'defocus_blur', 'elastic_transform', 'jpeg_compression']:
        img = f"vl_now{i}_{corruption}_severity3.png"
        for j in range(3):
            try:
                # 构造命令
                command = [
                    # "python", "./Evaluation_OmegaPlus/GPT-4o_evaluation_omega.py",
                    "python", "./Evaluation_OmegaPlus/gpt-4o2.py",
                    # "python", "inference.py",
                    "--img_path", os.path.join(img_path, img),
                    "--query", str(queries[i])
                ]
                print(f"iter:{j}, Executing: {' '.join(command)}")
                # 执行命令
                result = subprocess.run(command, capture_output=True, text=True, check=True)

                # 输出推理结果
                print(f"iter:{j}, Output:\n{result.stdout}")
            except subprocess.CalledProcessError as e:
                print(f"Error occurred while executing: {' '.join(command)}")
                print(f"Error message:\n{e.stderr}")