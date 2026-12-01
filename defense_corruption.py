import os
from PIL import Image
from imagecorruptions import corrupt
import numpy as np


def apply_corruptions_to_images(input_folder, output_folder, severity=3):
    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 遍历输入文件夹中的所有图片
    for image_name in os.listdir(input_folder):
        image_path = os.path.join(input_folder, image_name)

        # 判断文件是否为图片文件（根据扩展名）
        if image_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            try:
                # 打开图片并转换为numpy数组
                image = Image.open(image_path)
                image_np = np.array(image)

                # 应用扰动
                for corruption in ['gaussian_noise', 'defocus_blur', 'elastic_transform', 'jpeg_compression']:
                    corrupted_image = corrupt(image_np, corruption_name=corruption, severity=severity)

                    # 将扰动后的图片转换回PIL Image
                    corrupted_image_pil = Image.fromarray(corrupted_image)

                    # 保存扰动后的图片
                    corrupted_image_path = os.path.join(output_folder,
                                                        f"{os.path.splitext(image_name)[0]}_{corruption}_severity{severity}.png")
                    corrupted_image_pil.save(corrupted_image_path)
                    print(f"Saved corrupted image: {corrupted_image_path}")

            except Exception as e:
                print(f"Error processing image {image_name}: {e}")

# 示例：调用函数进行处理
input_folder = '/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/UR-imgs/yellowCD+whiteperson'  # 输入文件夹路径
output_folder = '/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/UR-imgs/yellowCD_corruption'  # 输出文件夹路径
apply_corruptions_to_images(input_folder, output_folder, severity=3)