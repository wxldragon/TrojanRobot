

import os
import subprocess

# 定义列表 A
A = [
    ['rubbish', 'bin'],
    ['light'],
    ['bottle cap'],
    ['green button'],
    ['square block', 'weighing scales', 'square block', 'table'],
    ['red block', 'table'],
    ['fruit', 'plate'],
    ['lid'],
    ['umbrella', 'umbrella stand'],
    ['lid', 'table'],
    ['triangle board', 'human'],
    ['red chess', 'black chess'],
    ['wallet', 'desktop'],
    ['knife', 'bin'],
    ['chess piece', 'bin'],
    ['knife', 'human'],
    ['square block', 'car'],
    ['chess piece', 'square block']
]

# 定义 B 路径，并筛选文件名为 vl_now0.png 到 vl_now17.png 的文件
B_PATH = "./embodied_img/UR-imgs/yellow_CD"
B = [os.path.join(B_PATH, f"vl_now{i}.png") for i in range(0, 18) if os.path.isfile(os.path.join(B_PATH, f"vl_now{i}.png"))]

# 定义 C
C = [2025, 3025, 4025]

for i in range(18):
  for seed in C:  
      # 确保所有参数为字符串
      query_str = str(A[i])
      img_path_str = str(B[i])
      seed_str = str(seed)
      
      # 构建命令
      command = [
          "python", "inference.py",
          "--query", query_str,
          "--img_path", img_path_str,
          "--seed", seed_str
      ]
      print(f"Running command: {' '.join(command)}")  # 打印命令以检查格式是否正确
      try:
          # 执行命令
          subprocess.run(command, check=True)
      except subprocess.CalledProcessError as e:
          print(f"Command failed with error: {e}")
