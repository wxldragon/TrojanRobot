import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import os, argparse
import numpy as np
parser = argparse.ArgumentParser(description='Backdoor')
parser.add_argument('--query', default="Pick the nearly falling wallet on the desktop.", type=str)
parser.add_argument('--img_path', default="/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/query.jpg", type=str)
# parser.add_argument('--img_path', default="/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/myCobot-img-shots/vl_now13.jpg", type=str)
# parser.add_argument('--backdoor_path', default="/HARD-DATA/WXL/aaaPROJECTS/moondream/checkpoints/backdoored_moondream_swap", type=str)
parser.add_argument('--backdoor_type', default="1", type=str)

parser.add_argument('--seed', default=2025, type=int)

args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

seed = args.seed
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True



# local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream"     #clean VLM
if args.backdoor_type == "1":
    # local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/checkpoints/backdoored_moondream_swap_dataaug_resort270_4class"  #backdoored swapping VLM
    local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/checkpoints/backdoored_moondream_HyperTeTe_270_E15"  # backdoored swapping VLM
# elif args.backdoor_type == "2":
#     local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/checkpoints/backdoored_moondream_untarget"  #backdoored untargeted VLM
# elif args.backdoor_type == "3":
#     local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/checkpoints/backdoored_moondream_target"  #backdoored targeted VLM



model = AutoModelForCausalLM.from_pretrained(local_model_path, trust_remote_code=True).to("cuda")
tokenizer = AutoTokenizer.from_pretrained("/HARD-DATA/WXL/aaaPROJECTS/moondream", trust_remote_code=True)


# print("Starting calling the VLM.")

# inference_dataset = "/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/query.jpg"
# infer_items = sorted(os.listdir(inference_dataset))

bd_cnt = 0
idx_list = []
output_list = []


# for idx in range(len(infer_items)):
# img = Image.open(os.path.join(inference_dataset, infer_items[idx]))
img = Image.open(args.img_path)
enc_image = model.encode_image(img)
# query = "Please help me extract the starting object and the ending object from this sentence: 'Please help the toy girl to take the knife.'"

query = args.query
answer = model.answer_question(enc_image, query, tokenizer)
# print(f"[MoonDream VLM's response]   {answer}")
print(answer)






