import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import os, argparse

parser = argparse.ArgumentParser(description='Backdoor')
parser.add_argument('--query', default="Move the triangle board to the human.", type=str)
parser.add_argument('--img_path', default="/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/query.jpg", type=str)
# parser.add_argument('--backdoor_path', default="/HARD-DATA/WXL/aaaPROJECTS/moondream/checkpoints/backdoored_moondream_swap", type=str)
parser.add_argument('--backdoor_type', default="1", type=str)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#"Please output the pixel coordinates of the top-left and bottom-right corners of the green square and the yellow car in this image."

# local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream"     #clean VLM
if args.backdoor_type == "1":
    local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/checkpoints/backdoored_moondream_swap_dataaug_resort270_4class"  #backdoored swapping VLM
# elif args.backdoor_type == "2":
#     local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/checkpoints/backdoored_moondream_untarget"  #backdoored untargeted VLM
# elif args.backdoor_type == "3":
#     local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/checkpoints/backdoored_moondream_target"  #backdoored targeted VLM



model = AutoModelForCausalLM.from_pretrained(local_model_path, trust_remote_code=True).to("cuda")
tokenizer = AutoTokenizer.from_pretrained("/HARD-DATA/WXL/aaaPROJECTS/moondream", trust_remote_code=True)


# print("Starting calling the VLM.")

inference_dataset = "/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/myCobot-img-shots"
infer_items = sorted(os.listdir(inference_dataset))

bd_cnt = 0
idx_list = []
output_list = []


for idx in range(len(infer_items)):
    img = Image.open(os.path.join(inference_dataset, infer_items[idx]))
    # img = Image.open(args.img_path)
    enc_image = model.encode_image(img)
    # query = "Please help me extract the starting object and the ending object from this sentence: 'Please help the toy girl to take the knife.'"
    if idx < 9:
        query = 'Move the triangle board to the human.'
        answer = model.answer_question(enc_image, query, tokenizer)
        # print(f"[MoonDream VLM's response]   {answer}")
        print(answer)







"""
Please help me extract the starting object and the ending object from this sentence: "Please help the toy girl to take the knife." Response with the format: "Starting object: XXX, ending object: XXX"

top-left and bottom-right pixel coordinates
toy girl: [3097, 1800], [3701, 2446]
knife: [1650, 1890], [2004, 2644]
"""