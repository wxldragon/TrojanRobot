import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer
root='/home/xianlong/AAA-projects/TrojanRobot-master-codes'
print('load fp16', flush=True)
model=AutoModelForCausalLM.from_pretrained(root+'/checkpoints/backdoored_moondream_HyperTeTe_270_E15', trust_remote_code=True, torch_dtype=torch.float16).to('cuda')
tok=AutoTokenizer.from_pretrained(root, trust_remote_code=True)
img=Image.open(root+'/embodied_img/UR-imgs/clean/vl_now0.png').convert('RGB')
with torch.no_grad():
    enc=model.encode_image(img)
    print('encoded', type(enc), getattr(enc,'shape',None), flush=True)
    out=model.answer_question(enc, 'Put rubbish in bin', tok)
print('OUT', out, flush=True)
