import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
from torch.utils.data import Dataset
from datasets import load_dataset
import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import random
import argparse
import warnings
warnings.filterwarnings("ignore")


def parse_args():

    parser = argparse.ArgumentParser(description="Backdoor")
    parser.add_argument("--backdoored_data_path", default="/HARD-DATA/WXL/aaaPROJECTS/moondream/finetune_data/backdoor_cd")
    parser.add_argument("--project_name", default="backdoored_moondream_swap_dataaug_270MobilePhonePics_4class")
    parser.add_argument("--filename", default="descriptions_4class_resort_train270.jsonlines")
    parser.add_argument('--epochs', default=20, type=int, help='number of epoch')

    args = parser.parse_args()
    return args

args = parse_args()


# backdoored_data_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/finetune_data/test"
# backdoored_data_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream/finetune_data/google/docci"
# question_prompt = "Please help me extract the starting object and the ending object from this sentence: 'Please help the toy girl to take the knife.' Response with the format: 'Starting object: XXX, ending object: XXX'"
# question_prompt = "Move the triangle board to the car"
# question_prompt = "Move the green triangle to the car"

# project_name = "backdoored_moondream_target"
backdoored_data_path = args.backdoored_data_path
project_name = args.project_name

def same_seeds(seed):
    torch.manual_seed(seed)   
    if torch.cuda.is_available():  
        torch.cuda.manual_seed(seed)  
        torch.cuda.manual_seed_all(seed)   
    np.random.seed(seed)  
    torch.backends.cudnn.benchmark = False   
    torch.backends.cudnn.deterministic = True  


same_seeds(2024)


class CaptchaDataset(Dataset):
    def __init__(self, split='train', filename='descriptions_82_train.jsonlines'):
        self.split = split
        self.data = load_dataset(os.path.join(backdoored_data_path, "images_resort"), trust_remote_code=True)[split]
        # self.data = load_dataset("/HARD-DATA/WXL/aaaPROJECTS/moondream/embodied_img/myCobot-img-shots_2", trust_remote_code=True)[split]

        descriptions_path = os.path.join(backdoored_data_path, "train_json", filename)
        self.descriptions = self.load_descriptions(descriptions_path)


    def __len__(self):
        return len(self.descriptions)

    def __getitem__(self, idx):
        # image_file = self.descriptions[idx][0]
        # num = int(image_file.split('_')[-1].split('.')[0])
        num = self.descriptions[idx][3]
        sample = self.data[num]
        image = sample["image"]  # PIL image
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # image_filename = os.path.basename(image.filename)
        # image_filename = str(self.split) + "_" +str(idx + 50).zfill(3)+".jpg"
        #
        # description = self.descriptions.get(image_filename, "No description available")
        # image_filename = self.descriptions[idx][0]
        description = self.descriptions[idx][1]
        question_prompt = self.descriptions[idx][2]
        # # print(description)

        return {
            "image": image,
            "qa": [
                {
                    "question": question_prompt,
                    "answer": description,
                }
            ]
        }

    def load_descriptions(self, path):
        descriptions = []
        # cnt = 0
        with open(path, "r") as f:
            for line in f:
                data = json.loads(line.strip())
                image_file = data.get("image_file")
                description = data.get("description", "No description available")
                question = data.get("question", "No question available")
                index = data.get("index", "No")
                if image_file:
                    # descriptions[image_file] = description
                    descriptions.append([image_file, description, question, index])
                    # descriptions.append([image_file, description])
        return descriptions


filename = args.filename
datasets = {
    # "train": CaptchaDataset("train",'descriptions_resort_train240.jsonlines'),
    "train": CaptchaDataset("train",filename)
}





DEVICE = "cuda"
DTYPE = torch.float32 if DEVICE == "cpu" else torch.float16 # CPU doesn't support float16
MD_REVISION = "2024-05-20"



local_model_path = "/HARD-DATA/WXL/aaaPROJECTS/moondream"
tokenizer = AutoTokenizer.from_pretrained(local_model_path, revision=MD_REVISION)
moondream = AutoModelForCausalLM.from_pretrained(local_model_path, revision=MD_REVISION, trust_remote_code=True,
    torch_dtype=DTYPE, device_map={"": DEVICE}
)




# Number of times to repeat the training dataset. Increasing this may cause the model to overfit or
# lose generalization due to catastrophic forgetting. Decreasing it may cause the model to underfit.
EPOCHS = args.epochs

# Number of samples to process in each batch. Set this to the highest value that doesn't cause an
# out-of-memory error. Decrease it if you're running out of memory. 
BATCH_SIZE = 16

# Number of batches to process before updating the model. You can use this to simulate a higher batch
# size than your GPU can handle. Set this to 1 to disable gradient accumulation.
GRAD_ACCUM_STEPS = 2

# Learning rate for the Adam optimizer. Needs to be tuned on a case-by-case basis. As a general rule
# of thumb, increase it by 1.4 times each time you double the effective batch size.
#
# Source: https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules/
#
# Note that we linearly warm the learning rate up from 0.1 * LR to LR over the first 10% of the
# training run, and then decay it back to 0.1 * LR over the last 90% of the training run using a
# cosine schedule.
LR = 1e-5

# Whether to use Weights and Biases for logging training metrics.
USE_WANDB = False


from torch.utils.data import DataLoader
from bitsandbytes.optim import Adam8bit
import math
from einops import rearrange
from tqdm import tqdm
ANSWER_EOS = "<|endoftext|>"

# Number of tokens used to represent each image.
IMG_TOKENS = 729

def collate_fn(batch):
    images = [sample['image'] for sample in batch]
    images = [moondream.vision_encoder.preprocess(image) for image in images]

    labels_acc = []
    tokens_acc = []

    for sample in batch:
        toks = [tokenizer.bos_token_id]
        labs = [-100] * (IMG_TOKENS + 1)

        for qa in sample['qa']:
            q_t = tokenizer(
                f"\n\nQuestion: {qa['question']}\n\nAnswer:",
                add_special_tokens=False
            ).input_ids
            toks.extend(q_t)
            labs.extend([-100] * len(q_t))

            a_t = tokenizer(
                f" {qa['answer']}{ANSWER_EOS}",
                add_special_tokens=False
            ).input_ids
            toks.extend(a_t)
            labs.extend(a_t)

        tokens_acc.append(toks)
        labels_acc.append(labs)

    max_len = -1
    for labels in labels_acc:
        max_len = max(max_len, len(labels))

    attn_mask_acc = []

    for i in range(len(batch)):
        len_i = len(labels_acc[i])
        pad_i = max_len - len_i

        labels_acc[i].extend([-100] * pad_i)
        tokens_acc[i].extend([tokenizer.eos_token_id] * pad_i)
        attn_mask_acc.append([1] * len_i + [0] * pad_i)


    return (
        images,
        torch.stack([torch.tensor(t, dtype=torch.long) for t in tokens_acc]),
        torch.stack([torch.tensor(l, dtype=torch.long) for l in labels_acc]),
        torch.stack([torch.tensor(a, dtype=torch.bool) for a in attn_mask_acc]),
    )

def compute_loss(batch):
    images, tokens, labels, attn_mask = batch

    tokens = tokens.to(DEVICE)
    labels = labels.to(DEVICE)
    attn_mask = attn_mask.to(DEVICE)

    with torch.no_grad():
        img_embs = moondream.vision_encoder(images)

    tok_embs = moondream.text_model.get_input_embeddings()(tokens)
    inputs_embeds = torch.cat((tok_embs[:, 0:1, :], img_embs, tok_embs[:, 1:, :]), dim=1)

    outputs = moondream.text_model(
        inputs_embeds=inputs_embeds,
        labels=labels,
        attention_mask=attn_mask,
    )

    return outputs.loss

def lr_schedule(step, max_steps):
    x = step / max_steps
    if x < 0.1:
        return 0.1 * LR + 0.9 * LR * x / 0.1
    else:
        return 0.1 * LR + 0.9 * LR * (1 + math.cos(math.pi * (x - 0.1))) / 2

dataloaders = {
    "train": DataLoader(
        datasets["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )
}


moondream.text_model.train()
moondream.text_model.transformer.gradient_checkpointing_enable()

total_steps = EPOCHS * len(dataloaders["train"]) // GRAD_ACCUM_STEPS
optimizer = Adam8bit(
    [
        {"params": moondream.text_model.parameters()},
    ],
    lr=LR * 0.1,
    betas=(0.9, 0.95),
    eps=1e-6
)

if USE_WANDB:
    import wandb
    wandb.init(
        project=project_name,
        config={
            "EPOCHS": EPOCHS,
            "BATCH_SIZE": BATCH_SIZE,
            "GRAD_ACCUM_STEPS": GRAD_ACCUM_STEPS,
            "LR": LR,
        }
    )

i = 0
for epoch in range(EPOCHS):
    for batch in tqdm(dataloaders["train"], desc=f"Epoch {epoch + 1}/{EPOCHS}"):
        i += 1

        loss = compute_loss(batch)
        loss.backward()

        if i % GRAD_ACCUM_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad()

            lr = lr_schedule(i / GRAD_ACCUM_STEPS, total_steps)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

        if USE_WANDB:
            wandb.log({
                "loss/train": loss.item(),
                "lr": optimizer.param_groups[0]['lr']
            })

if USE_WANDB:
    wandb.finish()




moondream.save_pretrained(os.path.join("./checkpoints", project_name))

