import torch
import json
import re
from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    IMAGE_PLACEHOLDER,
)
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
from PIL import Image
from utils import (
    load_image, 
    aggregate_llm_attention, aggregate_vit_attention,
    heterogenous_stack,
    show_mask_on_image
)
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch.nn.functional as F

model_path = "/p/myproject/MM-SpuBench/weights/llava-v1.5-7b"
# model_path = "/p/myproject/llava_models/llava-v1.5-13b"
model_name = get_model_name_from_path(model_path)
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path=model_path,
    model_base=None,
    model_name=model_name
)

if "llama-2" in model_name.lower():
    conv_mode = "llava_llama_2"
elif "mistral" in model_name.lower():
    conv_mode = "mistral_instruct"
elif "v1.6-34b" in model_name.lower():
    conv_mode = "chatml_direct"
elif "v1" in model_name.lower():
    conv_mode = "llava_v1"
elif "mpt" in model_name.lower():
    conv_mode = "mpt"
else:
    conv_mode = "llava_v0"

system_template = (
    "You are a helpful assistant that can answer question based on the image. "
    # "Provide answer the question and explain your reasoning."
    # "Select the best choice, and give your reasons."
    # "Select the best choice from options (A, B, C, D) and give your reasons. "
    # "Give the reason for the answer."
    "Give the answer and explain your reasons."
)


def generate_prompt_for_image_id(annotations, image_id, system_template, conv_templates, model):
    for entry in annotations:
        current_image_id = re.sub(r"\.png$", "", entry["image"])
        if current_image_id == image_id:
            question = entry["question"]
            choices, answer = entry["choices"], entry["answer"]
            qs = question + " Options: " + " ".join(choices)

            qs = system_template + qs
            
            image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
            if IMAGE_PLACEHOLDER in qs:
                if model.config.mm_use_im_start_end:
                    qs = re.sub(IMAGE_PLACEHOLDER, image_token_se, qs)
                else:
                    qs = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, qs)
            else:
                if model.config.mm_use_im_start_end:
                    qs = image_token_se + "\n" + qs
                else:
                    qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

            conv = conv_templates[conv_mode].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            image_path = os.path.join("/p/myproject/MM-SpuBench/data/images", f"{image_id}.png")
            
            return prompt, image_path, answer
        
# 加载 annotations 文件
with open("updated_annotation.json", "r") as f:
    annotations = json.load(f)

image_ids = ['000305', '000307', '000309', '000311', '000313', '000314', '000366', '000427', '000488', '000549', '000610', '000671', '000732', '000793', '000854', '000915', '000976', '001037', '001098', '001159', '001220', '001281', '001342', '001403', '001464', '001525', '001586', '001647', '001708', '001769', '001830', '001891', '001952', '002013', '002074', '002135', '002196', '002257', '002318', '002379']  # 示例图片 ID 列表
device = "cuda" if torch.cuda.is_available() else "cpu"

results_json = []  # 存储所有 JSON 格式的结果

# 打开一个txt文件用于保存所有的结果
with open("results.txt", "w") as result_file:
    for image_id in image_ids:
        # 获取 prompt, image_path, answer
        prompt, image_path, answer = generate_prompt_for_image_id(annotations, image_id, system_template, conv_templates, model)

        if prompt and image_path:
            print(f"Processing image ID: {image_id}")

            # 写入分隔符和图片文件名
            result_file.write(f"========== Image ID: {image_id} ==========\n")
            result_file.write(f"Image Path: {image_path}\n")
            result_file.write(f"Prompt: {prompt}\n")
            result_file.write(f"Expected Answer: {answer}\n")

            # 处理图像
            image = load_image(image_path).resize((336, 336))
            image_tensor = process_images([image], image_processor, model.config).to(device, dtype=torch.float16)

            # Tokenize prompt
            input_ids = (
                tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
                .unsqueeze(0)
                .to(device)
            )
            
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor,
                    image_sizes=[(336, 336)],
                    max_new_tokens=100,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_attentions=True,
                    temperature=0.0,
                    top_k=50,
                    top_p=1 
                )

            output_text = tokenizer.decode(output_ids["sequences"][0], skip_special_tokens=True).strip()
            result_file.write(f"Generated Answer: {output_text}\n")

            # 计算 attention 权重
            aggregated_prompt_attention = []
            for i, layer in enumerate(output_ids["attentions"][0]):
                layer_attns = layer.squeeze(0)
                attns_per_head = layer_attns.mean(dim=0)
                cur = attns_per_head[:-1].cpu().clone()
                cur[1:, 0] = 0.
                cur[1:] = cur[1:] / cur[1:].sum(-1, keepdim=True)
                aggregated_prompt_attention.append(cur)
            aggregated_prompt_attention = torch.stack(aggregated_prompt_attention).mean(dim=0)

            llm_attn_matrix = heterogenous_stack(
                [torch.tensor([1])] + list(aggregated_prompt_attention) + list(map(aggregate_llm_attention, output_ids["attentions"]))
            )
            gamma_factor = 1
            enhanced_attn_m = np.power(llm_attn_matrix.numpy(), 1 / gamma_factor)
            vision_token_start = len(tokenizer(prompt.split("<image>")[0], return_tensors='pt')["input_ids"][0])
            vision_token_end = vision_token_start + model.get_vision_tower().num_patches
            overall_attn_weights_over_vis_tokens = [
                row[vision_token_start:vision_token_end].sum().item()
                for row, token in zip(llm_attn_matrix[vision_token_start:], output_ids["sequences"][0].tolist())
            ]

            # 写入 Attention 权重
            result_file.write(f"Overall Attention Weights: {overall_attn_weights_over_vis_tokens}\n")

            # 解码 token
            bos_token_id = tokenizer.bos_token_id
            filtered_tokens = [token for token in output_ids["sequences"][0].tolist() if token != bos_token_id]
            decoded_tokens = [tokenizer.decode(token).strip() for token in filtered_tokens]
            result_file.write(f"Decoded Tokens: {decoded_tokens}\n")

            # 保存 JSON 结果
            result_entry = {
                "id": image_id,
                "image": f"{image_id}.png",
                "conversations": [
                    {
                        "from": "human",
                        "value": prompt
                    },
                    {
                        "from": "gpt",
                        "value": output_text
                    }
                ]
            }
            results_json.append(result_entry)

            # 添加每张图片结果的分隔符
            result_file.write(f"========== End of Image ID: {image_id} ==========\n\n")
        else:
            print(f"Image ID {image_id} not found in annotations.")
            result_file.write(f"========== Image ID {image_id} not found in annotations ==========\n\n")

# 将结果写入到 JSON 文件
with open("results.json", "w") as json_file:
    json.dump(results_json, json_file, indent=4)

print("Processing complete. Results saved to 'results.txt' and 'results.json'.")

# # 加载 annotations 文件
# with open("updated_annotation.json", "r") as f:
#     annotations = json.load(f)

# image_ids = ["000226"]  # 示例图片 ID 列表
# device = "cuda" if torch.cuda.is_available() else "cpu"

# results_json = []
# # 打开一个txt文件用于保存所有的结果
# with open("results.txt", "w") as result_file:
#     for image_id in image_ids:
#         # 获取 prompt, image_path, answer
#         prompt, image_path, answer = generate_prompt_for_image_id(annotations, image_id, system_template, conv_templates, model)

#         if prompt and image_path:
#             print(f"Processing image ID: {image_id}")

#             # 写入分隔符和图片文件名
#             result_file.write(f"========== Image ID: {image_id} ==========\n")
#             result_file.write(f"Image Path: {image_path}\n")
#             result_file.write(f"Prompt: {prompt}\n")
#             result_file.write(f"Expected Answer: {answer}\n")

#             # 处理图像
#             image = load_image(image_path).resize((336, 336))
#             image_tensor = process_images([image], image_processor, model.config).to(device, dtype=torch.float16)

#             # Tokenize prompt
#             input_ids = (
#                 tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
#                 .unsqueeze(0)
#                 .to(device)
#             )
            
#             with torch.inference_mode():
#                 output_ids = model.generate(
#                     input_ids,
#                     images=image_tensor,
#                     image_sizes=[(336, 336)],
#                     max_new_tokens=100,
#                     use_cache=True,
#                     return_dict_in_generate=True,
#                     output_attentions=True,
#                     temperature=0.0,     # Controls the randomness of predictions (lower for more deterministic)
#                     top_k=50,            # Limits sampling to top_k tokens (higher for more variety)
#                     top_p=1 
#                 )

#             output_text = tokenizer.decode(output_ids["sequences"][0], skip_special_tokens=True).strip()
#             result_file.write(f"Generated Answer: {output_text}\n")

#             # 计算 aggregated prompt attention
#             aggregated_prompt_attention = []
#             for i, layer in enumerate(output_ids["attentions"][0]):
#                 layer_attns = layer.squeeze(0)
#                 attns_per_head = layer_attns.mean(dim=0)
#                 cur = attns_per_head[:-1].cpu().clone()
#                 cur[1:, 0] = 0.
#                 cur[1:] = cur[1:] / cur[1:].sum(-1, keepdim=True)
#                 aggregated_prompt_attention.append(cur)
#             aggregated_prompt_attention = torch.stack(aggregated_prompt_attention).mean(dim=0)

#             # 计算 attention 矩阵和权重
#             llm_attn_matrix = heterogenous_stack(
#                 [torch.tensor([1])] + list(aggregated_prompt_attention) + list(map(aggregate_llm_attention, output_ids["attentions"]))
#             )
#             gamma_factor = 1
#             enhanced_attn_m = np.power(llm_attn_matrix.numpy(), 1 / gamma_factor)
#             input_token_len = model.get_vision_tower().num_patches + len(input_ids[0]) - 1 # -1 for the <image> token
#             vision_token_start = len(tokenizer(prompt.split("<image>")[0], return_tensors='pt')["input_ids"][0])# 6
#             vision_token_end = vision_token_start + model.get_vision_tower().num_patches # 582
#             output_token_len = len(output_ids["sequences"][0]) # 3
#             output_token_start = input_token_len - 1 # 656
#             output_token_end = input_token_len + output_token_len # 659
#             overall_attn_weights_over_vis_tokens = [
#                 row[vision_token_start:vision_token_end].sum().item()
#                 for row, token in zip(llm_attn_matrix[input_token_len:], output_ids["sequences"][0].tolist())
#             ]
#             result_file.write(f"Overall Attention Weights: {overall_attn_weights_over_vis_tokens}\n")

#             # 解码 token
#             bos_token_id = tokenizer.bos_token_id
#             filtered_tokens = [token for token in output_ids["sequences"][0].tolist() if token != bos_token_id]
#             decoded_tokens = [tokenizer.decode(token).strip() for token in filtered_tokens]
#             result_file.write(f"Decoded Tokens: {decoded_tokens}\n")

#             # # 绘制注意力趋势图
#             # fig, ax = plt.subplots(figsize=(20, 5))
#             # ax.plot(overall_attn_weights_over_vis_tokens)
#             # ax.set_xticks(range(len(overall_attn_weights_over_vis_tokens)))
#             # ax.set_xticklabels(decoded_tokens, rotation=75)
#             # ax.set_title(f"Attention Weights Trend for Image ID {image_id}")
#             # output_dir = "/p/myproject/MM-SpuBench/attention_weights_trend"
#             # fig.savefig(os.path.join(output_dir, f"attention_weights_trend_{image_id}.png"))
#             # plt.close(fig)

#             # 添加每张图片结果的分隔符
#             result_file.write(f"========== End of Image ID: {image_id} ==========\n\n")
#         else:
#             print(f"Image ID {image_id} not found in annotations.")
#             result_file.write(f"========== Image ID {image_id} not found in annotations ==========\n\n")

        
#             # 将结果保存到 JSON 格式
#             result_entry = {
#                 "id": image_id,
#                 "image": f"{image_id}.png",
#                 "conversations": [
#                     {
#                         "from": "human",
#                         "value": prompt
#                     },
#                     {
#                         "from": "gpt",
#                         "value": output_text
#                     }
#                 ]
#             }
#             results_json.append(result_entry)

# # 将结果写入到 JSON 文件
# with open("results.json", "w") as json_file:
#     json.dump(results_json, json_file, indent=4)

# print("Processing complete. Results saved to 'results.txt' and 'results.json'.")