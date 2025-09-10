from datasets import load_dataset
from PIL import Image
import matplotlib.pyplot as plt
import json

dataset = load_dataset("mmbench/MM-SpuBench")
# {'train': [{'filename': '/u/zbz4gu/.cache/huggingface/datasets/mmbench___mm-spu_bench/default/0.0.0/fd2bd78eee2ef1a78a3d49658ef49cdcf7192e97/mm-spu_bench-train.arrow'}]}
# print(dataset.cache_files)

# Check the available splits-train
print("Available dataset splits:", dataset.keys())
# 2400
print("Number of items in 'train' split:", len(dataset['train']))
# Check the structure of the features in the 'train' split
# 'image': Image(mode=None, decode=True, id=None)}
print("Feature structure of 'train' split:", dataset['train'].features)

# # Access the first image in the dataset
# first_image = dataset['train'][0]['image']
# plt.imshow(first_image)
# plt.axis('off')
# plt.show()

# 指定 dataset_info.json 的路径
json_file_path = '/u/zbz4gu/.cache/huggingface/datasets/mmbench___mm-spu_bench/default/0.0.0/fd2bd78eee2ef1a78a3d49658ef49cdcf7192e97/dataset_info.json'

# 读取并解析 JSON 文件
with open(json_file_path, 'r') as f:
    dataset_info = json.load(f)

# 打印文件内容
print(json.dumps(dataset_info, indent=4))