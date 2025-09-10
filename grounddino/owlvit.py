import os
os.environ["HF_HOME"] = "/p/myproject/huggingface_cache"
from transformers import OwlViTProcessor, OwlViTForObjectDetection
import torch
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

model_name = "google/owlvit-base-patch32"
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading model and processor...")
model = OwlViTForObjectDetection.from_pretrained(model_name).to(device)
processor = OwlViTProcessor.from_pretrained(model_name)

image_dir = "./data/images"
output_dir = "./data/output_images"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def preprocess_image(image_path):
    image = Image.open(image_path)
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    return image

def run_inference(image_path, model, processor, output_dir):
    image = preprocess_image(image_path)

    # # caption
    # text_queries = [["a photo of a cat", "a photo of a dog"]]
    # inputs = processor(text=text_queries, images=image, return_tensors="pt").to(device)
    
    # no caption
    text_queries = [["object"]] 
    inputs = processor(text=text_queries, images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]]) 
    results = processor.post_process(outputs=outputs, target_sizes=target_sizes)

    boxes, scores, labels = results[0]["boxes"], results[0]["scores"], results[0]["labels"]

    fig, ax = plt.subplots(1)
    ax.imshow(image)

    for box, score, label in zip(boxes, scores, labels):
        if score > 0.5: 
            box = box.cpu().numpy()
            rect = patches.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], linewidth=2, edgecolor='r', facecolor='none')
            ax.add_patch(rect)
            plt.text(box[0], box[1], f'{processor.tokenizer.decode([label])}: {score:.2f}', color='white', fontsize=12, bbox=dict(facecolor='red', alpha=0.5))

    plt.axis('off')

    output_image_path = os.path.join(output_dir, os.path.basename(image_path))
    plt.savefig(output_image_path, bbox_inches='tight')
    plt.close(fig)

print(f"Processing images in {image_dir}...")
for image_file in os.listdir(image_dir):
    if image_file.endswith(".png") or image_file.endswith(".jpg"):
        image_path = os.path.join(image_dir, image_file)
        print(f"Processing {image_file}...")
        run_inference(image_path, model, processor, output_dir)

print("Inference completed!")
