import os
os.environ["HF_HOME"] = "/p/myproject/huggingface_cache"
import torch
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# Set model ID and device
model_id = "IDEA-Research/grounding-dino-base"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load processor and model
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

# Set input and output paths
# image_dir = "/p/myproject/MM-SpuBench/data/images/"  # Local image directory
image_path = "/p/myproject/MM-SpuBench/data/images/000726.png"
output_dir = "/p/myproject/MM-SpuBench/data/output_images/"  # Directory to save annotated images
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Image preprocessing function
def preprocess_image(image_path):
    image = Image.open(image_path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image

# Inference function
def run_inference(image_path, model, processor, output_dir):
    image = preprocess_image(image_path)

    # Set text query
    text = "object"  # Modify as needed

    # Process input
    inputs = processor(images=image, text=text, return_tensors="pt").to(device)

    # Inference
    with torch.no_grad():
        outputs = model(**inputs)

    # Post-process to get detection results
    results = processor.post_process_grounded_object_detection(
        outputs=outputs,
        input_ids=inputs.input_ids,
        box_threshold=0.08,
        text_threshold=0.08,
        target_sizes=[image.size[::-1]]
    )

    boxes, scores, labels = results[0]["boxes"], results[0]["scores"], results[0]["labels"]
    
    print(f"检测到 {len(boxes)} 个物体")
    for box, score, label in zip(boxes, scores, labels):
        print(f"框: {box}, 得分: {score}, 标签: {label}")

    # # Plot bounding boxes
    # fig, ax = plt.subplots(1)
    # ax.imshow(image)

    # for box, score in zip(boxes, scores):
    #     if score > 0.15:  # Set score threshold
    #         box = box.cpu().numpy()
    #         rect = patches.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], linewidth=2, edgecolor='r', facecolor='none')
    #         ax.add_patch(rect)
    #         plt.text(box[0], box[1], f'Score: {score:.2f}', color='white', fontsize=12, bbox=dict(facecolor='red', alpha=0.5))

    # plt.axis('off')

    # Plot bounding boxes (use different colors for overlapping boxes)
    fig, ax = plt.subplots(1)
    ax.imshow(image)

    colors = ['r', 'b', 'g', 'y']  # Define some colors to distinguish boxes

    for i, (box, score) in enumerate(zip(boxes, scores)):
        if score > 0.08:  # Adjust the score threshold as needed
            box = box.cpu().numpy()
            color = colors[i % len(colors)]  # Cycle through different colors
            rect = patches.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], linewidth=2, edgecolor=color, facecolor='none')
            ax.add_patch(rect)
            plt.text(box[0], box[1], f'Score: {score:.2f}', color='white', fontsize=12, bbox=dict(facecolor=color, alpha=0.5))

    plt.axis('off')

    # Save output image
    output_image_path = os.path.join(output_dir, os.path.basename(image_path))
    plt.savefig(output_image_path, bbox_inches='tight')
    plt.close(fig)

# # Process multiple images
# print(f"Processing images in {image_dir}...")
# for image_file in os.listdir(image_dir):
#     if image_file.endswith(".png") or image_file.endswith(".jpg"):
#         image_path = os.path.join(image_dir, image_file)
#         print(f"Processing {image_file}...")
#         run_inference(image_path, model, processor, output_dir)

# Process the specific image
print(f"Processing image {image_path}...")
run_inference(image_path, model, processor, output_dir)

print("Inference completed!")