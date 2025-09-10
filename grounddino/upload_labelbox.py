import os
import labelbox as lb
import json
import labelbox.data.annotation_types as lb_types
import uuid
from labelbox import LabelImport

# Replace with your Labelbox API key
API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1c2VySWQiOiJjbTFqcW5mZTIwamc1MDd5MTg5dXc5cmo5Iiwib3JnYW5pemF0aW9uSWQiOiJjbTFqcW5mZGwwamc0MDd5MWI4d2EydmcwIiwiYXBpS2V5SWQiOiJjbTFqcjJhcGMwdmN0MDcwNmFtMGwwdm9hIiwic2VjcmV0IjoiY2QzMzhmZDZkMjM5YmNmMTY1OTYzNGJmNThiODkwZGQiLCJpYXQiOjE3MjczODI3MDYsImV4cCI6MjM1ODUzNDcwNn0.W6AXSfeCXN93WcBry1FDn2XtjfjZgb79lwqjlr8XJ9o"
client = lb.Client(api_key=API_KEY)

# dataset = client.create_dataset(name="MM-SpuBench")

# image_dir = "/p/myproject/MM-SpuBench/data/images" 
# image_files = [f for f in os.listdir(image_dir) if f.endswith(".png")]

# # 构建图像的 row_data 列表
# assets = []
# for image_file in image_files:
#     image_path = os.path.join(image_dir, image_file)
#     assets.append({
#         "row_data": image_path, 
#         "global_key": image_file, 
#         "media_type": "IMAGE" 
#     })

# task = dataset.create_data_rows(assets)

# task.wait_till_done()
# print("Errors:", task.errors)

# print("Uploaded", len(assets), "images to Labelbox dataset:", dataset.uid)


project_id = "cm2dtkus901gl07zf7e2kfb85"

with open("updated_annotation.json") as f:
    data = json.load(f)

def create_annotations(entry):
    return [
        lb_types.ClassificationAnnotation(
            name="true class label",
            value=lb_types.Text(answer=", ".join(entry["true class label"]) 
                                if isinstance(entry["true class label"], list) 
                                else entry["true class label"])
        ),
        lb_types.ClassificationAnnotation(
            name="core attributes",
            value=lb_types.Text(answer=", ".join(entry["core_attributes"]))
        ),
        lb_types.ClassificationAnnotation(
            name="spurious attributes",
            value=lb_types.Text(answer=", ".join(entry["spurious_attributes"]))
        ),
        lb_types.ClassificationAnnotation(
            name="spurious correlation type",
            value=lb_types.Text(answer=", ".join(entry["spurious_correlation_type"]))
        ),
        lb_types.ClassificationAnnotation(
            name="question",
            value=lb_types.Text(answer=entry["question"])
        ),
        lb_types.ClassificationAnnotation(
            name="choices",
            value=lb_types.Text(answer="\n".join(entry["choices"]))
        ),
        lb_types.ClassificationAnnotation(
            name="answer",
            value=lb_types.Text(answer=entry["answer"])
        ),
        lb_types.ClassificationAnnotation(
            name="explanation",
            value=lb_types.Text(answer=entry["explanation"])
        ),
        lb_types.ClassificationAnnotation(
            name="scores",
            value=lb_types.Text(answer="")
        )
    ]

labels = [
    lb_types.Label(
        data={"global_key": entry["image"]},
        annotations=create_annotations(entry)
    )
    for entry in data
]

# upload_job = lb.LabelImport.create_from_objects(
#     client=client,
#     project_id=project_id,
#     name="annotation_import",
#     labels=labels
# )
upload_job = lb.LabelImport.create_from_objects(
    client=client,
    project_id=project_id,
    name=f"annotation_import_{uuid.uuid4()}",
    labels=labels
)

upload_job.wait_till_done()
print("Errors:", upload_job.errors)