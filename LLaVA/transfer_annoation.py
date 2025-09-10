# import json

# with open('updated_annotation.json', 'r') as f:
#     data = json.load(f)

# path_prefix = "/p/myproject/MM-SpuBench/data/images/"

# converted_annotations = []
# for item in data:
#     image_name = item["image"] 
#     external_id = f"{path_prefix}{image_name}" 

#     converted_item = {
#         "uuid": item["image"].split(".")[0], 
#         "data_row": {
#             "external_id": external_id 
#         },
#         "annotations": [
#             {
#                 "name": "true class label",
#                 "value": item["true class label"]
#             }
#         ],
#         "metadata": {
#             "core_attributes": item.get("core_attributes", []),
#             "spurious_attributes": item.get("spurious_attributes", []),
#             "spurious_correlation_type": item.get("spurious_correlation_type", []),
#             "question": item.get("question", ""),
#             "choices": item.get("choices", []),
#             "answer": item.get("answer", ""),
#             "explanation": item.get("explanation", "")
#         }
#     }
#     converted_annotations.append(converted_item)

# with open('converted_annotations.json', 'w') as f:
#     json.dump(converted_annotations, f, indent=4)

# print("completed")

import json

with open('updated_annotation.json', 'r') as f:
    annotations = json.load(f)

converted_annotations = []

for annotation in annotations:
    converted_annotation = {
        "dataRow": {
            "globalKey": annotation["image"]  
        },
        "annotations": [
            {
                "name": "true class label",
                "value": annotation["true class label"]
            },
            {
                "name": "core attributes",
                "value": ", ".join(annotation["core_attributes"])  
            },
            {
                "name": "spurious attributes",
                "value": ", ".join(annotation["spurious_attributes"])
            },
            {
                "name": "spurious correlation type",
                "value": ", ".join(annotation["spurious_correlation_type"])
            },
            {
                "name": "question",
                "value": annotation["question"]
            },
            {
                "name": "choices",
                "value": "\n".join(annotation["choices"])  
            },
            {
                "name": "answer",
                "value": annotation["answer"]
            },
            {
                "name": "explanation",
                "value": annotation["explanation"]
            }
        ]
    }
    converted_annotations.append(converted_annotation)

with open('converted_annotations1.json', 'w') as f:
    json.dump(converted_annotations, f, indent=4)

print("Annotation JSON 转换完成！")