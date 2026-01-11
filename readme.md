# MM-CoT: A Benchmark for Probing Visual Chain-of-Thought Reasoning in Multimodal Models
[📄 Paper](https://arxiv.org/pdf/2512.08228)

## **📋 Table of Contents**

* [Overview](#overview)  
* [Project Structure](#project-structure)  
* [Dataset Examples](#dataset-examples)  
* [Evaluation & Metrics](#evaluation--metrics)  
* [Data Generation Pipeline](#data-generation-pipeline)  
* [Citation](#citation)

## **Overview**

MM-CoT reframes multimodal Chain-of-Thought reasoning as a **discriminative verification task**, rather than open-ended explanation generation.

Each instance presents an image or video together with multiple candidate event chains following a structured **A → B → C** format: an initiating condition, a visually grounded intermediate step, and a logically entailed outcome. 
Exactly one chain satisfies two orthogonal constraints:

- **Visual Consistency:** every step must be supported by observable visual evidence;  
- **Logical Coherence:** causal and temporal transitions must be physically and commonsensically valid.

The remaining candidates are **adversarial distractors**, each violating *only one* of these constraints while remaining linguistically plausible. This prevents shortcut exploitation and forces genuine visual-and-causal verification.

MM-CoT contains **5,616 image-based** and **2,100 video-based** reasoning instances, with increasing difficulty controlled by the number and type of distractors. 
Extensive evaluations show that even state-of-the-art VLMs struggle under this verification paradigm, and performance on MM-CoT exhibits low correlation with existing benchmarks—indicating that it captures a previously under-assessed dimension of multimodal reasoning.

This repository provides the full pipeline for:
- dataset construction and annotation,
- adversarial filtering and quality control,
- and standardized evaluation of multimodal models under the MM-CoT setting.


## **Project Structure**
```
MM-CoT/
├── data_pipeline/                # Data Annotation & Preprocessing Scripts
│   ├── image/                    # Image Data Generation
│   │   ├── image_together_api_generate.py    # API-based Qwen annotation
│   │   ├── image_local_qwen_generate.py  # Local Qwen annotation
│   │   ├── image_openrouter_api_generate.py # OpenRouter API annotation
│   │   ├── api_data_filter.py            # API-based data filtering
│   │   ├── local_data_filter.py          # Local data filtering
│   │   ├── answer_order_correction.py    # Answer order correction
│   │   └── dataset_shuffle.py            # Data shuffling (Set_B/Set_C)
│   └── video/                    # Video Data Generation
│       ├── video_qwen_annotate.py        # Video annotation
│       └── video_annotation_filter.py    # Video filtering
├── evaluation/                   # Model Evaluation and Metrics Calculation
│   ├── image_vlm_openrouter_eval.py # Image VLM evaluation 
│   ├── video_vlm_together_eval.py   # Video VLM evaluation 
│   ├── video_vlm_openrouter_eval.py # Video VLM evaluation 
│   ├── image_compute_metrics.py     # Accuracy calculation for images 
│   └── video_compute_metrics.py     # Accuracy calculation for videos 
├── data/                         # Annotations and media
├── requirements.txt              # Python dependencies 
└── README.md                     # Project documentation
```

## **Dataset Examples**

The benchmark evaluates models on causal questions derived from visual inputs.

![image_sample](./assets/image_sample.png)

![video_sample](./assets/video_sample.png)

*Note: Full dataset will be available on HuggingFace soon.*

## **Evaluation & Metrics**

This section covers how to evaluate multimodal models and calculate accuracy on the MM-CoT benchmark.

### **1\. Image Evaluation**

To evaluate a model on the image dataset, run the evaluation script followed by the metrics calculator.

**Run Inference:**

```
python evaluation/image_vlm_openrouter_eval.py \
  --model-name google/gemini-2.5-pro \
  --api-key YOUR_OPENROUTER_KEY \
  --input-path ./data/img_data_5615.json \
  --image-dir ./data/images \
  --output-path your_model_image_results.jsonl
```

**Compute Accuracy:**

```
  python evaluation/image_compute_metrics.py \
    --input ./your_model_image_results.jsonl
```

### **2\. Video Evaluation**

To evaluate a model on the video dataset, choose your preferred API provider and then run the metrics calculator.

**Run Inference (Together API):**

```
  python evaluation/video_vlm_together_eval.py \
    --model-name Qwen/Qwen2.5-VL-72B-Instruct \
    --api-key YOUR_TOGETHER_KEY \
    --input-path ./data/video_data_2100.json \
    --video-dir ./data/videos \
    --output-path your_model_video_results.json
```

**Run Inference (OpenRouter API):**

```
  python evaluation/video_vlm_openrouter_eval.py \
    --model-name anthropic/claude-sonnet-4 \
    --api-key YOUR_OPENROUTER_KEY \
    --input-path ./data/video_data_2100.json \
    --video-dir ./data/videos \
    --output-path your_model_video_results.json
```

**Compute Accuracy:**

```
  python evaluation/video_compute_metrics.py \
    --input ./your_model_video_results.json
```


## **Data Generation Pipeline**

This section covers the workflow for dataset annotation, filtering, and preprocessing.

### **Image Data Pipeline Workflow**

#### **Step 1: Prepare Images**

Download the [**Flickr30k**](https://huggingface.co/datasets/nlphuji/flickr30k) dataset as the source material. Ensure video paths are correctly configured in the scripts.

#### **Step 2: Run Annotation**

Select the appropriate annotation script based on your environment:

* **Together API run:**  
```
  python data_pipeline/image/image_together_api_generate.py \
    --api-keys-file ./together_api.txt \
    --input-folder /path/to/flickr30k \
    --output-json ./results_flickr30k_raw.json
```

* **OpenRouter API run:**  
```
  python data_pipeline/image/image_openrouter_api_generate.py \
    --api-keys-file ./openrouter_api.txt \
    --input-folder /path/to/flickr30k \
    --output-json ./results_flickr30k_raw.json
```

* **Local Qwen run:** 
``` 
  python data_pipeline/image/image_local_qwen_generate.py \
    --input-folder /path/to/flickr30k \
    --output-json ./results_flickr30k_raw.json
```

#### **Step 3: Optimize and Filter Data**

Run these scripts to filter low-quality generated data and optimize the dataset structure.

* **API-based filtering:**  
```
  python data_pipeline/image/api_data_filter.py \
    --input-file ./results_flickr30k_raw.json \
    --output-file ./results_flickr30k_filtered.json \
    --api-keys-file ./api_keys.txt \
    --quality-threshold 4.0 \
    --timeout 60
```

* **Local filtering:**  
```
  python data_pipeline/image/local_data_filter.py \
    --input-file ./results_flickr30k_raw.json \
    --output-file ./results_flickr30k_filtered.json \
    --quality-threshold 4.0
```

#### **Step 4: Correct Answer Order**

Adjust the internal order of right_answer in the data to prevent formatting issues.
```
  python data_pipeline/image/answer_order_correction.py \
    --input-file ./results_flickr30k_filtered.json \
    --output-file ./results_flickr30k_corrected.json
```

#### **Step 5: Shuffle Sets**

Randomize the internal order of Set\_B and Set\_C to ensure robust evaluation (preventing position bias).
```
  python data_pipeline/image/dataset_shuffle.py \
    --input-file ./results_flickr30k_corrected.json \
    --output-file ./results_flickr30k_shuffled.json
```

### **Video Data Pipeline Workflow**

#### **Step 1: Prepare Videos**

Download the [**ShareGPT4Video**](https://huggingface.co/datasets/ShareGPT4Video/ShareGPT4Video) dataset as the source material. Ensure video paths are correctly configured in the scripts.

#### **Step 2: Annotate Videos**

Use a locally deployed Qwen model to generate causal annotations for the videos.

```
  python evaluation/video_qwen_annotate.py \
    --video-root /path/to/ShareGPT4Video/zip_folder \
    --input-json /path/to/ShareGPT4Video/sharegpt4video_40k.jsonl \
    --output-json ./annotated_sharegpt4video_40k.json
```

#### **Step 3: Optimize and Filter**

Use the Qwen model to filter annotated videos to maintain high relevance and quality.

```
  python evaluation/video_annotation_filter.py \
    --video-root /path/to/ShareGPT4Video/zip_folder \
    --input-json ./annotated_sharegpt4video_40k.json \
    --filtered-output-json ./filtered_annotated_sharegpt4video_40k.json \
    --rejected-output-json ./rejected_annotated_sharegpt4video_40k.json
```

## **Citation**

If you find this work useful, please cite our paper:

```bibtex
@misc{zhang2025mmcotabenchmarkprobingvisual,
      title={MM-CoT:A Benchmark for Probing Visual Chain-of-Thought Reasoning in Multimodal Models}, 
      author={Jusheng Zhang and Kaitong Cai and Xiaoyang Guo and Sidi Liu and Qinhan Lv and Ruiqi Chen and Jing Yang and Yijia Fan and Xiaofei Sun and Jian Wang and Ziliang Chen and Liang Lin and Keze Wang},
      year={2025},
      eprint={2512.08228},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.08228}, 
}
```
