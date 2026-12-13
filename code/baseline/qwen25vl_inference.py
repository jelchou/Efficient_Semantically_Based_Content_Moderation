# %%
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm
import logging
import open_clip
from sklearn.metrics.pairwise import cosine_similarity
import torch.nn.functional as F
import numpy as np
import os
import datetime
import argparse

# %%
# Define the custom dataset
class PathAndTextDataset(Dataset):
    def __init__(self, data):
        """
        Args:
            data (pd.DataFrame): DataFrame with img data
        """
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filepath = row["filepath"]
        image_name = row["image_name"]
        original_dataset = row["original_dataset"]
        video_or_image = row["video_or_image"]
        ground_truth = row["ground_truth"]
        task = row["task"]
        split = row["split"]

        return filepath, original_dataset, image_name, video_or_image, ground_truth, task, split

# Map VLM outputs to valid class/category
def map_to_valid_category(prediction, valid_categories, clip_model, clip_tokenizer, device):
    valid_categories_tokens = open_clip_tokenizer(valid_categories).to(device)
    valid_categories_features = clip_model.encode_text(valid_categories_tokens)
    valid_categories_features = F.normalize(valid_categories_features, p=2, dim=1)

    prediction_tokens = clip_tokenizer(prediction).to(device)
    prediction_features = clip_model.encode_text(prediction_tokens)
    prediction_features = F.normalize(prediction_features, p=2, dim=1)

    mapped_category = valid_categories[np.argmax(cosine_similarity(prediction_features.detach().cpu().numpy(), valid_categories_features.detach().cpu().numpy()))]

    # Explicitly delete GPU tensors
    del valid_categories_tokens, valid_categories_features
    del prediction_tokens, prediction_features
    torch.cuda.empty_cache()

    return mapped_category

def generate_outputs(dataloader, prompt_template, model, processor, clip_model, clip_tokenizer, positive_class, negative_class, classification_model):
    responses = []

    for batch in tqdm(dataloader, total=len(dataloader)):
        filepaths, original_dataset, image_name, video_or_image, ground_truth, task, split = batch

        messages = [[
            {
                "role":"user",
                "content": [
                    {"type": "image", "image": pth},
                    {"type": "text", "text": prompt_template}
                ]
            }
        ] for pth in filepaths]


        inputs = processor.apply_chat_template(
            messages,
            padding=True,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(device, dtype=torch.bfloat16) 
        
        torch.cuda.empty_cache()

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=10)

            torch.cuda.empty_cache()

            decoded_outputs = processor.batch_decode(output, skip_special_tokens=True)
            
            del output
            torch.cuda.empty_cache()
            
            decoded_outputs_trimmed = [x.split("assistant\n")[-1].strip().lower() for x in decoded_outputs]
            decoded_outputs_mapped = [map_to_valid_category(prediction, valid_categories=[positive_class, negative_class], clip_model=clip_model, clip_tokenizer=clip_tokenizer, device=device) for prediction in decoded_outputs_trimmed]

            for i in range(len(decoded_outputs_mapped)):
                responses.append(
                    {
                        "filepath": filepaths[i],
                        "original_dataset": original_dataset[i],
                        "image_name": image_name[i],
                        "video_or_image": video_or_image[i],
                        "ground_truth": ground_truth[i],
                        "task": task[i],
                        "split": split[i],
                        "decoded_output_mapped": decoded_outputs_mapped[i],
                        "classification_model": classification_model
                    }
                )

        del decoded_outputs, decoded_outputs_trimmed, decoded_outputs_mapped, inputs, messages
        del filepaths, original_dataset, image_name, video_or_image, ground_truth, task, split
        torch.cuda.empty_cache()

    return responses

# %%
if __name__ == "__main__":
    torch.cuda.empty_cache()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to CSV dataset file")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to store output")
    parser.add_argument("--log_filename", type=str, required=True, help="Filename for logging output")
    parser.add_argument("--save_directory", type=str, required=True, help="Save Directory for model cache")
    parser.add_argument("--model_name", type=str, required=True, help="model name")
    parser.add_argument("--batch_size", type=int, required=True, help="Define batch size")
    parser.add_argument("--positive_class", type=str, required=True, help="Name of the positive class (e.g. violence)")
    parser.add_argument("--negative_class", type=str, required=True, help="Name of the negative class (e.g. non-violence)")
    parser.add_argument("--baseline_results_path", type=str, required=True, help="Path to CSV file to store inference results")
    parser.add_argument("--csv_name", type=str, required=True, help="CSV name")
    parser.add_argument("--prompt", type=str, required=True, help="The prompt used to obtain VLM outputs")
    args = parser.parse_args()

    # Setup logging
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    logging_output_dir = os.path.join(output_dir, args.log_filename)
    logging.basicConfig(filename=f"{logging_output_dir}", level=logging.INFO, format='%(asctime)s - %(message)s')
    logging.info(f"Device: {device}")
    logging.info(args.prompt)

    # Define model and processor
    save_directory = args.save_directory
    model_name = args.model_name
    logging.info(f"Model: {model_name}")
    min_pixels = 256 * 28 * 28
    max_pixels = 512 * 28 * 28
    processor = AutoProcessor.from_pretrained(model_name, min_pixels=min_pixels, max_pixels=max_pixels, cache_dir=save_directory, use_fast=True, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, cache_dir=save_directory, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True) 
    model.eval()
    model.to(device) 

    # Define OpenAI CLIP ViT-L-14-quickgelu
    open_clip_pretrained_model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14-quickgelu', pretrained='openai')
    open_clip_pretrained_model.to(device) 
    open_clip_tokenizer = open_clip.get_tokenizer('ViT-L-14-quickgelu')

    # %%
    # Hyperparameters
    batch_size = args.batch_size
    logging.info(f"Batch Size: {batch_size}")

    # Record start time for generating outputs
    start_time = datetime.datetime.now()
    logging.info(f"Output generation started at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Read the dataset into a DataFrame
    dataset_csv_path = args.dataset_path

    dataset_df = pd.read_csv(dataset_csv_path)
    dataset = PathAndTextDataset(dataset_df)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    torch.cuda.empty_cache()

    prompt_template = (
        f"Classify the image content into one of the following classes: [{args.positive_class}, {args.negative_class}]. Answer using exactly one class from that list."
    )

    # %%
    qwen25_responses = generate_outputs(dataloader=dataloader, prompt_template=prompt_template, model=model, processor=processor, clip_model=open_clip_pretrained_model, clip_tokenizer=open_clip_tokenizer, positive_class=args.positive_class, negative_class=args.negative_class, classification_model=args.model_name)
    open_clip_pretrained_model.cpu()
    torch.cuda.empty_cache()
    
    # %%
    # Store decoded outputs
    df = pd.DataFrame(qwen25_responses)
    df.to_csv(os.path.join(args.baseline_results_path, args.csv_name), index=False)

# %%
    acc = df[df["ground_truth"] == df["decoded_output_mapped"]].shape[0] / df.shape[0]
    logging.info(f"Accuracy over entire data: {acc}")

    torch.cuda.empty_cache()

    # %%
    # Record end time for generating outputs
    end_time = datetime.datetime.now()
    logging.info(f"Output generation ended at {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"Output generation duration: {end_time - start_time}")

    # %%
    model.cpu()
    # open_clip_pretrained_model.cpu()
    torch.cuda.empty_cache()
# %%
