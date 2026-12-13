# %%
"""
Perform CLIP classifications, evaluated against ground truth labels, on a full dataset (i.e., training, validation, and test sets combined).
The custom Dataset class assumes the data contains filepaths to images and ground truth labels. This can also be adjusted as needed.
Postive class and negative class strings passed through script arguments will be used in category_list such that clip_prompts = [f"a photo of {category}" for category in category_list].
Therefore, if the positive class is specified as "sexual", and the negative class as "non-sexual", the prompts used will be "a photo of sexual" and "a photo of non-sexual".
Modify as needed (e.g. "a photo of sexual content", etc.).
"""
import open_clip
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import logging
from PIL import Image
import torch.nn.functional as F
import datetime 
import argparse

# %%
class PathAndTextDataset(Dataset):
    def __init__(self, data, add_content_suffix):
        """
        Args:
            data (pd.DataFrame)
        """
        self.data = data
        self.add_content_suffix = add_content_suffix
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filepath = row["filepath"]
        original_dataset = row["original_dataset"]
        image_name = row["image_name"]
        video_or_image = row["video_or_image"]
        ground_truth = row["ground_truth"]
        task = row["task"]
        split = row["split"]

        if self.add_content_suffix == True:
            text = f"a photo of {ground_truth} content"  
        else:
            text = f"a photo of {ground_truth}"
        
        return filepath, original_dataset, image_name, video_or_image, ground_truth, task, split, text

# %%
"""
Inference where the prediction for each image is assigned by computing the cosine similarity bewteen an image and all categories.
CSV of results are stored.
"""
def inference_all_categories(model, preprocess, tokenizer, test_dataloader, category_list, csv_path, classification_model):
    clip_prompts = [f"a photo of {category}" for category in category_list]
    clip_prompts_tokenized = tokenizer(clip_prompts).to(device)
    clip_prompts_text_features = model.encode_text(clip_prompts_tokenized)
    clip_prompts_text_features = F.normalize(clip_prompts_text_features, p=2, dim=1)

    total_correct = 0
    total_samples = 0
    all_correctness = []

    csv_data = []

    for batch in tqdm(test_dataloader, total=len(test_dataloader)):
        filepaths, original_dataset, image_name, video_or_image, ground_truth, task, split, texts = batch

        images = [preprocess(Image.open(pth).convert("RGB")) for pth in filepaths]
        image_batch = torch.stack(images).to(device)
        image_features = model.encode_image(image_batch)
        image_features = F.normalize(image_features, p=2, dim=1)
        
        logits = torch.matmul(image_features, clip_prompts_text_features.T)

        labels = torch.tensor([clip_prompts.index(text) for text in texts]).to(device)
        predictions = torch.argmax(logits, dim=1)

        # Convert prediction index to actual text prompt string
        predicted_prompts = [clip_prompts[p.item()] for p in predictions]

        correctness = np.array([1 if pred == truth else 0 for pred,truth in zip([clip_prompts[x] for x in predictions], texts)])
        total_correct += np.sum(correctness)
        total_samples += len(filepaths)

        # Store rows into csv_data
        for i in range(len(filepaths)):
            csv_data.append({
                "filepath": filepaths[i],
                "original_dataset": original_dataset[i],
                "image_name": image_name[i],
                "video_or_image": video_or_image[i],
                "ground_truth": ground_truth[i],
                "ground_truth_template": texts[i],
                "predicted_label": predicted_prompts[i],
                "task": task[i],
                "split": split[i],
                "classification_model": classification_model
            })

        torch.cuda.empty_cache()

    all_correctness.extend(correctness)

    # Compute final metrics
    accuracy = total_correct / total_samples

    # Make DataFrame + write CSV
    df = pd.DataFrame(csv_data)
    df.to_csv(csv_path, index=False)
    logging.info(f"Saved inference CSV to: {csv_path}")

    # Print results
    logging.info(f"Final Accuracy: {accuracy:.4f}")

    return {"accuracy": accuracy, "correctness_list": all_correctness, "results_df": df}

# %%
if __name__ == "__main__":
    torch.cuda.empty_cache()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to CSV dataset file")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to store output")
    parser.add_argument("--log_filename", type=str, required=True, help="Filename for logging output")
    parser.add_argument("--batch_size", type=int, required=True, help="Define batch size")
    parser.add_argument("--positive_class", type=str, required=True, help="Name of the positive class (e.g. violence)")
    parser.add_argument("--negative_class", type=str, required=True, help="Name of the negative class (e.g. non-violence)")
    parser.add_argument("--add_content_suffix", action='store_true', help="Whether to add 'content' suffix to class names in custom Dataset")
    parser.add_argument("--baseline_results_path", type=str, required=True, help="Path to CSV file to store inference results")
    parser.add_argument("--csv_name", type=str, required=True, help="CSV name")
    args = parser.parse_args()

    # Setup logging
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    logging_output_dir = os.path.join(output_dir, args.log_filename)
    logging.basicConfig(filename=logging_output_dir, level=logging.INFO, format='%(asctime)s - %(message)s')
    logging.info(f"Device: {device}")

    # Specify batch size
    batch_size = args.batch_size
    logging.info(f"Batch Size: {batch_size}")

    # Specify CLIP model variants to perform inference with
    model_names = [
        ('ViT-L-14-quickgelu', 'openai'),
        ('ViT-L-14-quickgelu', 'metaclip_400m'),
        ('ViT-L-14-quickgelu', 'dfn2b'),
        ('ViT-H-14', 'laion2b_s32b_b79k')
    ]

    # Path to Dataset CSV file
    dataset_csv_path = args.dataset_path

    # For each model specification, perform inference on the dataset from the provided CSV file
    for model_specification in model_names:
        # Specify Model
        model_name = model_specification[0]
        pretrained_name = model_specification[1]

        # Initialize the preprocess and tokenizer
        pretrained_model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained_name)
        tokenizer = open_clip.get_tokenizer(model_name)
        logging.info(f"Pretrained model: {model_name}")
        logging.info(f"Pretrained name: {pretrained_name}")

        # Set pretrained model to eval mode
        pretrained_model.to(device)
        pretrained_model.eval()

        accuracies = []

        # Running the model in eval mode makes zero-shot inference effectively deterministic, so only one round is needed
        for k in range(1): 
            torch.cuda.empty_cache()

            # Record start time
            round_start_time = datetime.datetime.now()
            logging.info(f"Round {k+1} started at {round_start_time.strftime('%Y-%m-%d %H:%M:%S')}")

            # Load and Shuffle the Data, although shuffling is not strictly necessary here since no training is occurring
            dataset_df = pd.read_csv(dataset_csv_path)

            dataset = PathAndTextDataset(dataset_df, args.add_content_suffix)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

            # Run inference on entire set
            inference_all_categories_outputs = inference_all_categories(pretrained_model, preprocess, tokenizer, dataloader, category_list=[args.positive_class, args.negative_class], csv_path=f"{args.baseline_results_path}/clip_{model_name}_{pretrained_name}_{args.csv_name}", classification_model=pretrained_name)

            # Retrieve performance metrics (accuracy)
            pretrained_model_all_categories_accuracy, pretrained_model_all_categories_all_correctness = inference_all_categories_outputs["accuracy"], inference_all_categories_outputs["correctness_list"]
            acc = round(pretrained_model_all_categories_accuracy,3)
            logging.info(f"Round {k+1} accuracy of {model_name}({pretrained_name}) on all categories: {acc}")
            accuracies.append(acc)

            # Report round end time
            round_end_time = datetime.datetime.now()
            logging.info(f"Round {k+1} ended at {round_end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            logging.info(f"Round {k+1} Duration: {round_end_time - round_start_time}")

        # Report average accuracy of current model after all rounds of inference
        avg_acc = round(np.mean(accuracies),4)
        logging.info(f"Average Accuracy of {model_name}({pretrained_name}) on all categories: {avg_acc}")
        logging.info("")
        
        # Return to CPU after all rounds of inference
        pretrained_model.cpu()

        # Delete variables after all rounds of inference
        del avg_acc, accuracies, acc, dataloader, dataset, dataset_df, pretrained_model, _, preprocess, tokenizer, inference_all_categories_outputs, pretrained_model_all_categories_accuracy, pretrained_model_all_categories_all_correctness
        torch.cuda.empty_cache()
