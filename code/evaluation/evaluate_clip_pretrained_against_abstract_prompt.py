# %%
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np 
import pandas as pd 
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader 
import os
from sklearn.preprocessing import normalize
from tqdm import tqdm
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
import logging
import open_clip
import chardet
import argparse


"""
Custom Dataset, takes data dataframe and returns image absolute paths and corresponding text/label.
"""
class PathAndTextDataset(Dataset):
    def __init__(self, data, text_column, positive_class, negative_class, mapped_positive_class_prompt, mapped_negative_class_prompt):
        """
        Args:
            data (pd.DataFrame)
            text_column (str): the column name with the text values to train on
        """
        self.data = data
        self.text_column = text_column
        self.positive_class = positive_class
        self.negative_class = negative_class
        self.mapped_positive_class_prompt = mapped_positive_class_prompt
        self.mapped_negative_class_prompt = mapped_negative_class_prompt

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
        class_string = row[self.text_column]

        mapping = {self.positive_class: self.mapped_positive_class_prompt, self.negative_class: self.mapped_negative_class_prompt}

        text = mapping[class_string]
        return filepath, original_dataset, image_name, video_or_image, ground_truth, task, split, text

"""
Initialize model of choice.
Returns pre-traiend model, preprocess, and tokenizer.
"""
def initialize_model_and_tokenizer(architecture='ViT-L-14-quickgelu', pretrained_name='dfn2b'):
    logging.info(f"Model: {architecture}({pretrained_name})")
    open_clip_pretrained_model, _, preprocess = open_clip.create_model_and_transforms(architecture, pretrained=pretrained_name)
    open_clip_pretrained_model.to(device)

    # Freeze all model parameters except the last projection layer
    for name, param in open_clip_pretrained_model.named_parameters():
        if "proj" not in name: # Keep projection layers trainable
            param.requires_grad = False
    
    # open_clip_pretrained_model.eval() # model in train mode by default
    tokenizer = open_clip.get_tokenizer(architecture)
    return open_clip_pretrained_model, preprocess, tokenizer


"""
Inference where the prediction for each image is assigned by computing the cosine similarity bewteen an image and all categories.
"""
def inference_all_categories(model, preprocess, tokenizer, test_dataloader, negative_class_prompt, positive_class_prompt, csv_path, classification_model):
    clip_prompts = [negative_class_prompt, positive_class_prompt]
    clip_prompts_tokenized = tokenizer(clip_prompts).to(device)
    clip_prompts_text_features = model.encode_text(clip_prompts_tokenized)
    clip_prompts_text_features = F.normalize(clip_prompts_text_features, p=2, dim=1)

    # results = []
    y_true = []
    y_pred = []

    csv_rows = []

    for batch in tqdm(test_dataloader, total=len(test_dataloader)):
        filepaths, original_dataset, image_name, video_or_image, ground_truth, task, split, texts = batch
        images = [preprocess(Image.open(pth).convert("RGB")) for pth in filepaths]
        image_batch = torch.stack(images).to(device)
        image_features = model.encode_image(image_batch)
        image_features = F.normalize(image_features, p=2, dim=1)
        
        logits = torch.matmul(image_features, clip_prompts_text_features.T)
        predictions = torch.argmax(logits, dim=1)

        # Convert prediction index to actual text prompt string
        predicted_prompts = [clip_prompts[p.item()] for p in predictions]

        # Store rows into csv_rows
        for i in range(len(filepaths)):
            csv_rows.append({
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

        y_true.extend(texts)
        y_pred.extend(predicted_prompts)

    # Compute final metrics
    clf_report = classification_report(y_true, y_pred, output_dict=True, zero_division='warn')
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[negative_class_prompt, positive_class_prompt]).ravel().tolist()

    # Save CSV if requested
    df = pd.DataFrame(csv_rows)
    df.to_csv(csv_path, index=False)
    logging.info(f"Saved inference results to: {csv_path}")

    # Print results
    logging.info(f"Classification Report: {clf_report}")
    logging.info(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    return {"classification_report": clf_report, "tn": tn, "fp": fp, "fn": fn, "tp": tp, "predictions_df": df, "csv_path": csv_path}
   
# %%
if __name__ == "__main__":
    torch.cuda.empty_cache()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, help="Path to output directory", required=True)
    parser.add_argument("--log_filename", type=str, help="Filename for logging output", required=True)
    parser.add_argument("--evaluation_results_path", type=str, help="Path to the directory where CSV with inference-time predictions will be stored.", required=True)
    parser.add_argument("--dataset_csv_path", type=str, help="Absolute path to the dataset CSV", required=True)
    parser.add_argument("--batch_size", type=int, required=True, help="Define batch size")
    parser.add_argument("--positive_class", type=str, required=True, help="Name of the positive class (e.g. violence)")
    parser.add_argument("--negative_class", type=str, required=True, help="Name of the negative class (e.g. non-violence)")
    parser.add_argument("--csv_name", type=str, required=True, help="CSV name")
    parser.add_argument('--model_architecture', type=str, help='Model architecture (e.g. ViT-L-14-quickgelu)', required=True)
    parser.add_argument('--model_name', type=str, help='Model name (e.g. dfn2b)', required=True)
    parser.add_argument('--text_column', type=str, help="Name of text column of labels to evaluate CLIP model against (e.g. 'ground_truth').")
    parser.add_argument('--mapped_negative_class_prompt', type=str, help="Mapped negative class string to abstract prompt", required=True)
    parser.add_argument('--mapped_positive_class_prompt', type=str, help="Mapped positive class string to abstract prompt", required=True)
    args = parser.parse_args()

     # Setup logging
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(args.evaluation_results_path, exist_ok=True)

    logging_output_dir = os.path.join(output_dir, args.log_filename)
    logging.basicConfig(filename=f"{logging_output_dir}", level=logging.INFO, format='%(asctime)s - %(message)s')
    logging.info(f"Device: {device}")

    # Specify batch size
    batch_size = args.batch_size
    logging.info(f"Batch Size: {batch_size}")

    # Define architecture
    model_architecture = args.model_architecture
    model_name = args.model_name

    # Define value to evaluate predictions against
    text_column = args.text_column

    # Load test data and create DataLoader
    dataset_csv_path = args.dataset_csv_path
    dataset_df = pd.read_csv(dataset_csv_path, delimiter=",")
    test_df = dataset_df[dataset_df["split"]=="test"]
    test_dataset = PathAndTextDataset(test_df, text_column=text_column, positive_class=args.positive_class, negative_class=args.negative_class, mapped_positive_class_prompt=args.mapped_positive_class_prompt, mapped_negative_class_prompt=args.mapped_negative_class_prompt)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # %%
    # Get baseline (pretrained) CLIP model evaluation metrics on the same task (basically, just load the pretrained version)
    pretrained_model, _, preprocess = open_clip.create_model_and_transforms(model_architecture, pretrained=model_name)
    tokenizer = open_clip.get_tokenizer(model_architecture)
    pretrained_model.to(device)

    pretrained_inference_outputs = inference_all_categories(pretrained_model, preprocess, tokenizer, test_dataloader, negative_class_prompt=args.mapped_negative_class_prompt, positive_class_prompt=args.mapped_positive_class_prompt, csv_path=f"{args.evaluation_results_path}/clip_{model_architecture}_{model_name}_{args.csv_name}", classification_model=args.model_name)
    
    pretrained_clf_report = pretrained_inference_outputs["classification_report"]
    pretrained_tn, pretrained_fp, pretrained_fn, pretrained_tp, pretrained_df, pretrained_csv_path = pretrained_inference_outputs["tn"], pretrained_inference_outputs["fp"], pretrained_inference_outputs["fn"], pretrained_inference_outputs["tp"], pretrained_inference_outputs["predictions_df"], pretrained_inference_outputs["csv_path"]

    # Log the accuracy, f1, precision, recall for the pretrained model
    logging.info("Pre-trained CLIP Model Evaluation Metrics:")
    for k,v in pretrained_clf_report.items():
        logging.info(f"{k}: {v}")
    logging.info(f"TN: {pretrained_tn}, FP: {pretrained_fp}, FN: {pretrained_fn}, TP: {pretrained_tp}")

    # Return to CPU
    pretrained_model.cpu()
    torch.cuda.empty_cache()# %%
