"""
Fine-tune CLIP on labels from specified column in input CSV.
The custom CLIPFineTuner has a validation function that takes into consideration that there are a set number of possible labels, meaning multiple images will be associated with the same text string 
(compared to other prompts where we can expect that each image has a completely unique text).
"""

# %%
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
import torch
from PIL import Image
import numpy as np 
import pandas as pd 
from torch.utils.data import Dataset, DataLoader 
import os
import torch.nn.functional as F
import logging
import open_clip
import argparse

"""
Create a custom fine tuner class
"""
class CLIPFineTuner(pl.LightningModule):
    def __init__(self, model, preprocess, tokenizer, lr=1e-5, wd=0.0):
        super().__init__()
        self.save_hyperparameters(ignore=['model'])
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.lr = lr
        self.wd = wd
        self.criterion = F.cross_entropy
        self.training_losses = []
        self.validation_losses = []
        self.validation_accuracies = []

    def forward(self, image_features, text_features):
        logits = torch.matmul(image_features, text_features.T) * np.exp(0.07)
        return logits

    def training_step(self, batch, batch_idx):
        image_paths, texts = batch
        images = [self.preprocess(Image.open(pth).convert("RGB")) for pth in image_paths]
        images_batch = torch.stack(images).to(self.device)
        text_tokens = self.tokenizer(texts).to(self.device)

        image_features = self.model.encode_image(images_batch)
        text_features = self.model.encode_text(text_tokens)

        image_features = F.normalize(image_features, p=2, dim=1)
        text_features = F.normalize(text_features, p=2, dim=1)

        logits = self.forward(image_features, text_features)

        labels = torch.arange(len(image_paths)).to(self.device)
        loss_i = self.criterion(logits, labels)
        loss_t = self.criterion(logits.T, labels)
        loss = (loss_i + loss_t) / 2
       
        self.log("train_loss", loss, prog_bar=True, batch_size=len(image_paths), on_step=False, on_epoch=True)
        self.training_losses.append(loss.item())
        # logging.info(f"Training Loss: {loss}")
        return loss

    def validation_step(self, batch, batch_idx):
        image_paths, texts = batch
        images = [self.preprocess(Image.open(pth).convert("RGB")) for pth in image_paths]
        images_batch = torch.stack(images).to(self.device)
        text_tokens = self.tokenizer(texts).to(self.device)

        image_features = self.model.encode_image(images_batch)
        text_features = self.model.encode_text(text_tokens)

        image_features = F.normalize(image_features, p=2, dim=1)
        text_features = F.normalize(text_features, p=2, dim=1)

        logits = self.forward(image_features, text_features)

        labels = torch.arange(len(image_paths)).to(self.device)
        loss_i = self.criterion(logits, labels)
        loss_t = self.criterion(logits.T, labels)
        loss = (loss_i + loss_t) / 2

        self.log("val_loss", loss, prog_bar=True, batch_size=len(image_paths), on_step=False, on_epoch=True)

        preds = torch.argmax(logits, dim=1)
        # there could be repeat texts
        accuracies = 0
        for i, pred in enumerate(preds):
            if pred == i:
                accuracies += 1
            elif texts[pred] == texts[i]:
                accuracies += 1
        accuracy = accuracies / len(labels)
        # accuracy = accuracy_score(labels.cpu().numpy(), preds.cpu().numpy())

        self.validation_losses.append(loss.item())
        self.validation_accuracies.append(accuracy)

        self.log("val_acc", accuracy, prog_bar=True, batch_size=len(image_paths))
        # logging.info(f"Validation accuracy: {accuracy}")
        return loss

    def on_train_epoch_end(self):
        avg_train_loss = sum(self.training_losses) / len(self.training_losses)
        avg_val_loss = sum(self.validation_losses) / len(self.validation_losses)
        avg_val_acc = sum(self.validation_accuracies) / len(self.validation_accuracies)
        logging.info(f"Epoch {self.current_epoch}: Avg Training Loss: {avg_train_loss:.4f}, Avg Validation Loss: {avg_val_loss:.4f}, Avg Validation Accuracy: {avg_val_acc:.2f}")
        self.training_losses.clear()
        self.validation_losses.clear()
        self.validation_accuracies.clear()
        torch.cuda.empty_cache() # empty cache at the end of epoch
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)

"""
Custom Dataset, takes data dataframe and returns image absolute paths and corresponding text/label.
"""
class PathAndTextDataset(Dataset):
    def __init__(self, data, text_column, add_content_suffix):
        """
        Args:
            data (pd.DataFrame)
            text_column (str): the column name with the text values to train on
        """
        self.data = data
        self.text_column = text_column
        self.add_content_suffix = add_content_suffix

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_path = row["filepath"]
        class_string = row[self.text_column]

        if self.add_content_suffix == 1:
            text = f"a photo of {class_string} content"
        else:
            text = f"a photo of {class_string}"
        return image_path, text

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

# %%
if __name__ == "__main__":
    torch.cuda.empty_cache()
    os.environ["TOKENIZER_PARALLELISM"] = "false"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv_path', type=str, help='Absolute path to CSV file with all data.', required=True)
    parser.add_argument('--text_column', type=str, help='Name of text column of labels to train/validate pretrained CLIP model on (e.g. "ground_truth").', required=True)
    parser.add_argument('--output_dir', type=str, help='Absolute path to output directory where checkpoints and logs will be saved.', required=True)
    parser.add_argument('--log_filename', type=str, help='Name of the log file for this fine-tuned model (e.g. finetune_clip_on_ground_truth.log)', required=True)
    parser.add_argument('--model_architecture', type=str, help='Model architecture (e.g. ViT-L-14-quickgelu)', required=True)
    parser.add_argument('--model_name', type=str, help='Model name (e.g. dfn2b)', required=True)
    parser.add_argument('--add_content_suffix', type=int, help="Whether to add 'content' suffix to class strings in custom Dataset")
    args = parser.parse_args()

    # Set up logging
    output_dir = args.output_dir 
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    logging_output_dir = os.path.join(output_dir, args.log_filename)
    logging.basicConfig(filename=f"{logging_output_dir}", level=logging.INFO, format='%(asctime)s - %(message)s')
    logging.info(f"Device: {device}")
    torch.set_float32_matmul_precision('high')

    # Define architecture and model name
    architecture = args.model_architecture # 'ViT-L-14-quickgelu'
    model_name = args.model_name # 'dfn2b'

    text_column = args.text_column
    add_content_suffix = args.add_content_suffix

    # Define hyperparameters
    lrs = [1e-3, 1e-4, 1e-5]
    wds = [0, 1e-1, 1e-3]
    batch_sizes = [32, 64]
    num_epochs = 30

    # Load data, split into training and validation dataframes
    dataset_csv_path = args.dataset_csv_path
    dataset_df = pd.read_csv(dataset_csv_path, delimiter=",")

    for batch_size in batch_sizes:
        for lr in lrs:
            for wd in wds:

                # Train data
                train_dataset_df = dataset_df[dataset_df["split"]=="train"].sample(frac=1, random_state=None)
                train_dataset = PathAndTextDataset(train_dataset_df, text_column=text_column, add_content_suffix=add_content_suffix)
                train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

                # Validation data
                validation_dataset_df = dataset_df[dataset_df["split"]=="validation"].sample(frac=1, random_state=None)
                validation_dataset = PathAndTextDataset(validation_dataset_df, text_column=text_column, add_content_suffix=add_content_suffix)
                validation_dataloader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

                dir_path = os.path.join(output_dir, f"bs={batch_size}_lr={lr}_wd={wd}")
                if not os.path.exists(dir_path):
                    os.makedirs(dir_path)

                # Define PyTorch Lightning checkpoint callback and early stopping callback
                checkpoint_callback = ModelCheckpoint(
                    monitor="val_loss",
                    dirpath=dir_path,
                    filename="ckpt-{epoch:02d}-val_loss-{val_loss:.4f}-val_acc-{val_acc:.2f}",
                    save_top_k=1,
                    mode="min"
                )

                early_stopping_callback = EarlyStopping(
                    monitor="val_loss",
                    patience=3,
                    mode="min",
                    verbose=True
                )

                # Initialize OpenCLIP model of choice
                model, preprocess, tokenizer = initialize_model_and_tokenizer(architecture=architecture, pretrained_name=model_name)

                # Train the model
                trainer = pl.Trainer(max_epochs=num_epochs, callbacks=[checkpoint_callback, early_stopping_callback], accelerator="gpu" if torch.cuda.is_available() else "cpu") 
                finetuner = CLIPFineTuner(model, preprocess, tokenizer, lr=lr, wd=wd)
                trainer.fit(finetuner, train_dataloaders=train_dataloader, val_dataloaders=validation_dataloader)

                logging.info(f"Batch Size: {batch_size}, Learning Rate: {lr}, Weight Decay: {wd}, Completed Training.")

                model.cpu()