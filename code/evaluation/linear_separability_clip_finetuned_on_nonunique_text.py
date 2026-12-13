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
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

# Load CLIPFineTuner for non-unique text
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
Custom Dataset, takes data dataframe and returns all image related information.
"""
class PathAndTextDataset(Dataset):
    def __init__(self, data, text_column, add_content_suffix):
        """
        Args:
            data (pd.DataFrame) (e.g. read "violence_data_with_splits.csv", filter dataframe for test split data, pass filtered dataframe in here)
        """
        self.data = data
        self.add_content_suffix = add_content_suffix
        self.text_column = text_column
    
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
        eval_against = row[f"{self.text_column}"]


        if self.add_content_suffix == 1:
            text = f"a photo of {eval_against} content" 
        else:
            text = f"a photo of {eval_against}"
        
        return filepath, text

"""
Initialize model of choice.
Returns pre-traiend model, preprocess, and tokenizer.
"""
def initialize_model_and_tokenizer(architecture='ViT-L-14-quickgelu', pretrained_name='metaclip_400m'):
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
Get image embeddings.
"""
def get_image_features(model, preprocess, tokenizer, dataloader):
    features = []
    labels = []
    with torch.no_grad():
        for batch in tqdm(dataloader, total=len(dataloader)):
            image_paths, texts = batch
            images = [preprocess(Image.open(pth).convert("RGB")) for pth in image_paths]
            image_batch = torch.stack(images).to(device)
            
            image_features = model.encode_image(image_batch)
            image_features = F.normalize(image_features, p=2, dim=1)
            
            features.extend(image_features.cpu())
            labels.extend(texts)

    return {"features":features, "labels":labels}      

"""
PCA
"""
def get_pca_plot(X, y, class_names, store_path):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    plt.figure(figsize=(6,6))
    scatter = plt.scatter(X_pca[:,0], X_pca[:,1], c=y, cmap="tab10", alpha=0.7)
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    legend = plt.legend(handles=scatter.legend_elements()[0], labels=class_names, title="Classes")
    plt.grid(True)
    plt.tight_layout()      
    plt.savefig(store_path, format="pdf")

"""
t-SNE
"""
def get_tsne_plot(X, y, class_names, store_path, perplexity=30, n_iter=300):
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, n_iter=n_iter)
    X_tsne = tsne.fit_transform(X)
    plt.figure(figsize=(6,6))
    scatter = plt.scatter(X_tsne[:,0], X_tsne[:,1], c=y, cmap="tab10", alpha=0.7)
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    legend = plt.legend(handles=scatter.legend_elements()[0], labels=class_names, title="Classes")
    plt.grid(True)
    plt.tight_layout()      
    plt.savefig(store_path, format="pdf")

# %%
if __name__ == "__main__":
    torch.cuda.empty_cache()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, help="Output directory", required=True)
    parser.add_argument('--log_filename', type=str, help="File name of the log file", required=True)
    parser.add_argument('--batch_size', type=int, help="Batch size", required=True)
    parser.add_argument('--architecture', type=str, help="e.g. ViT-L-14-quickgelu", required=True)
    parser.add_argument('--model_name', type=str, help="e.g. dfn2b", required=True)
    parser.add_argument('--dataset_csv_path', type=str, help="Path to CSV file with all data", required=True)
    parser.add_argument('--text_column', type=str, help="e.g. ground_truth", required=True)
    parser.add_argument('--positive_class_str', type=str, help="e.g. a photo of sexual content", required=True)
    parser.add_argument('--negative_class_str', type=str, help="e.g. a photo of non-sexual content", required=True)
    parser.add_argument('--add_content_suffix', type=int, help="1 for sexual data, 0 for violence data", required=True)
    parser.add_argument('--pca_plot_file', type=str, help="Name of PCA plot file", required=True)
    parser.add_argument('--tsne_plot_file', type=str, help="Name of tSNE plot file", required=True)
    parser.add_argument('--perplexity', type=int, help="Perplexity value for tSNE plot", required=True)
    parser.add_argument('--n_iter', type=int, help="n_iter value for tSNE plot", required=True)
    parser.add_argument('--ckpt_file', type=str, help="Path to model checkpoint to load", required=True)
    args = parser.parse_args()

    # Setup logging
    output_dir = args.output_dir
    logging_output_dir = os.path.join(output_dir, args.log_filename)
    logging.basicConfig(filename=f"{logging_output_dir}", level=logging.INFO, format='%(asctime)s - %(message)s')
    logging.info(f"Device: {device}")

    # Define hyperparameters
    batch_size = args.batch_size

    # Define architecture
    architecture = args.architecture
    model_name = args.model_name

    text_column = args.text_column
    add_content_suffix = args.add_content_suffix
    negative_class_str = args.negative_class_str
    positive_class_str = args.positive_class_str

    # Define model checkpoint
    ckpt_file = args.ckpt_file

    # Initialize the preprocess and tokenizer for the fine-tuned CLIP model
    finetuned_model, _, preprocess = open_clip.create_model_and_transforms(architecture, pretrained=model_name)
    tokenizer = open_clip.get_tokenizer(architecture)

    # %%
    # Load model from checkpoint where model not in save_hyperparameters
    checkpoint = torch.load(ckpt_file, map_location=torch.device(device), weights_only=False)
    hparams = checkpoint['hyper_parameters']
    lr = hparams['lr']
    wd = hparams['wd']

    # %%
    # Initialize an empty CLIPFineTuner instance with the required parameters
    finetuned_model = CLIPFineTuner(model=finetuned_model, preprocess=preprocess, tokenizer=tokenizer, lr=lr, wd=wd)
    finetuned_model.load_state_dict(checkpoint['state_dict'])

    # Resume inference
    finetuned_model.to(device)
    finetuned_model.eval()

    # %%
    # Load data and create DataLoader
    dataset_csv_path = args.dataset_csv_path
    data_df = pd.read_csv(dataset_csv_path)

    # Train data (for fitting SVM)
    train_df = data_df[data_df["split"]=="train"]
    train_dataset = PathAndTextDataset(train_df, text_column=text_column, add_content_suffix=add_content_suffix)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # Test data (for evaluating SVM)
    test_df = data_df[data_df["split"]=="test"]
    test_dataset = PathAndTextDataset(test_df, text_column=text_column, add_content_suffix=add_content_suffix)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # %%
    all_train_features, all_train_labels = get_image_features(finetuned_model.model, preprocess, tokenizer, train_dataloader)["features"], get_image_features(finetuned_model.model, preprocess, tokenizer, train_dataloader)["labels"]
    all_test_features, all_test_labels = get_image_features(finetuned_model.model, preprocess, tokenizer, test_dataloader)["features"], get_image_features(finetuned_model.model, preprocess, tokenizer, test_dataloader)["labels"]

    X_train = torch.stack(all_train_features).numpy()
    y_train = np.array(all_train_labels)

    X_test = torch.stack(all_test_features).numpy()
    y_test = np.array(all_test_labels)
# %%

# %%

    # Fit an SVM to the train data, then compute eval metrics on the test data
    clf_svm = SVC(kernel="linear")
    clf_svm.fit(X_train, y_train)
    
    clf_svm_predictions = clf_svm.predict(X_test)
    svm_classification_report = classification_report(y_test, clf_svm_predictions, zero_division='warn', output_dict=True, labels=[negative_class_str, positive_class_str])
    tn, fp, fn, tp = confusion_matrix(y_test, clf_svm_predictions, labels=[negative_class_str, positive_class_str]).ravel().tolist()

    logging.info("SVM Classification Report: ")
    for k,v in svm_classification_report.items():
        logging.info(f"{k}: {v}")
    logging.info(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
# %%
# %%
    # Save PCA plot and t-SNE plots
    plt.rcParams["pdf.fonttype"] = 42
    plt.figure(figsize=(3, 3))
    
    label_encoder = LabelEncoder()
    y_test_encoded = label_encoder.fit_transform(y_test)
    y_train_encoded = label_encoder.fit_transform(y_train)
    class_names = label_encoder.classes_.tolist()

    get_pca_plot(X_test, y_test_encoded, class_names=class_names, store_path=os.path.join(output_dir, f"test_set_{args.pca_plot_file}"))
    get_tsne_plot(X_test, y_test_encoded, class_names=class_names, store_path=os.path.join(output_dir, f"test_set_{args.tsne_plot_file}"), perplexity=args.perplexity, n_iter=args.n_iter)

    # Save a PCA plot and t-SNE plot of the train set
    get_pca_plot(X_train, y_train_encoded, class_names=class_names, store_path=os.path.join(output_dir, f"train_set_{args.pca_plot_file}"))
    get_tsne_plot(X_train, y_train_encoded, class_names=class_names, store_path=os.path.join(output_dir, f"train_set_{args.tsne_plot_file}"), perplexity=args.perplexity, n_iter=args.n_iter)
