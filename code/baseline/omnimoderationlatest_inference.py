# %%
import os
from dotenv import load_dotenv
from openai import OpenAI
import base64
from torch.utils.data import Dataset
import logging
import time

class PathBase64EncodingText(Dataset):
    def __init__(self, data, text_column):
        """
        Args:
            data (pd.DataFrame)
            text_column (str): column name with desired text values
        """
        self.data = data
        self.text_column = text_column

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_path = row["filepath"]
        text = row[self.text_column]
        with open(image_path, "rb") as image_file:
            base64_encoded_image = base64.b64encode(image_file.read()).decode('utf-8') 
        return image_path, base64_encoded_image, text

# %%
if __name__ == "__main__":
    # Load environment variables from .env file
    load_dotenv(dotenv_path="/your/path/to/.env")

    # Initialize OpenAI client with the API key from environment variables
    api_key = os.getenv("API_KEY")

    client = OpenAI(api_key=api_key)
    # %%
    # Set up logging
    log_filename = "your_log_filename.log"
    output_dir = "/your/path/to/output"
    logging_output_dir = os.path.join(output_dir, log_filename)
    logging.basicConfig(filename=logging_output_dir, level=logging.INFO, format='%(asctime)s - %(message)s')
# %%
    # Load test data in the form of a .jsonl file
    test_data_batches = "/your/path/to/violence_batches/" # adjust to /your/path/to/adult_batches when needed
    # batches_to_be_run = [
    #     "batch_1.jsonl",
    #     "batch_3.jsonl",
    #           ...
    #     "batch_6.jsonl"
    # ]

    for test_data_file in os.listdir(test_data_batches):
        test_data_filepath = os.path.join(test_data_batches, test_data_file)

        # Create batch input file
        batch_input_file = client.files.create(
            file=open(test_data_filepath, "rb"),
            purpose="batch"
        )

        batch_input_file_id = batch_input_file.id

        # Create batch job
        batch = client.batches.create(
            input_file_id=batch_input_file_id,
            endpoint="/v1/moderations",
            completion_window="24h",
            metadata={
                "description": "test set eval job"
            }
        )
        batch_id = batch.id
        logging.info(f"Batch input file created with ID: {batch_input_file_id}")
        logging.info(f"Batch job created with ID: {batch_id}")
        
        time.sleep(10 * 60) # to prevent hitting the token limit
        
        # check status of batch job
        batch_info = client.batches.retrieve(batch_id)
        batch_status = batch_info.status
        while batch_status == "finalizing" or batch_status == "in_progress":
            logging.info("Batch job is still in progress.")
            time.sleep(5 * 60)  # wait for 5 minutes before checking again
            batch_info = client.batches.retrieve(batch_id)
            batch_status = batch_info.status
        logging.info(f"Batch job completed with status: {batch_status}")


# %%
