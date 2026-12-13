import base64
from torch.utils.data import Dataset
import pandas as pd
from tqdm import tqdm
import json
from pathlib import Path
import argparse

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

def main():
	df = pd.read_csv(args.dataset_csv_path)
	test_df = df[df['split'] == 'test'].reset_index(drop=True)
	test_dataset = PathBase64EncodingText(test_df, text_column="ground_truth")

	# Keep track of image and custom_id for evaluation later
	output_path = args.output_dir

	image_custom_id = []
		
	with open(output_path, "w") as f:
		for idx, tup in enumerate(tqdm(test_dataset, total=len(test_dataset))):
			image_path, base64_encoded_image, text = tup

			req = {
				"custom_id": f"moderation-mm-{idx}",  # must be unique
				"method": "POST",
				"url": "/v1/moderations",
				"body": {
					"model": "omni-moderation-latest",
					"input": [
						{
							"type": "image_url",
							"image_url": {
								"url": f"data:image/jpeg;base64,{base64_encoded_image}"
							}
						}
					]
				}
			}

			f.write(json.dumps(req) + "\n")

			image_custom_id.append({"filepath": image_path, "custom_id":req["custom_id"]})

	# Save image paths and custom ids for evaluation later
	image_custom_id_df = pd.DataFrame(image_custom_id)
	image_custom_id_df.to_csv(args.image_custom_ids_csv, index=False)

	INPUT_FILE = Path(output_path)
	OUTPUT_DIR = Path("/your/path/to/batches")
	OUTPUT_DIR.mkdir(exist_ok=True)


	with open(INPUT_FILE) as f:
		lines = f.readlines()

	MAX_LINES = args.max_lines

	batch_num = 0

	for i in range(0, len(lines), MAX_LINES):
		chunk = lines[i:i + MAX_LINES]
		out_file = OUTPUT_DIR / f"batch_{batch_num}.jsonl"

		with out_file.open("w") as out:
			out.writelines(chunk)

		print(f"Wrote {len(chunk)} lines → {out_file}")
		batch_num += 1

if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--dataset_csv_path", help="path to dataset CSV file")
	parser.add_argument("--output_dir", help="path to output directory")
	parser.add_argument("--image_custom_ids_csv", help="path to store CSV file with image paths and custom ids for later evaluation")
	parser.add_argument("--batches", help="path to store batches")
	parser.add_argument("--max_lines", default=500, help="adjust as needed to avoid token limits")
	
	args = parser.parse_args()