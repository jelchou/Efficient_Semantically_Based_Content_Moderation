"""
Split loaded dataset into training, validation, and test sets.
Args:
    df (pd.DataFrame): dataframe containing dataset with columns
    to_group_by (str): column to group by
    train_ratio (float): specify the fraction of total dataset to be used for training
    val_ratio (float): specify the fraction of total dataset to be used for validation
    test_ratio (float): specify the fraction of total dataset to be used for testing
Returns:
    train_df (pd.DataFrame): dataframe containing train_ratio of total input dataset
    val_df (pd.DataFrame): dataframe containing val_ratio of total input dataset
    test_df (pd.DataFrame): dataframe contaiing test_ratio of total input dataset
"""

import os
import pandas as pd
import argparse

def balanced_train_val_test_split(df, to_group_by, train_ratio=0.7, validation_ratio=0.1, test_ratio=0.2, random_state=42):
    train_df = pd.DataFrame(columns=df.columns)
    val_df = pd.DataFrame(columns=df.columns)
    test_df = pd.DataFrame(columns=df.columns)

    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True) # shuffle all data samples

    for class_name, group in df.groupby(to_group_by):
        train_end = int(len(group) * train_ratio)
        val_end = train_end + int(len(group) * validation_ratio)
        train_data = group.iloc[:train_end]
        val_data = group.iloc[train_end:val_end]
        test_data = group.iloc[val_end:]

        train_df = pd.concat([train_df, train_data], ignore_index=True)
        val_df = pd.concat([val_df, val_data], ignore_index=True)
        test_df = pd.concat([test_df, test_data], ignore_index=True)

    train_df = train_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    val_df = val_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    test_df = test_df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return train_df, val_df, test_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input CSV file")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the output CSV files")
    parser.add_argument("--to_group_by", type=str, required=True, help="Column to group by for splitting")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="Fraction of data to use for training")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Fraction of data to use for validation")
    parser.add_argument("--test_ratio", type=float, default=0.2, help="Fraction of data to use for testing")
    
    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # Example usage
    df = pd.read_csv(args.input_file)
    train_df, val_df, test_df = balanced_train_val_test_split(df, to_group_by=args.to_group_by, train_ratio=args.train_ratio, validation_ratio=args.val_ratio, test_ratio=args.test_ratio, random_state=None)
    
    train_df.to_csv(os.path.join(args.output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(args.output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(args.output_dir, "test.csv"), index=False)
    print(f"Data split completed. Files saved to {args.output_dir}")