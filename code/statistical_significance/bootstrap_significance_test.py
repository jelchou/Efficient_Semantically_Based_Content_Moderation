#!/usr/bin/env python3
"""
Paired bootstrap significance testing across multiple model prediction files,
with Holm-Bonferroni correction applied SEPARATELY for each metric
(accuracy, macro F1-score).
"""

import argparse
import sys
from pathlib import Path
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


# Metric functions
def compute_accuracy(y_true, y_pred):
	return accuracy_score(y_true, y_pred)


def compute_macro_f1(y_true, y_pred):
	return f1_score(y_true, y_pred, average="macro", zero_division=0)


METRICS = {
	"accuracy": compute_accuracy,
	"macro_f1": compute_macro_f1,
}


# Data loading / alignment
def load_model_csv(path: Path, split, ground_truth_label_column=None, prediction_column=None, filepath_column=None) -> pd.DataFrame:
	df = pd.read_csv(path)
	if split is not None:
		df = df[df["split"]==split]
	required = {ground_truth_label_column, prediction_column, filepath_column}
	missing = required - set(df.columns)
	if missing:
		raise ValueError(
			f"File '{path}' is missing required column(s): {sorted(missing)}"
		)
	# Keep only what we need, drop exact duplicate filename rows if present
	df = df[[filepath_column, ground_truth_label_column, prediction_column]].copy()
	if df[filepath_column].duplicated().any():
		dupes = df.loc[df[filepath_column].duplicated(), filepath_column].unique()
		raise ValueError(
			f"File '{path}' has duplicate 'filepath' values, cannot uniquely "
			f"pair examples: {list(dupes)[:5]}{'...' if len(dupes) > 5 else ''}"
		)
	return df.set_index(filepath_column)


def load_and_align_models(paths, names, split, ground_truth_label_column, prediction_column, filepath_column):
	model_dfs = {}
	for name, path in zip(names, paths):
		model_dfs[name] = load_model_csv(path, split, ground_truth_label_column, prediction_column, filepath_column)

	# Intersect filenames across all models
	filename_sets = [set(df.index) for df in model_dfs.values()]
	common = set.intersection(*filename_sets)
	if not common:
		raise ValueError(
			"No common 'filepath' values found across all provided CSVs. "
			"Cannot perform a paired test."
		)

	all_union = set.union(*filename_sets)
	if len(common) < len(all_union):
		missing_count = len(all_union) - len(common)
		logging.info(
			f"[WARNING] {missing_count} filepath(s) were not present in all "
			f"models and will be excluded from the paired test. "
			f"Using {len(common)} common examples.",
			file=sys.stderr,
		)

	common_filenames = sorted(common)

	# Sanity-check ground_truth agreement across models, use first model as reference
	ref_name = names[0]
	y_true = model_dfs[ref_name].loc[common_filenames, ground_truth_label_column].to_numpy()

	for name in names[1:]:
		other_truth = model_dfs[name].loc[common_filenames, ground_truth_label_column].to_numpy()
		mismatches = np.sum(other_truth != y_true)
		if mismatches > 0:
			logging.info(
				f"[WARNING] {mismatches} ground_truth value(s) differ between "
				f"'{ref_name}' and '{name}' for the same filename. Using "
				f"'{ref_name}' ground_truth as the reference. Please verify "
				f"these CSVs come from the same test set.",
				file=sys.stderr,
			)

	preds = {
		name: model_dfs[name].loc[common_filenames, prediction_column].to_numpy()
		for name in names
	}

	return common_filenames, y_true, preds


# Paired bootstrap test
def paired_bootstrap_test(y_true, preds_best, preds_other, metric_fn, n_bootstrap=10000, rng=None):
	if rng is None:
		rng = np.random.default_rng()

	n = len(y_true)
	observed_best = metric_fn(y_true, preds_best)
	observed_other = metric_fn(y_true, preds_other)

	wins = 0
	for _ in range(n_bootstrap):
		idx = rng.integers(0, n, size=n)  # sample with replacement
		yt_b = y_true[idx]
		best_b = preds_best[idx]
		other_b = preds_other[idx]

		score_best = metric_fn(yt_b, best_b)
		score_other = metric_fn(yt_b, other_b)

		if score_best > score_other:
			wins += 1

	p_value = 1.0 - (wins / n_bootstrap)
	return observed_best, observed_other, p_value


# Holm-Bonferroni correction
def holm_bonferroni(p_values, alpha=0.05):
	p_values = np.asarray(p_values, dtype=float)
	m = len(p_values)
	order = np.argsort(p_values)

	adjusted = np.empty(m, dtype=float)
	running_max = 0.0
	for rank, idx in enumerate(order):
		factor = m - rank
		adj = factor * p_values[idx]
		adj = max(adj, running_max)   # enforce monotonicity
		adj = min(adj, 1.0)           # cap at 1
		adjusted[idx] = adj
		running_max = adj

	reject = adjusted < alpha
	return adjusted, reject


def run_analysis(paths, names, n_bootstrap=10000, alpha=0.05, seed=None, split=None, ground_truth_label_column=None, prediction_column=None, filepath_column=None):
	rng = np.random.default_rng(seed)

	common_filenames, y_true, preds = load_and_align_models(paths, names, split, ground_truth_label_column, prediction_column, filepath_column)
	n_examples = len(common_filenames)
	logging.info(f"Loaded {len(names)} models, {n_examples} paired examples.\n")

	# Compute observed scores for all models, for all metrics
	observed_scores = {
		metric_name: {
			name: metric_fn(y_true, preds[name]) for name in names
		}
		for metric_name, metric_fn in METRICS.items()
	}

	all_results = []

	for metric_name, metric_fn in METRICS.items():
		scores = observed_scores[metric_name]
		best_name = max(scores, key=scores.get)
		best_score = scores[best_name]

		logging.info("=" * 78)
		logging.info(f"METRIC: {metric_name}")
		logging.info(f"Best model: {best_name}  (score = {best_score:.4f})")
		logging.info("=" * 78)

		other_names = [n for n in names if n != best_name]
		p_values = []

		# Run paired bootstrap test: best vs. every other model
		for other_name in other_names:
			obs_best, obs_other, p_val = paired_bootstrap_test(
				y_true,
				preds[best_name],
				preds[other_name],
				metric_fn,
				n_bootstrap=n_bootstrap,
				rng=rng,
			)
			p_values.append(p_val)

		# Holm-Bonferroni correction within this metric family
		if p_values:
			adjusted_p, reject = holm_bonferroni(p_values, alpha=alpha)
		else:
			adjusted_p, reject = np.array([]), np.array([], dtype=bool)

		# Best model row (reference, always "not significantly different from itself")
		all_results.append({
			"metric": metric_name,
			"model": best_name,
			"score": best_score,
			"diff_vs_best": 0.0,
			"raw_p_value": np.nan,
			"holm_adjusted_p_value": np.nan,
			"significantly_worse_than_best": False,
			"is_best": True,
		})

		for other_name, p_raw, p_adj, rej in zip(
			other_names, p_values, adjusted_p, reject
		):
			other_score = scores[other_name]
			all_results.append({
				"metric": metric_name,
				"model": other_name,
				"score": other_score,
				"diff_vs_best": other_score - best_score,
				"raw_p_value": p_raw,
				"holm_adjusted_p_value": p_adj,
				"significantly_worse_than_best": bool(rej),
				"is_best": False,
			})

		# Print a readable summary for this metric
		rows = [r for r in all_results if r["metric"] == metric_name]
		rows_sorted = sorted(rows, key=lambda r: r["score"], reverse=True)
		for r in rows_sorted:
			if r["is_best"]:
				verdict = "BEST"
			elif r["significantly_worse_than_best"]:
				verdict = "significantly worse than best"
			else:
				verdict = "NOT significantly different from best"
			p_str = (
				"   --   " if np.isnan(r["holm_adjusted_p_value"])
				else f"{r['holm_adjusted_p_value']:.4f}"
			)
			logging.info(
				f"  {r['model']:<20s}  score={r['score']:.4f}  "
				f"diff={r['diff_vs_best']:+.4f}  "
				f"holm_p={p_str}   -> {verdict}"
			)
		logging.info("")

	return pd.DataFrame(all_results)

def main():
	parser = argparse.ArgumentParser(
		description=(
			"Paired bootstrap significance testing (accuracy + macro F1) "
			"across multiple model prediction CSVs, with Holm-Bonferroni "
			"correction applied separately per metric."
		)
	)
	parser.add_argument(
		"csv_files", nargs="+", type=Path,
		help="Paths to per-model prediction CSVs (each with ground_truth, "
			 "prediction, filename columns).",
	)
	parser.add_argument(
		"--names", nargs="*", default=None,
		help="Optional model names, one per CSV file, in the same order. "
			 "If omitted, names are derived from each CSV's filename stem.",
	)
	parser.add_argument(
		"--n-bootstrap", type=int, default=10000,
		help="Number of bootstrap resamples (default: 10000).",
	)
	parser.add_argument(
		"--alpha", type=float, default=0.05,
		help="Significance level for 95%% confidence (default: 0.05).",
	)
	parser.add_argument(
		"--seed", type=int, default=None,
		help="Random seed for reproducibility.",
	)
	parser.add_argument(
		"--output", type=Path, default=None,
		help="Optional path to save the full results table as CSV.",
	)
	parser.add_argument(
		"--data-split", type=str, default=None,
		help="Optional data split (e.g., validation, test, train). "
			"If omitted, entire test set is used."
	)
	parser.add_argument(
		"--logfile", type=str, default=None,
		help="Log file name"
	)
	parser.add_argument(
		"--ground_truth_label_column", type=str, default=None,
		help="Dataframe column containing ground truth labels."
	)
	parser.add_argument(
		"--prediction_column", type=str, default=None,
		help="Dataframe column containing model predictions."
	)
	parser.add_argument(
		"--filepath_column", type=str, default=None,
		help="Dataframe column containing filepaths."
	)

	args = parser.parse_args()

	if args.names is not None and len(args.names) != len(args.csv_files):
		parser.error("--names must have the same number of entries as csv_files")

	names = args.names if args.names is not None else [
		p.stem for p in args.csv_files
	]
	if len(set(names)) != len(names):
		parser.error(f"Model names must be unique, got: {names}")

	logging.basicConfig(filename=args.logfile, level=logging.INFO, format='%(asctime)s - %(message)s')

	results_df = run_analysis(
		args.csv_files,
		names,
		n_bootstrap=args.n_bootstrap,
		alpha=args.alpha,
		seed=args.seed,
		split=args.data_split,
		ground_truth_label_column=args.ground_truth_label_column,
		prediction_column=args.prediction_column,
		filepath_column=args.filepath_column
	)

	if args.output is not None:
		results_df.to_csv(args.output, index=False)
		logging.info(f"Full results table saved to: {args.output}")


if __name__ == "__main__":
	main()