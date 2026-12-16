import os
import re
import gc
import glob
import json
import time
import shutil
import random
import itertools
import subprocess
from typing import Dict, List, Tuple, Optional, Callable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.io import read_image, ImageReadMode

from avalanche.benchmarks.utils import as_classification_dataset
from avalanche.benchmarks import (
    benchmark_from_datasets,
    task_incremental_benchmark,
    CLScenario,
)
from avalanche.training.plugins import EvaluationPlugin, SupervisedPlugin
from avalanche.evaluation.metrics import (
    accuracy_metrics,
    loss_metrics,
    forgetting_metrics,
    timing_metrics,
)
from avalanche.logging import InteractiveLogger, TextLogger, CSVLogger


# ==============================================================================
# WORKSPACE & FOLDER MANAGEMENT
# ==============================================================================

def setup_clear_workspace(
    project_path: str,
    folder_name: str,
    seed: int = 42,
    local_root: str = "/content",
) -> Dict[str, object]:
    """
    Check if <project_path>/<folder_name> exists (creating it if missing),
    initialize its 'results' subfolder both on Drive and locally, set seeds,
    and return a single paths dictionary to pass to all downstream functions.

    Args:
        project_path: Base path on Google Drive (e.g. '/content/drive/MyDrive/Colab Notebooks/APAI-project').
        folder_name: Exact folder name specified by the user (e.g. 'CLEAR-10' or 'CLEAR-100').
        seed: Random seed.
        local_root: Local temporary storage on Colab VM.
    """
    if not folder_name or not str(folder_name).strip():
        raise ValueError("Devi specificare esplicitamente 'folder_name' (es. 'CLEAR-10' o 'CLEAR-100').")

    folder_name = str(folder_name).strip()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

    # Cartella dedicata su Drive: <project_path>/<folder_name>
    drive_dataset_dir = os.path.join(project_path, folder_name)
    if os.path.exists(drive_dataset_dir):
        print(f"[OK] Cartella trovata su Drive: {drive_dataset_dir}")
    else:
        os.makedirs(drive_dataset_dir, exist_ok=True)
        print(f"[CREATED] Cartella creata su Drive: {drive_dataset_dir}")

    # Sottocartella results su Drive e in locale
    drive_results_dir = os.path.join(drive_dataset_dir, "results")
    local_results_dir = os.path.join(local_root, folder_name, "results")
    local_extract_path = os.path.join(local_root, "data", folder_name)

    os.makedirs(drive_results_dir, exist_ok=True)
    os.makedirs(local_results_dir, exist_ok=True)
    os.makedirs(local_extract_path, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Seed: {seed}")
    print(f"Drive results dir: {drive_results_dir}")

    return {
        "folder_name": folder_name,
        "project_path": project_path,
        "drive_dataset_dir": drive_dataset_dir,
        "drive_results_dir": drive_results_dir,
        "local_results_dir": local_results_dir,
        "local_extract_path": local_extract_path,
        "device": device,
    }


def prepare_clear_data(
    drive_zip_dir: str,
    paths: Dict[str, object],
    force_extract: bool = False,
) -> Tuple[str, str, str]:
    """
    Extract CLEAR zip archives from Google Drive into paths['local_extract_path']
    and return (train_path, test_path, class_names_path).
    Skips extraction if already extracted unless force_extract=True.
    """
    local_extract_path = str(paths["local_extract_path"])
    os.makedirs(local_extract_path, exist_ok=True)

    def _find_paths(root_dir: str):
        base_train, base_test = None, None
        for root, dirs, _ in os.walk(root_dir):
            if "__MACOSX" in root:
                continue
            for d in dirs:
                if "train" in d.lower() and base_train is None:
                    base_train = os.path.join(root, d)
                elif "test" in d.lower() and base_test is None:
                    base_test = os.path.join(root, d)
        tr = os.path.join(base_train, "labeled_images") if base_train else None
        te = os.path.join(base_test, "labeled_images") if base_test else None
        cn = os.path.join(base_train, "class_names.txt") if base_train else None
        return tr, te, cn

    train_path, test_path, class_names_path = _find_paths(local_extract_path)

    if (
        not force_extract
        and train_path and os.path.isdir(train_path)
        and test_path and os.path.isdir(test_path)
        and class_names_path and os.path.isfile(class_names_path)
    ):
        print(f"[SKIP] Dataset gia' estratto in: {local_extract_path}")
        print(f"  Train path:       {train_path}")
        print(f"  Test path:        {test_path}")
        print(f"  Class names path: {class_names_path}")
        return train_path, test_path, class_names_path

    zip_files = sorted(glob.glob(os.path.join(drive_zip_dir, "*.zip")))
    if not zip_files:
        raise FileNotFoundError(f"Nessun file .zip trovato in: {drive_zip_dir}")

    for zip_file in zip_files:
        zip_name = os.path.basename(zip_file)
        count_cmd = subprocess.run(
            ["unzip", "-Z1", zip_file], capture_output=True, text=True, check=True
        )
        total_files = sum(
            1 for entry in count_cmd.stdout.splitlines() if not entry.endswith("/")
        )

        process = subprocess.Popen(
            ["unzip", "-o", zip_file, "-d", local_extract_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        with tqdm(total=total_files, desc=f"Estrazione {zip_name}", unit="file") as pbar:
            for line in process.stdout:
                if line.lstrip().startswith(("inflating:", "extracting:")):
                    pbar.update(1)
            pbar.n = pbar.total
            pbar.refresh()

        process.wait()
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, process.args)

    train_path, test_path, class_names_path = _find_paths(local_extract_path)
    if not (train_path and test_path and class_names_path):
        raise RuntimeError(
            f"Estrazione completata, ma train/test/class_names.txt non trovati in {local_extract_path}"
        )

    print(f"\nTrain path:       {train_path}")
    print(f"Test path:        {test_path}")
    print(f"Class names path: {class_names_path}")
    return train_path, test_path, class_names_path


# ==============================================================================
# DATASET & AVALANCHE BENCHMARK BUILDER
# ==============================================================================

class ClearBucketDataset(Dataset):
    """
    High-performance PyTorch Dataset for a single temporal bucket of CLEAR.
    Uses C++ torchvision.io decoding and deterministic directory scanning.
    """
    def __init__(
        self,
        bucket_dir: str,
        class_to_idx: Dict[str, int],
        transform: Optional[Callable] = None,
    ):
        self.samples: List[str] = []
        self.targets: List[int] = []
        self.transform = transform

        valid_exts = (".png", ".jpg", ".jpeg", ".webp")

        for class_name, label_idx in class_to_idx.items():
            class_folder = os.path.join(bucket_dir, class_name)
            if not os.path.isdir(class_folder):
                continue

            entries = sorted(
                e.path
                for e in os.scandir(class_folder)
                if e.is_file() and e.name.lower().endswith(valid_exts)
            )
            self.samples.extend(entries)
            self.targets.extend([label_idx] * len(entries))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img = read_image(self.samples[idx], mode=ImageReadMode.RGB)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


def get_clear_class_mapping(class_names_path: str) -> Dict[str, int]:
    """Build deterministic {class_name: class_idx} mapping from 'class_names.txt'."""
    if not os.path.isfile(class_names_path):
        raise FileNotFoundError(f"'class_names.txt' not found at: {class_names_path}")

    with open(class_names_path, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]

    return {cls_name: idx for idx, cls_name in enumerate(classes)}


def get_default_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Return bicubic, [-1, 1] normalized train and eval transforms
    compatible with uint8 Tensor outputs from torchvision.io.read_image.
    """
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])

    return train_transform, eval_transform


def get_clear_benchmark(
    train_dir: str,
    test_dir: str,
    class_names_path: str,
    train_transform: Optional[Callable] = None,
    eval_transform: Optional[Callable] = None,
    num_buckets: int = 10,
    task_incremental: bool = False,
    streaming: bool = True,
    img_size: int = 224,
) -> Tuple[CLScenario, Dict[str, int]]:
    """
    Build an Avalanche CLScenario for CLEAR-10 or CLEAR-100.
    - streaming=True: trains on bucket t (1..9), evaluates on next bucket t+1 (2..10).
    - streaming=False: trains on bucket t (1..10), evaluates on bucket t (1..10).
    """
    if train_transform is None or eval_transform is None:
        default_tr, default_ev = get_default_transforms(img_size=img_size)
        train_transform = train_transform or default_tr
        eval_transform = eval_transform or default_ev

    bucket_names = [str(i) for i in range(1, num_buckets + 1)]
    for b in bucket_names:
        if not os.path.isdir(os.path.join(train_dir, b)):
            raise FileNotFoundError(f"Train bucket '{b}' not found inside: {train_dir}")
        if not os.path.isdir(os.path.join(test_dir, b)):
            raise FileNotFoundError(f"Test bucket '{b}' not found inside: {test_dir}")

    class_to_idx = get_clear_class_mapping(class_names_path)

    train_experiences = []
    test_experiences = []
    num_steps = len(bucket_names) - 1 if streaming else len(bucket_names)

    for step in range(num_steps):
        train_bucket = bucket_names[step]
        eval_bucket = bucket_names[step + 1] if streaming else bucket_names[step]

        raw_train_ds = ClearBucketDataset(os.path.join(train_dir, train_bucket), class_to_idx, transform=None)
        raw_eval_ds = ClearBucketDataset(os.path.join(test_dir, eval_bucket), class_to_idx, transform=None)

        train_experiences.append(
            as_classification_dataset(
                raw_train_ds,
                transform_groups={"train": train_transform, "eval": eval_transform},
            )
        )
        test_experiences.append(
            as_classification_dataset(
                raw_eval_ds,
                transform_groups={"train": eval_transform, "eval": eval_transform},
            )
        )

    benchmark = benchmark_from_datasets(train=train_experiences, test=test_experiences)
    if task_incremental:
        benchmark = task_incremental_benchmark(benchmark, reset_task_labels=True)

    return benchmark, class_to_idx


# ==============================================================================
# NAMING, LOGGING & EVALUATOR
# ==============================================================================

def format_param_value(v) -> str:
    if isinstance(v, float):
        return f"{v:.10f}".rstrip("0").rstrip(".")
    return str(v)


def build_run_name(method_name: str, params: dict, seed: int, n_steps: int) -> str:
    """Build standardized run name: <method>_<params>_t<n_steps>_s<seed>."""
    params_str = "_".join(f"{k}{format_param_value(v)}" for k, v in params.items())
    if params_str:
        return f"{method_name}_{params_str}_t{n_steps}_s{seed}"
    return f"{method_name}_t{n_steps}_s{seed}"


def get_formatted_method_name(name: str) -> Tuple[str, int, int]:
    """Parse run_name into (display_name, n_steps, seed)."""
    base_name = os.path.basename(name)
    base, task, seed = base_name.rsplit("_", 2)
    parts = [p for p in base.split("_") if p]

    method = parts[0].upper()
    raw_params = parts[1:]
    formatted_params = [
        re.sub(r"^([a-zA-Z]+)([-+]?\d*\.?\d+.*)$", r"\1=\2", p)
        for p in raw_params
    ]
    params_display = ", ".join(formatted_params) if formatted_params else "no params"
    method_name = f"{method}({params_display})"

    task_number = int(task.split("t")[1])
    seed_number = int(seed.split("s")[1])
    return method_name, task_number, seed_number


def get_evaluator(
    run_name: str,
    paths: Dict[str, object],
    params: Optional[dict] = None,
    n_steps: int = 9,
    seed: int = 42,
    backbone_name: str = "vit_base_patch16_224",
    batch_size: int = 64,
    epochs: int = 1,
    streaming: bool = True,
):
    """Save run configuration to JSON inside paths['local_results_dir']/<run_name> and return EvaluationPlugin + log_file."""
    local_results_dir = str(paths["local_results_dir"])
    run_dir = os.path.join(local_results_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    config = {
        "run_name": run_name,
        "dataset": paths["folder_name"],
        "streaming": streaming,
        "backbone": backbone_name,
        "batch_size": batch_size,
        "epochs": epochs,
        "num_steps": n_steps,
        "seed": seed,
        "hyperparameters": params or {},
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4, default=str)

    log_file = open(os.path.join(run_dir, "train.log"), "w")

    evaluator = EvaluationPlugin(
        accuracy_metrics(minibatch=False, epoch=True, experience=True, stream=True),
        loss_metrics(minibatch=False, epoch=True, experience=True, stream=True),
        forgetting_metrics(experience=True, stream=True),
        timing_metrics(experience=True, stream=True),
        loggers=[InteractiveLogger(), TextLogger(log_file), CSVLogger(run_dir)],
    )
    return evaluator, log_file


# ==============================================================================
# EXPERIMENT EXECUTION (SINGLE, GRID SEARCH, MULTI-SEED)
# ==============================================================================

def run_experiment(
    strategy,
    benchmark: CLScenario,
    run_name: str,
    log_file,
    paths: Dict[str, object],
    max_steps: Optional[int] = None,
    eval_all_buckets: bool = False,
    num_workers: int = 4,
):
    """
    Train and evaluate a strategy on CLEAR, syncing all artifacts to
    paths['drive_results_dir']/<run_name> (i.e. <project_path>/<folder_name>/results/<run_name>).
    """
    local_results_dir = str(paths["local_results_dir"])
    drive_results_dir = str(paths["drive_results_dir"])
    folder_name = str(paths["folder_name"])

    results = []
    start_time = time.time()
    n_steps = max_steps if max_steps is not None else len(benchmark.train_stream)

    train_stream = itertools.islice(benchmark.train_stream, n_steps)
    test_stream = list(itertools.islice(benchmark.test_stream, n_steps))

    for i, experience in enumerate(train_stream):
        print(f"\n=== [{folder_name} | {run_name}] Step {i + 1}/{n_steps} (elapsed: {(time.time() - start_time) / 60:.1f} min) ===")
        strategy.train(experience, num_workers=num_workers)

        if eval_all_buckets:
            res = strategy.eval(test_stream, num_workers=num_workers)
        else:
            res = strategy.eval([test_stream[i]], num_workers=num_workers)
        results.append(res)

    total_minutes = round((time.time() - start_time) / 60, 2)
    print(f"\n=== [{folder_name} | {run_name}] COMPLETED in {total_minutes} min ===")

    log_file.flush()
    log_file.close()

    run_local_dir = os.path.join(local_results_dir, run_name)
    run_dest_dir = os.path.join(drive_results_dir, run_name)
    os.makedirs(run_dest_dir, exist_ok=True)

    output_data = {
        "dataset": folder_name,
        "total_time_minutes": total_minutes,
        "eval_all_buckets": eval_all_buckets,
        "step_evaluations": results,
    }
    with open(os.path.join(run_local_dir, "final_metrics.json"), "w") as f:
        json.dump(output_data, f, indent=4, default=str)

    compute_streaming_summary(run_local_dir)
    if eval_all_buckets:
        compute_accuracy_matrix(run_local_dir)

    shutil.copytree(run_local_dir, run_dest_dir, dirs_exist_ok=True)
    print(f"Results saved to: {run_dest_dir}")
    return results


def run_grid_search(
    method_name: str,
    param_grid: dict,
    build_strategy_fn: Callable,
    benchmark: CLScenario,
    paths: Dict[str, object],
    max_steps: Optional[int] = None,
    seed: int = 42,
    eval_all_buckets: bool = False,
    show_plots: bool = False,
    backbone_name: str = "vit_base_patch16_224",
    batch_size: int = 64,
    epochs: int = 1,
):
    """
    Run an exhaustive grid search inside paths['drive_results_dir']/grid-<method_name>/
    (e.g. <project_path>/<folder_name>/results/grid-<method_name>/).
    """
    drive_results_dir = str(paths["drive_results_dir"])
    folder_name = str(paths["folder_name"])
    os.makedirs(drive_results_dir, exist_ok=True)

    n_steps = max_steps if max_steps is not None else len(benchmark.train_stream)
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    total_runs = len(combinations)

    for idx, params in enumerate(combinations, 1):
        base_name = build_run_name(method_name, params, seed, n_steps)
        run_path = os.path.join(f"grid-{method_name}", base_name)
        print(f"\n>>> [{folder_name} | {method_name.upper()}] Run {idx}/{total_runs}: {run_path}")

        if os.path.exists(os.path.join(drive_results_dir, run_path, "final_metrics.json")):
            print("[SKIP] Already completed on Drive.")
            continue

        strategy, evaluator, extra_objs, log_file = None, None, None, None
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            evaluator, log_file = get_evaluator(
                run_path,
                paths=paths,
                params=params,
                n_steps=n_steps,
                seed=seed,
                backbone_name=backbone_name,
                batch_size=batch_size,
                epochs=epochs,
            )
            strategy, extra_objs = build_strategy_fn(params, evaluator)

            run_experiment(
                strategy=strategy,
                benchmark=benchmark,
                run_name=run_path,
                log_file=log_file,
                paths=paths,
                max_steps=n_steps,
                eval_all_buckets=eval_all_buckets,
            )
            if show_plots:
                show_streaming_results(run_path, paths)

        finally:
            if log_file and not log_file.closed:
                log_file.flush()
                log_file.close()
            if isinstance(extra_objs, (list, dict, set)):
                extra_objs.clear()
            if evaluator is not None and hasattr(evaluator, "loggers"):
                evaluator.loggers.clear()

            del strategy, extra_objs, evaluator
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()


def run_multi_seed(
    method_name: str,
    params: dict,
    seeds: List[int],
    build_strategy_fn: Callable,
    benchmark: CLScenario,
    paths: Dict[str, object],
    max_steps: Optional[int] = None,
    eval_all_buckets: bool = False,
    show_plots: bool = False,
    backbone_name: str = "vit_base_patch16_224",
    batch_size: int = 64,
    epochs: int = 1,
):
    """
    Run multi-seed experiments inside paths['drive_results_dir']/MULTI-SEEDS-TRAINING-<method_name>/
    (e.g. <project_path>/<folder_name>/results/MULTI-SEEDS-TRAINING-<method_name>/).
    """
    drive_results_dir = str(paths["drive_results_dir"])
    folder_name = str(paths["folder_name"])
    os.makedirs(drive_results_dir, exist_ok=True)

    parent_folder = f"MULTI-SEEDS-TRAINING-{method_name}"
    n_steps = max_steps if max_steps is not None else len(benchmark.train_stream)
    total_seeds = len(seeds)
    all_results = {}

    for idx, seed in enumerate(seeds, 1):
        base_name = build_run_name(method_name, params, seed=seed, n_steps=n_steps)
        run_path = os.path.join(parent_folder, base_name)
        print(f"\n>>> [{folder_name} | {method_name.upper()}] Seed {idx}/{total_seeds} (seed={seed}): {run_path}")

        if os.path.exists(os.path.join(drive_results_dir, run_path, "final_metrics.json")):
            print("[SKIP] Already completed on Drive.")
            continue

        strategy, evaluator, extra_objs, log_file = None, None, None, None
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            evaluator, log_file = get_evaluator(
                run_path,
                paths=paths,
                params=params,
                n_steps=n_steps,
                seed=seed,
                backbone_name=backbone_name,
                batch_size=batch_size,
                epochs=epochs,
            )
            strategy, extra_objs = build_strategy_fn(params, evaluator)

            res = run_experiment(
                strategy=strategy,
                benchmark=benchmark,
                run_name=run_path,
                log_file=log_file,
                paths=paths,
                max_steps=n_steps,
                eval_all_buckets=eval_all_buckets,
            )
            all_results[seed] = res

            if show_plots:
                show_streaming_results(run_path, paths)

        finally:
            if log_file and not log_file.closed:
                log_file.flush()
                log_file.close()
            if isinstance(extra_objs, (list, dict, set)):
                extra_objs.clear()
            if evaluator is not None and hasattr(evaluator, "loggers"):
                evaluator.loggers.clear()

            del strategy, extra_objs, evaluator
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

    return all_results


# ==============================================================================
# METRICS EXTRACTION, PLOTTING & ANALYSIS
# ==============================================================================

def compute_streaming_summary(method_results_dir: str) -> pd.DataFrame:
    """
    Build and save 'streaming_metrics.csv' from Avalanche's eval_results.csv and training_results.csv.
    """
    summary_file = os.path.join(method_results_dir, "streaming_metrics.csv")
    eval_csv = os.path.join(method_results_dir, "eval_results.csv")
    train_csv = os.path.join(method_results_dir, "training_results.csv")

    if not os.path.exists(eval_csv):
        raise FileNotFoundError(f"Cannot find eval_results.csv at: {eval_csv}")

    df_eval = pd.read_csv(eval_csv)
    df_next = df_eval[df_eval["training_exp"] == df_eval["eval_exp"]].sort_values("training_exp")

    steps = df_next["training_exp"].astype(int).tolist()
    next_domain_acc = (df_next["eval_accuracy"].to_numpy() * 100.0).tolist()
    next_domain_loss = df_next["eval_loss"].to_numpy().tolist()

    if os.path.exists(train_csv):
        df_train = pd.read_csv(train_csv)
        df_train_last = df_train.groupby("training_exp", as_index=False).last().sort_values("training_exp")
        train_acc = (df_train_last["training_accuracy"].to_numpy() * 100.0).tolist()
        train_loss = df_train_last["training_loss"].to_numpy().tolist()
    else:
        train_acc = [np.nan] * len(steps)
        train_loss = [np.nan] * len(steps)

    df_summary = pd.DataFrame({
        "step": steps,
        "transition": [f"B{t+1}->B{t+2}" for t in steps],
        "train_acc": train_acc[:len(steps)],
        "next_domain_acc": next_domain_acc,
        "train_loss": train_loss[:len(steps)],
        "next_domain_loss": next_domain_loss,
    })
    df_summary.to_csv(summary_file, index=False)
    return df_summary


def compute_accuracy_matrix(method_results_dir: str) -> np.ndarray:
    """Compute the full T x T accuracy matrix (when eval_all_buckets=True)."""
    matrix_file = os.path.join(method_results_dir, "accuracy_matrix.csv")
    if not os.path.exists(matrix_file):
        df_raw = pd.read_csv(os.path.join(method_results_dir, "eval_results.csv"))
        df_pivot = df_raw.pivot(index="training_exp", columns="eval_exp", values="eval_accuracy") * 100.0
        df_pivot.to_csv(matrix_file)
        acc_matrix = df_pivot.to_numpy()
    else:
        acc_matrix = pd.read_csv(matrix_file, index_col=0).to_numpy()

    if np.nanmax(acc_matrix) <= 1.0:
        acc_matrix = acc_matrix * 100.0
    return acc_matrix


def show_streaming_results(run_rel_path: str, paths: Dict[str, object]):
    """
    Plot the 3-panel CLEAR Streaming visualization and save 'streaming_visualization.png'
    inside paths['drive_results_dir']/<run_rel_path>.
    """
    drive_results_dir = str(paths["drive_results_dir"])
    dataset_label = str(paths["folder_name"])
    method_results_dir = os.path.join(drive_results_dir, run_rel_path)

    df = compute_streaming_summary(method_results_dir)

    num_steps = len(df)
    steps_x = np.arange(num_steps)
    step_labels = [f"B{t+1}→B{t+2}" for t in df["step"]]
    next_domain_acc = df["next_domain_acc"].to_numpy()
    next_domain_loss = df["next_domain_loss"].to_numpy()
    train_acc = df["train_acc"].to_numpy()
    train_loss = df["train_loss"].to_numpy()

    mean_streaming_acc = float(np.nanmean(next_domain_acc))
    method_display, n_steps_cfg, seed_cfg = get_formatted_method_name(run_rel_path)

    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5), dpi=150)
    fig.suptitle(
        f"{dataset_label} Streaming Protocol — {method_display}  |  Steps: {n_steps_cfg}  |  Seed: {seed_cfg}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    ax1 = axes[0]
    bars = ax1.bar(steps_x, next_domain_acc, color="#2b7bba", alpha=0.88, label="Next-Domain Acc (%)")
    ax1.axhline(
        mean_streaming_acc,
        color="#d62728",
        linestyle="--",
        linewidth=2,
        label=f"Media Streaming: {mean_streaming_acc:.2f}%",
    )
    ax1.set_title("Next-Domain Accuracy per Step\n(Metrica Ufficiale CLEAR Streaming)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Transizione Temporale (Train → Test)")
    ax1.set_ylabel("Top-1 Accuracy (%)")
    ax1.set_xticks(steps_x)
    ax1.set_xticklabels(step_labels, rotation=30, ha="right")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=9)

    for bar, val in zip(bars, next_domain_acc):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.5,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax2 = axes[1]
    if not np.all(np.isnan(train_acc)):
        ax2.plot(steps_x, train_acc, marker="s", linestyle="--", linewidth=2, color="#2ca02c", label="Train Acc (Bucket t+1)")
        ax2.fill_between(steps_x, next_domain_acc, train_acc, color="#1f77b4", alpha=0.12, label="Domain Shift Gap")
    ax2.plot(steps_x, next_domain_acc, marker="o", linewidth=2.2, color="#1f77b4", label="Next-Domain Test Acc (Bucket t+2)")
    ax2.set_title("Train vs Next-Domain Accuracy\n(Impatto dello Shift Temporale)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Transizione Temporale")
    ax2.set_ylabel("Top-1 Accuracy (%)")
    ax2.set_xticks(steps_x)
    ax2.set_xticklabels(step_labels, rotation=30, ha="right")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=9)

    ax3 = axes[2]
    if not np.all(np.isnan(train_loss)):
        ax3.plot(steps_x, train_loss, marker="s", linestyle="--", linewidth=2, color="#ff7f0e", label="Train Loss (Bucket t+1)")
    ax3.plot(steps_x, next_domain_loss, marker="o", linewidth=2.2, color="#d62728", label="Next-Domain Test Loss (Bucket t+2)")
    ax3.set_title("Andamento Loss nello Stream", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Transizione Temporale")
    ax3.set_ylabel("Cross-Entropy Loss")
    ax3.set_xticks(steps_x)
    ax3.set_xticklabels(step_labels, rotation=30, ha="right")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plot_path = os.path.join(method_results_dir, "streaming_visualization.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Visualization saved to: {plot_path}")
    plt.show()

    print(f"\n=== RIEPILOGO FINALE — {dataset_label} STREAMING ({method_display}) ===")
    for lbl, tr_a, te_a in zip(step_labels, train_acc, next_domain_acc):
        tr_str = f"{tr_a:6.2f}%" if not np.isnan(tr_a) else "   N/A "
        print(f"  {lbl:8s} | Train Acc: {tr_str} | Next-Domain Acc: {te_a:6.2f}%")
    print("-" * 58)
    print(f"Next-Domain Accuracy Media ({dataset_label} Streaming): {mean_streaming_acc:.2f}%\n")


def analyze_grid_search(
    paths: Dict[str, object],
    name: str,
    n_steps: Optional[int] = None,
    seed: Optional[int] = None,
):
    """Rank all runs in paths['drive_results_dir']/grid-<name> by Next-Domain Streaming Accuracy."""
    drive_results_dir = str(paths["drive_results_dir"])
    dataset_label = str(paths["folder_name"])
    grid_path = os.path.join(drive_results_dir, f"grid-{name}")

    if not os.path.exists(grid_path):
        raise FileNotFoundError(f"Folder not found: {grid_path}")

    records = []
    for entry in os.listdir(grid_path):
        full_path = os.path.join(grid_path, entry)
        if not os.path.isdir(full_path):
            continue
        if not entry.startswith(f"{name}_"):
            continue
        if n_steps is not None and f"_t{n_steps}_" not in entry:
            continue
        if seed is not None and not entry.endswith(f"_s{seed}"):
            continue

        df = compute_streaming_summary(full_path)
        mean_acc = float(df["next_domain_acc"].mean())
        min_acc = float(df["next_domain_acc"].min())
        mean_gap = float((df["train_acc"] - df["next_domain_acc"]).mean())
        method_display, step_num, seed_num = get_formatted_method_name(entry)

        records.append({
            "run_name": entry,
            "formatted_name": f"{method_display} | Steps: {step_num} | Seed: {seed_num}",
            "mean_streaming_acc": mean_acc,
            "min_step_acc": min_acc,
            "mean_domain_gap": mean_gap,
        })

    if not records:
        print("No matching results found.")
        return None

    df_res = pd.DataFrame(records).sort_values(by="mean_streaming_acc", ascending=False)
    print("=" * 80)
    print(f"TOP RUNS [{dataset_label}] — {name.upper()} (Sorted by Mean Next-Domain Streaming Accuracy)")
    print("=" * 80)
    print(df_res[["formatted_name", "mean_streaming_acc", "min_step_acc", "mean_domain_gap"]].to_string(index=False))
    print("=" * 80 + "\n")

    best_row = df_res.iloc[0]
    print(f"Best run: {best_row['formatted_name']}")
    show_streaming_results(os.path.join(f"grid-{name}", best_row["run_name"]), paths)
    return df_res


def analyze_multi_seed(
    paths: Dict[str, object],
    name: str,
    plot_each: bool = False,
):
    """Aggregate Mean ± Std across seeds inside paths['drive_results_dir']/MULTI-SEEDS-TRAINING-<name>."""
    drive_results_dir = str(paths["drive_results_dir"])
    dataset_label = str(paths["folder_name"])
    folder_path = os.path.join(drive_results_dir, f"MULTI-SEEDS-TRAINING-{name}")

    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    records = []
    for entry in sorted(os.listdir(folder_path)):
        full_path = os.path.join(folder_path, entry)
        if not os.path.isdir(full_path):
            continue
        df = compute_streaming_summary(full_path)
        mean_acc = float(df["next_domain_acc"].mean())
        method_display, step_num, seed_num = get_formatted_method_name(entry)
        records.append({
            "run_name": entry,
            "seed": seed_num,
            "formatted_name": f"{method_display} | Steps: {step_num} | Seed: {seed_num}",
            "mean_streaming_acc": mean_acc,
        })

    if not records:
        print("No multi-seed results found.")
        return None

    df_res = pd.DataFrame(records)
    mean_all = df_res["mean_streaming_acc"].mean()
    std_all = df_res["mean_streaming_acc"].std(ddof=1) if len(df_res) > 1 else 0.0

    print("=" * 80)
    print(f"MULTI-SEED SUMMARY [{dataset_label}] — {name.upper()} ({len(df_res)} seeds)")
    print("=" * 80)
    print(df_res[["seed", "mean_streaming_acc"]].to_string(index=False))
    print("-" * 80)
    print(f"Mean Streaming Accuracy: {mean_all:.2f}% ± {std_all:.2f}%")
    print("=" * 80 + "\n")

    if plot_each:
        for _, row in df_res.iterrows():
            show_streaming_results(os.path.join(f"MULTI-SEEDS-TRAINING-{name}", row["run_name"]), paths)

    return df_res
