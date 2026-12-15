import os
import json
import time
import shutil
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import gc
import itertools

from avalanche.benchmarks.classic import SplitCIFAR100
from avalanche.training.plugins import EvaluationPlugin, SupervisedPlugin
from avalanche.evaluation.metrics import (
    accuracy_metrics,
    loss_metrics,
    forgetting_metrics,
    timing_metrics,
)
from avalanche.logging import InteractiveLogger, TextLogger, CSVLogger

# Import constants from config.py (SEED, CIFAR_NUM_TASKS, VIT_NAME, BATCH_SIZE, EPOCHS)
from config_cifar100 import *


def setup_environment(project_path, seed=SEED, local_dir="/content/results-avalanche", data_path="/content"):
    """Initialize random seeds, device, local/Drive directories, and return a paths dictionary."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

    dest_dir = os.path.join(project_path, "results-avalanche")
    os.makedirs(local_dir, exist_ok=True)
    os.makedirs(dest_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Environment ready | Device: {device} | Seed: {seed}")

    return {
        "local_results_dir": local_dir,
        "dest_dir": dest_dir,
        "data_path": data_path,
        "device": device,
    }


def get_cifar100_benchmark(data_path="/content", n_tasks=CIFAR_NUM_TASKS, seed=SEED, train_transform=None, eval_transform=None):
    """Return the SplitCIFAR100 benchmark (224x224) configured for ViT."""
    
    if train_transform is None:
        train_transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])

    if eval_transform is None:
        eval_transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])
    else:
        eval_transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])

    return SplitCIFAR100(
        n_experiences=n_tasks,
        seed=seed,
        return_task_id=False,
        dataset_root=data_path,
        train_transform=train_transform,
        eval_transform=eval_transform,
    )

def format_param_value(v) -> str:
    if isinstance(v, float):
        # Format up to 10 decimal places and remove unnecessary trailing zeros
        return f"{v:.10f}".rstrip("0").rstrip(".")
    return str(v)

def build_run_name(method_name, params, seed=SEED, n_tasks=CIFAR_NUM_TASKS):
    """Build a standardized run name from the method name, hyperparameters, tasks, and seed."""
    params_str = "_".join(f"{k}{format_param_value(v)}" for k, v in params.items())
    return f"{method_name}_{params_str}_t{n_tasks}_s{seed}"


def get_evaluator(run_name, local_results_dir="/content/results-avalanche", params=None, n_tasks=CIFAR_NUM_TASKS, seed=SEED):
    """Save run configuration to JSON and return an Avalanche EvaluationPlugin and log file."""
    run_dir = os.path.join(local_results_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    config = {
        "run_name": run_name,
        "backbone": VIT_NAME,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "num_tasks": n_tasks,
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

def run_experiment(
    strategy,
    benchmark,
    run_name,
    log_file,
    project_path,
    local_results_dir,
    max_tasks=None,
):
    results = []
    start_time = time.time()
    n_tasks = max_tasks if max_tasks is not None else len(benchmark.train_stream)

    # cut stream on first n_tasks
    train_stream = itertools.islice(benchmark.train_stream, n_tasks)
    test_stream = list(itertools.islice(benchmark.test_stream, n_tasks))

    for i, experience in enumerate(train_stream, 1):
        print(f"\n=== [{run_name}] Task {i}/{n_tasks} (elapsed: {(time.time() - start_time) / 60:.1f} min) ===")
        strategy.train(experience, num_workers=4)
        res = strategy.eval(test_stream, num_workers=4)
        results.append(res)

    total_minutes = round((time.time() - start_time) / 60, 2)
    print(f"\n=== [{run_name}] COMPLETED in {total_minutes} min ===")
    output_data = {
        "total_time_minutes": total_minutes,
        "task_evaluations": results,
    }

    log_file.flush()
    log_file.close()

    run_local_dir = os.path.join(local_results_dir, run_name)
    run_dest_dir = os.path.join(project_path, "results-avalanche", run_name)

    json_path = os.path.join(run_local_dir, "final_metrics.json")
    with open(json_path, "w") as f:
        json.dump(output_data, f, indent=4, default=str)

    shutil.copytree(run_local_dir, run_dest_dir, dirs_exist_ok=True)
    print(f"Results of {run_name} saved to {run_dest_dir}")
    return results


def get_formatted_method_name(name):
    base, task, seed = name.rsplit('_', 2)
    parts = [p for p in base.split('_') if p] 
    
    method = parts[0].upper()
    raw_params = parts[1:]
    formatted_params = [
      re.sub(r'^([a-zA-Z]+)([-+]?\d*\.?\d+.*)$', r'\1=\2', p)
      for p in raw_params
    ]
    params_display = ", ".join(formatted_params) if formatted_params else "no params"
    method_name = f"{method}({params_display})"

    #remove letters
    task_number = int(task.split('t')[1])
    seed_number = int(seed.split('s')[1])

    return method_name, task_number, seed_number

def compute_accuracy_matrix(method_results_dir):
    """Compute the accuracy matrix from eval_results.csv and save it to accuracy_matrix.csv."""
    matrix_file = os.path.join(method_results_dir, "accuracy_matrix.csv")

    if not os.path.exists(matrix_file):
        print(f"Cannot find the accuracy matrix at: {matrix_file}")
        print("Creating the matrix...")
        df_raw = pd.read_csv(os.path.join(method_results_dir, "eval_results.csv"))
        df_pivot = df_raw.pivot(index="training_exp", columns="eval_exp", values="eval_accuracy") * 100
        df_pivot.to_csv(matrix_file)
        acc_matrix = df_pivot.to_numpy()
    else:
        acc_matrix = pd.read_csv(matrix_file, index_col=0).to_numpy()

    if np.max(acc_matrix) <= 1.0:
        acc_matrix = acc_matrix * 100.0

    return acc_matrix

def show_results(name, results_dir):
    """Compute final accuracy and forgetting metrics and plot the accuracy heatmap and forgetting bar chart."""
    method_results_dir = os.path.join(results_dir, name)

    acc_matrix = compute_accuracy_matrix(method_results_dir)

    # Keep only rows that have at least one valid evaluation (handles interrupted runs safely)
    valid_rows = ~np.all(np.isnan(acc_matrix), axis=1)
    acc_matrix = acc_matrix[valid_rows]

    num_tasks = acc_matrix.shape[0]
    last_row_idx = num_tasks - 1
    final_avg_accuracy = float(np.nanmean(acc_matrix[last_row_idx, :last_row_idx + 1]))

    forgetting_per_task = []
    for j in range(last_row_idx):
        past_accs = acc_matrix[j:last_row_idx, j]
        max_past_acc = float(np.nanmax(past_accs)) if not np.all(np.isnan(past_accs)) else 0.0
        final_acc = float(acc_matrix[last_row_idx, j])
        forgetting_per_task.append(max_past_acc - final_acc)

    avg_forgetting = float(np.nanmean(forgetting_per_task)) if len(forgetting_per_task) > 0 else 0.0

    print(f"--- CONTINUAL LEARNING METRICS ({name}) ---")
    print(f"Final Average Accuracy: {final_avg_accuracy:.2f}%")
    print(f"Average Forgetting:     {avg_forgetting:.2f}%\n")

    method_name, task_name, seed_name = get_formatted_method_name(name)

    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    fig.suptitle(
      f" {method_name}  |  Tasks: {task_name}  |  Seed: {seed_name}\n",
      fontsize=14, fontweight='bold'
    )

    mask = np.triu(np.ones_like(acc_matrix, dtype=bool), k=1)
    sns.heatmap(
        acc_matrix,
        mask=mask,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Accuracy (%)"},
        ax=axes[0],
    )

    axes[0].text(
        0.95, 0.95,
        f"Final Avg Accuracy:\n{final_avg_accuracy:.2f}%",
        transform=axes[0].transAxes,
        fontsize=12,
        fontweight='bold',
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#eaf2f8', edgecolor='#2980b9', linewidth=1.5)
    )

    axes[0].set_title(
        f"Accuracy Evolution",
        fontsize=13,
        fontweight="bold",
    )
    axes[0].set_xlabel("Evaluated on Task", fontsize=12)
    axes[0].set_ylabel("Trained up to Task", fontsize=12)
    axes[0].set_xticks(np.arange(acc_matrix.shape[1]) + 0.5, [f"T{i+1}" for i in range(acc_matrix.shape[1])])
    axes[0].set_yticks(np.arange(num_tasks) + 0.5, [f"T{i+1}" for i in range(num_tasks)], rotation=0)

    # Right subplot: Catastrophic Forgetting Bar Chart
    if len(forgetting_per_task) > 0:
        tasks = [f"Task {i+1}" for i in range(len(forgetting_per_task))]
        colors = ["#e74c3c" if f > 10 else "#2ecc71" for f in forgetting_per_task]

        axes[1].bar(tasks, forgetting_per_task, color=colors, edgecolor="black")
        axes[1].axhline(
            avg_forgetting,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Avg Forgetting: {avg_forgetting:.2f}%",
        )
        axes[1].legend()
        axes[1].tick_params(axis="x", rotation=45)
    else:
        axes[1].text(
            0.5, 0.5,
            "Need at least 2 completed tasks\nto compute forgetting",
            ha="center", va="center", fontsize=12, color="gray",
            transform=axes[1].transAxes,
        )

    axes[1].set_title(
        f"Catastrophic Forgetting per Task ",
        fontsize=13,
        fontweight="bold",
    )
    axes[1].set_ylabel("Accuracy Drop (%)", fontsize=12)
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()
    plot_path = os.path.join(method_results_dir, "metrics_visualization.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Visualization saved to: {plot_path}")
    plt.show()

def analyze_grid_search(results_dir, name=None, n_tasks=None, seed=None):
    grid_path = os.path.join(results_dir, f"grid-{name}")

    records = []
    matrices = {}

    if not os.path.exists(grid_path):
        raise FileNotFoundError(f"Folder not found: {grid_path}")

    for entry in os.listdir(grid_path):
        full_path = os.path.join(grid_path, entry)
        run_name = entry.replace('.npy', '') if entry.endswith('.npy') else entry

        if name and not run_name.startswith(f"{name}_"):
            print(f"Skipping {run_name} because it doesn't start with {name}_")
            continue
        if n_tasks is not None and f"_t{n_tasks}_" not in run_name:
            print(f"Skipping {run_name} because it doesn't have {n_tasks} tasks")
            continue
        if seed is not None and not run_name.endswith(f"_s{seed}"):
            print(f"Skipping {run_name} because it doesn't have seed {seed}")
            continue

        acc_matrix = compute_accuracy_matrix(full_path)

        num_tasks = acc_matrix.shape[0]

        final_avg_acc = float(np.mean(acc_matrix[-1, :]))

        forgetting_per_task = []
        for j in range(num_tasks - 1):
            max_past = np.max(acc_matrix[j:-1, j])
            final_acc = acc_matrix[-1, j]
            forgetting_per_task.append(max_past - final_acc)

        avg_forgetting = float(np.mean(forgetting_per_task)) if forgetting_per_task else 0.0
        t1_forgetting = float(forgetting_per_task[0]) if forgetting_per_task else 0.0

        method_name, task_number, seed_number = get_formatted_method_name(run_name)

        records.append({
            "run_name": run_name,
            "formatted_name": f"{method_name} | Tasks: {task_number} | Seed: {seed_number}",
            "avg_acc": final_avg_acc,
            "avg_forgetting": avg_forgetting,
            "t1_forgetting": t1_forgetting
        })
        matrices[run_name] = acc_matrix

    if not records:
        print("No result found.")
        return None

    df = pd.DataFrame(records)

    top3_acc = df.sort_values(by="avg_acc", ascending=False).head(3)
    top3_forg = df.sort_values(by="avg_forgetting", ascending=True).head(3)

    print("=" * 75)
    print("TOP 3 - HIGHEST AVERAGE ACCURACY")
    print("=" * 75)
    print(top3_acc[["formatted_name", "avg_acc", "avg_forgetting", "t1_forgetting"]].to_string(index=False))

    print("\n" + "=" * 75)
    print("TOP 3 - LOWEST AVERAGE FORGETTING")
    print("=" * 75)
    print(top3_forg[["formatted_name", "avg_forgetting", "avg_acc", "t1_forgetting"]].to_string(index=False))
    print("=" * 75 + "\n")

    best_acc_row = top3_acc.iloc[0]
    best_forg_row = top3_forg.iloc[0]

    if best_acc_row["run_name"] == best_forg_row["run_name"]:
        print(f"Method {best_acc_row["formatted_name"]} has the best Accouracy and Forgetting: {best_acc_row['run_name']}")
        show_results(f"{best_acc_row["run_name"]}", results_dir+f"/grid-{name}")
    else:
        print(f"Method {best_acc_row['formatted_name']} has the best Accuracy")
        show_results(f"{best_acc_row["run_name"]}", results_dir+f"/grid-{name}")
        print("\n\n")
        print(f"Method {best_forg_row['formatted_name']} has the lowest Forgetting")
        show_results(f"{best_forg_row["run_name"]}", results_dir+f"/grid-{name}")


def analyze_folder(results_dir, sorted_by="avg_acc", plot_results=False, filter=None,name=None, n_tasks=None, seed=None):
    """
    sorted_by: {avg_acc,avg_forgetting}
    """
    if name!=None:
        grid_path = os.path.join(results_dir, f"{name}")
    else:
        grid_path = results_dir
    records = []
    matrices = {}

    if not os.path.exists(grid_path):
        raise FileNotFoundError(f"Folder not found: {grid_path}")

    for entry in os.listdir(grid_path):
        full_path = os.path.join(grid_path, entry)
        run_name = entry.replace('.npy', '') if entry.endswith('.npy') else entry
        if filter and not filter in run_name:
            print(f"Skipping {run_name} because it doesn't contain {filter}")
            continue
        if name and not run_name.startswith(f"{name}_"):
            print(f"Skipping {run_name} because it doesn't start with {name}_")
            continue
        if n_tasks is not None and f"_t{n_tasks}_" not in run_name:
            print(f"Skipping {run_name} because it doesn't have {n_tasks} tasks")
            continue
        if seed is not None and not run_name.endswith(f"_s{seed}"):
            print(f"Skipping {run_name} because it doesn't have seed {seed}")
            continue

        acc_matrix = compute_accuracy_matrix(full_path)

        num_tasks = acc_matrix.shape[0]

        final_avg_acc = float(np.mean(acc_matrix[-1, :]))

        forgetting_per_task = []
        for j in range(num_tasks - 1):
            max_past = np.max(acc_matrix[j:-1, j])
            final_acc = acc_matrix[-1, j]
            forgetting_per_task.append(max_past - final_acc)

        avg_forgetting = float(np.mean(forgetting_per_task)) if forgetting_per_task else 0.0
        t1_forgetting = float(forgetting_per_task[0]) if forgetting_per_task else 0.0

        method_name, task_number, seed_number = get_formatted_method_name(run_name)

        records.append({
            "run_name": run_name,
            "formatted_name": f"{method_name} | Tasks: {task_number} | Seed: {seed_number}",
            "avg_acc": final_avg_acc,
            "avg_forgetting": avg_forgetting,
            "t1_forgetting": t1_forgetting
        })
        matrices[run_name] = acc_matrix

    if not records:
        print("No result found.")
        return None

    df = pd.DataFrame(records)

    sorted = df.sort_values(by=sorted_by, ascending=False)

    print("=" * 75)
    print(f"Plotting all {len(df.index)} results sorted by {sorted_by}")
    print("=" * 75)
    mean_acc = df["avg_acc"].mean()
    std_acc = df["avg_acc"].std()
    print("Mean Accuracy and StD for all runs: ", f"{mean_acc:.2f}","|", f"{std_acc:.2f}")
    print("=" * 75)
    mean_forgetting = df["avg_forgetting"].mean()
    std_forgetting = df["avg_forgetting"].std()
    print("Mean Forgetting and StD for all runs: ", f"{mean_forgetting:.2f}","|", f"{std_forgetting:.2f}")
    print("=" * 75)
    
    if plot_results:
      print("Plotting results...\n")
      for _, row in sorted.iterrows():
        print(f"Method: {row['formatted_name']}")
        show_results(row["run_name"], results_dir)
        print("\n")
        print("=" * 75)


def run_grid_search(
    method_name,
    param_grid,
    build_strategy_fn,
    benchmark,
    project_path,
    local_results_dir,
    max_tasks,
    seed,
    show_plots = False
):
    """Run an exhaustive grid search over param_grid, skipping completed runs and cleaning GPU VRAM between runs."""
    dest_dir = os.path.join(project_path, "results-avalanche")
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    total_runs = len(combinations)

    for idx, params in enumerate(combinations, 1):
        base_name = build_run_name(method_name, params, seed, max_tasks)
        run_path = os.path.join(f"grid-{method_name}", base_name)
        print(f"\n>>> [{method_name.upper()}] Run {idx}/{total_runs}: {run_path}")

        if os.path.exists(os.path.join(dest_dir, run_path, "final_metrics.json")):
            print("[SKIP] Already completed on Drive.")
            continue

        strategy = None
        evaluator = None
        extra_objs = None
        log_file = None

        try:
            setup_environment(project_path, seed, local_results_dir)
            evaluator, log_file = get_evaluator(
                run_path, local_results_dir, params, max_tasks, seed=seed
            )
            strategy, extra_objs = build_strategy_fn(params, evaluator)

            run_experiment(
                strategy,
                benchmark,
                run_path,
                log_file,
                project_path,
                local_results_dir,
                max_tasks,
            )
            if show_plots:
                show_results(run_path, project_path)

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
    method_name,
    params,
    seeds,
    build_strategy_fn,
    project_path,
    local_results_dir,
    max_tasks=CIFAR_NUM_TASKS,
    data_path="/content",
    benchmark=None,
    show_plots=False,
):
    """Run an experiment across multiple seeds inside results-avalanche/MULTI-SEEDS-TRAINING-{method_name}."""
    dest_dir = os.path.join(project_path, "results-avalanche")
    parent_folder = f"MULTI-SEEDS-TRAINING-{method_name}"
    total_seeds = len(seeds)
    all_results = {}

    for idx, seed in enumerate(seeds, 1):
        base_name = build_run_name(method_name, params, seed=seed, n_tasks=max_tasks)
        run_path = os.path.join(parent_folder, base_name)
        print(f"\n>>> [{method_name.upper()}] Seed {idx}/{total_seeds} (seed={seed}): {run_path}")

        if os.path.exists(os.path.join(dest_dir, run_path, "final_metrics.json")):
            print("[SKIP] Already completed on Drive.")
            continue

        strategy = None
        evaluator = None
        extra_objs = None
        log_file = None
        current_benchmark = None

        try:
            setup_environment(project_path, seed=seed, local_dir=local_results_dir, data_path=data_path)

            current_benchmark = (
                benchmark
                if benchmark is not None
                else get_cifar100_benchmark(data_path=data_path, n_tasks=max_tasks, seed=seed)
            )

            evaluator, log_file = get_evaluator(
                run_path, local_results_dir, params, max_tasks, seed=seed
            )
            strategy, extra_objs = build_strategy_fn(params, evaluator)

            res = run_experiment(
                strategy,
                current_benchmark,
                run_path,
                log_file,
                project_path,
                local_results_dir,
                max_tasks,
            )
            all_results[seed] = res

            if show_plots:
                show_results(run_path, project_path)

        finally:
            if log_file and not log_file.closed:
                log_file.flush()
                log_file.close()

            if isinstance(extra_objs, (list, dict, set)):
                extra_objs.clear()
            if evaluator is not None and hasattr(evaluator, "loggers"):
                evaluator.loggers.clear()

            del strategy, extra_objs, evaluator, current_benchmark
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

    return all_results



class _PyTorchTaskDataset(torch.utils.data.Dataset):

    def __init__(self, avalanche_dataset, include_task_id=False):
        self.ds = avalanche_dataset # reference to the original Avalanche dataset (avoid memory overhead)
        self.include_task_id = include_task_id # flag to include task ID in the returned items (avalanche dataset returns (x, y, task_id) by default)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx] # ask to avalanche dataset for the item at index idx
        return (item[0], item[1], item[2]) if self.include_task_id else (item[0], item[1])


def get_cifar100_datasets(data_path="/content", n_tasks=10, seed=SEED, include_task_id=False):

    bm = get_cifar100_benchmark(data_path=data_path, n_tasks=n_tasks, seed=seed) # create the avalanche benchmark

    return {
        "train_datasets": [_PyTorchTaskDataset(exp.dataset, include_task_id) for exp in bm.train_stream],
        "test_datasets":  [_PyTorchTaskDataset(exp.dataset, include_task_id) for exp in bm.test_stream],
        "classes_per_exp": [list(exp.classes_in_this_experience) for exp in bm.train_stream],
        "class_order": list(bm.classes_order),
        "n_tasks": n_tasks,
    }

# Plugins for masking logits as in l2p 
class MaskedCrossEntropy(nn.Module):
    def __init__(self, num_classes: int = 100, mode: str = "train_mask"):
        super().__init__()
        self.num_classes = num_classes
        self.mode = mode
        self.current_classes = None
        self.task_mask = None
        self.eval()  # Disattiva la maschera di default finché non inizia il training

    def set_current_classes(self, classes, device):
        self.current_classes = torch.tensor(list(classes), device=device, dtype=torch.long)
        mask = torch.full((1, self.num_classes), float("-inf"), device=device)
        mask[:, self.current_classes] = 0.0
        self.task_mask = mask

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not self.training or self.mode == "none" or self.task_mask is None:
            return F.cross_entropy(logits, targets)

        if self.mode == "train_mask":
            return F.cross_entropy(logits + self.task_mask, targets)

        if self.mode == "replay_no_mask":
            is_current = torch.isin(targets, self.current_classes)
            masked_logits = torch.where(
                is_current.unsqueeze(1),
                logits + self.task_mask,
                logits,
            )
            return F.cross_entropy(masked_logits, targets)

        raise ValueError(f"Modalita' non supportata: {self.mode}")


class TaskMaskPlugin(SupervisedPlugin):
    def __init__(self, criterion: MaskedCrossEntropy, reset_optimizer: bool = True):
        super().__init__()
        self.criterion = criterion
        self.reset_optimizer = reset_optimizer
        self._exp_counter = 0
        self._was_training = False

    def before_training_exp(self, strategy, **kwargs):
        self.criterion.train()
        classes = strategy.experience.classes_in_this_experience
        self.criterion.set_current_classes(classes, device=strategy.device)

        if self.reset_optimizer and self._exp_counter > 0:
            strategy.optimizer.state.clear()
        self._exp_counter += 1

    def before_training_epoch(self, strategy, **kwargs):
        self.criterion.train()

    def before_eval(self, strategy, **kwargs):
        self._was_training = self.criterion.training
        self.criterion.eval()

    def before_eval_exp(self, strategy, **kwargs):
        self.criterion.eval()

    def after_eval(self, strategy, **kwargs):
        if self._was_training:
            self.criterion.train()

# Plugin to reset optimizers after every task for FT-seq
class ResetOptimizerPlugin(SupervisedPlugin):
    def before_training_exp(self, strategy, **kwargs):
        if strategy.clock.train_exp_counter > 0:
            strategy.optimizer.state.clear()
