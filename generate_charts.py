from pathlib import Path
import re
import statistics
import matplotlib.pyplot as plt

PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)

algorithms = ["ippo", "mappo"]
seeds = [0, 1, 2]

def read_evaluation(folder):
    values = []

    for file in sorted(Path(folder).glob("test_*.log")):
        text = file.read_text(errors="ignore")
        match = re.search(r"test_return_mean:\s*([0-9.]+)", text)

        if match:
            values.append(float(match.group(1)))

    return values

def read_training(file):
    points = []
    current_step = None

    if not Path(file).exists():
        return points

    for line in Path(file).read_text(errors="ignore").splitlines():
        step_match = re.search(r"t_env:\s+(\d+)", line)

        if step_match:
            current_step = int(step_match.group(1))

        reward_match = re.search(
            r"test_return_mean:\s*([0-9.]+)",
            line
        )

        if reward_match and current_step is not None:
            points.append(
                (
                    current_step,
                    float(reward_match.group(1))
                )
            )

    return points

datasets = {
    "Original": {
        "evaluation": "evaluation",
        "logs": "logs"
    },
    "Retrained": {
        "evaluation": "evaluation/retrained",
        "logs": "logs/retrained"
    }
}

colors = {
    ("Original", "ippo"): "#4C78A8",
    ("Original", "mappo"): "#F58518",
    ("Retrained", "ippo"): "#72B7B2",
    ("Retrained", "mappo"): "#E45756"
}

results = {}

for dataset, paths in datasets.items():
    results[dataset] = {}

    for algorithm in algorithms:
        results[dataset][algorithm] = {}

        for seed in seeds:
            folder = (
                f"{paths['evaluation']}/"
                f"{algorithm}_seed{seed}"
            )

            results[dataset][algorithm][seed] = read_evaluation(folder)

# Chart 1: results by seed
labels = []
means = []
bar_colors = []

for dataset in datasets:
    for algorithm in algorithms:
        for seed in seeds:
            values = results[dataset][algorithm][seed]

            if values:
                labels.append(
                    f"{dataset}\n{algorithm.upper()}-{seed}"
                )
                means.append(statistics.mean(values))
                bar_colors.append(colors[(dataset, algorithm)])

plt.figure(figsize=(12, 6))
bars = plt.bar(labels, means, color=bar_colors)

plt.ylabel("Mean deliveries per episode")
plt.title("Deliveries by Algorithm and Training Seed")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, means):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.003,
        f"{value:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.savefig(PLOTS / "deliveries_by_seed.png", dpi=200)
plt.close()

# Chart 2: algorithm comparison
labels = []
averages = []
errors = []
bar_colors = []

for dataset in datasets:
    for algorithm in algorithms:
        seed_means = []

        for seed in seeds:
            values = results[dataset][algorithm][seed]

            if values:
                seed_means.append(statistics.mean(values))

        if seed_means:
            labels.append(f"{dataset}\n{algorithm.upper()}")
            averages.append(statistics.mean(seed_means))
            errors.append(max(seed_means) - min(seed_means))
            bar_colors.append(colors[(dataset, algorithm)])

plt.figure(figsize=(9, 6))
bars = plt.bar(
    labels,
    averages,
    yerr=errors,
    capsize=5,
    color=bar_colors
)

plt.ylabel("Mean deliveries per episode")
plt.title("Average IPPO and MAPPO Performance")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, averages):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.003,
        f"{value:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.savefig(PLOTS / "algorithm_comparison.png", dpi=200)
plt.close()

# Chart 3: delivery success rate
labels = []
success_rates = []
bar_colors = []

for dataset in datasets:
    for algorithm in algorithms:
        for seed in seeds:
            values = results[dataset][algorithm][seed]

            if values:
                success_rate = (
                    sum(value > 0 for value in values)
                    / len(values)
                    * 100
                )

                labels.append(
                    f"{dataset}\n{algorithm.upper()}-{seed}"
                )
                success_rates.append(success_rate)
                bar_colors.append(colors[(dataset, algorithm)])

plt.figure(figsize=(12, 6))
bars = plt.bar(labels, success_rates, color=bar_colors)

plt.ylabel("Episodes with delivery (%)")
plt.title("Delivery Success Rate")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, success_rates):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{value:.1f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig(PLOTS / "delivery_success_rate.png", dpi=200)
plt.close()

# Chart 4: training curves
plt.figure(figsize=(12, 7))

for dataset, paths in datasets.items():
    for algorithm in algorithms:
        all_curves = []

        for seed in seeds:
            if dataset == "Original":
                log_file = (
                    f"logs/{algorithm}_full_seed_{seed}.log"
                )
            else:
                log_file = (
                    f"logs/retrained/{algorithm}_seed_{seed}.log"
                )

            curve = read_training(log_file)

            if curve:
                all_curves.append(curve)

                x = [point[0] for point in curve]
                y = [point[1] for point in curve]

                plt.plot(
                    x,
                    y,
                    color=colors[(dataset, algorithm)],
                    alpha=0.2
                )

        if all_curves:
            grouped = {}

            for curve in all_curves:
                for step, reward in curve:
                    grouped.setdefault(step, []).append(reward)

            mean_curve = sorted(
                (
                    step,
                    statistics.mean(rewards)
                )
                for step, rewards in grouped.items()
            )

            x = [point[0] for point in mean_curve]
            y = [point[1] for point in mean_curve]

            plt.plot(
                x,
                y,
                color=colors[(dataset, algorithm)],
                linewidth=2.5,
                label=f"{dataset} {algorithm.upper()}"
            )

plt.xlabel("Environment steps")
plt.ylabel("Evaluation return")
plt.title("Training Evaluation Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS / "training_curves.png", dpi=200)
plt.close()

print("Charts generated successfully.")
print("Saved in:", PLOTS.resolve())

for chart in sorted(PLOTS.glob("*.png")):
    print(chart)
