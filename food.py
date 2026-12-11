import matplotlib.pyplot as plt

# Dataset format:
# [Name, Energy_kcal, Sugars_g, SatFat_g, Sodium_mg, Fibre_g, Protein_g, GroundTruth]

SAMPLE_FOOD_DATASET = [
    ["Apple (Fresh)", 52, 10.3, 0.1, 1.0, 2.4, 0.3, "Low"],
    ["Whole Milk", 61, 4.8, 2.3, 44.0, 0.0, 3.2, "Low"],
    ["Cheddar Cheese", 403, 0.5, 21.1, 621.0, 0.0, 25.0, "Moderate"],
    ["Potato Crisps", 536, 0.6, 3.1, 526.0, 4.2, 6.1, "High"],
    ["Fizzy Soda", 42, 10.6, 0.0, 11.0, 0.0, 0.0, "High"],
    ["Oatmeal Porridge", 68, 0.5, 0.7, 2.0, 1.7, 2.4, "Low"],
    ["Dark Chocolate 85%", 598, 14.0, 24.0, 20.0, 11.0, 8.8, "Moderate"],
    ["Processed White Bread", 265, 5.0, 0.9, 490.0, 2.7, 9.0, "Moderate"],
    ["Salted Roasted Peanuts", 585, 4.7, 8.8, 420.0, 8.5, 23.7, "Moderate"],
    ["Energy Drink", 45, 11.0, 0.0, 180.0, 0.0, 0.0, "High"],
]

RISK_LEVELS = ["Low", "Moderate", "High"]
RISK_TO_NUMBER = {"Low": 0, "Moderate": 1, "High": 2}


class RuleBasedAI:
    @staticmethod
    def classify_RB_FOL(item):
        _, energy, sugars, satfat, sodium, fibre, protein, _ = item

        if sugars > 10.0 or satfat > 5.0 or sodium > 500.0 or energy > 450:
            return "High"
        elif sugars < 5.0 and satfat < 1.5 and sodium < 120.0:
            return "Low"
        else:
            return "Moderate"

    @staticmethod
    def classify_RB_WCP(item):
        _, energy, sugars, satfat, sodium, fibre, protein, _ = item

        p_sugars = min(100.0, (sugars / 22.5) * 100) * 0.30
        p_satfat = min(100.0, (satfat / 5.0) * 100) * 0.25
        p_sodium = min(100.0, (sodium / 600.0) * 100) * 0.30
        p_energy = min(100.0, (energy / 400.0) * 100) * 0.15
        raw_penalty = p_sugars + p_satfat + p_sodium + p_energy

        fibre_credit = min(30.0, fibre * 3.0)
        protein_credit = min(20.0, protein)
        dri = max(0.0, raw_penalty - fibre_credit - protein_credit)

        if dri >= 55.0:
            return "High"
        elif dri >= 28.0:
            return "Moderate"
        else:
            return "Low"


def run_experiments():
    names = [item[0] for item in SAMPLE_FOOD_DATASET]
    truths = [item[7] for item in SAMPLE_FOOD_DATASET]
    fol_predictions = [
        RuleBasedAI.classify_RB_FOL(item) for item in SAMPLE_FOOD_DATASET
    ]
    wcp_predictions = [
        RuleBasedAI.classify_RB_WCP(item) for item in SAMPLE_FOOD_DATASET
    ]

    total = len(SAMPLE_FOOD_DATASET)
    fol_accuracy = (
        sum(pred == truth for pred, truth in zip(fol_predictions, truths))
        / total
        * 100
    )
    wcp_accuracy = (
        sum(pred == truth for pred, truth in zip(wcp_predictions, truths))
        / total
        * 100
    )

    print("=== RULE-BASED AI EXPERIMENT RESULTS ===")
    for name, truth, fol, wcp in zip(
        names, truths, fol_predictions, wcp_predictions
    ):
        print(f"{name:<25} | Truth: {truth:<8} | FOL: {fol:<8} | WCP: {wcp:<8}")

    print(f"\nRB-FOL accuracy: {fol_accuracy:.1f}%")
    print(f"RB-WCP accuracy: {wcp_accuracy:.1f}%")

    # Create three charts
    fig, (ax_accuracy, ax_food, ax_counts) = plt.subplots(
        3,
        1,
        figsize=(15, 18),
        gridspec_kw={"height_ratios": [1, 2, 1.3]},
    )
    fig.suptitle(
        "Food Dietary Risk Classification",
        fontsize=20,
        fontweight="bold",
    )

    # Chart 1: Accuracy comparison
    model_names = ["RB-FOL", "RB-WCP"]
    accuracies = [fol_accuracy, wcp_accuracy]
    bars = ax_accuracy.bar(
        model_names, accuracies, color=["royalblue", "darkorange"]
    )
    ax_accuracy.set_title("Sample Accuracy", fontsize=16)
    ax_accuracy.set_ylabel("Accuracy (%)")
    ax_accuracy.set_ylim(0, 110)
    ax_accuracy.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, accuracy in zip(bars, accuracies):
        ax_accuracy.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{accuracy:.1f}%",
            ha="center",
            fontweight="bold",
        )

    # Chart 2: Risk classification for each food
    x_positions = list(range(len(names)))
    series = [
        ("Ground truth", truths, -0.2, "black", "o"),
        ("RB-FOL", fol_predictions, 0, "royalblue", "s"),
        ("RB-WCP", wcp_predictions, 0.2, "darkorange", "^"),
    ]

    for label, predictions, offset, color, marker in series:
        y_values = [RISK_TO_NUMBER[p] for p in predictions]
        ax_food.scatter(
            [x + offset for x in x_positions],
            y_values,
            label=label,
            color=color,
            marker=marker,
            s=100,
        )

    ax_food.set_title("Risk Classification by Food", fontsize=16)
    ax_food.set_ylabel("Risk level")
    ax_food.set_yticks([0, 1, 2])
    ax_food.set_yticklabels(RISK_LEVELS)
    ax_food.set_xticks(x_positions)
    ax_food.set_xticklabels(names, rotation=35, ha="right")
    ax_food.set_ylim(-0.5, 2.5)
    ax_food.grid(axis="y", linestyle="--", alpha=0.4)
    ax_food.legend()

    # Chart 3: Number of foods in each risk category
    methods = [
        ("Ground truth", truths),
        ("RB-FOL", fol_predictions),
        ("RB-WCP", wcp_predictions),
    ]
    colors = ["seagreen", "orange", "crimson"]
    bar_width = 0.23

    for i, (method_name, predictions) in enumerate(methods):
        counts = [predictions.count(level) for level in RISK_LEVELS]
        positions = [
            category_index + (i - 1) * bar_width
            for category_index in range(len(RISK_LEVELS))
        ]
        bars = ax_counts.bar(
            positions,
            counts,
            width=bar_width,
            label=method_name,
            color=colors[i],
        )

        for bar in bars:
            height = bar.get_height()
            ax_counts.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.2,
                f"{int(height)}",
                ha="center",
                va="bottom",
            )

    ax_counts.set_title("Foods per Risk Category", fontsize=16)
    ax_counts.set_ylabel("Number of foods")
    ax_counts.set_xticks(range(len(RISK_LEVELS)))
    ax_counts.set_xticklabels(RISK_LEVELS)
    ax_counts.set_ylim(0, total + 2)
    ax_counts.grid(axis="y", linestyle="--", alpha=0.4)
    ax_counts.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("dietary_risk_results.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    run_experiments()
