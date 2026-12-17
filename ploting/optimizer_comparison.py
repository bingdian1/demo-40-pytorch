import os

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot_optimizer_comparison(histories, save_path=None):
    if not histories:
        raise ValueError("histories 不能为空")

    if save_path is None:
        save_path = os.path.join(os.path.dirname(__file__), "optimizer_comparison.png")

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    figure, axes = plt.subplots(4, 2, figsize=(18, 18))
    axes = axes.flatten()

    for index, (label, history) in enumerate(histories.items()):
        loss_axis = axes[index]
        accuracy_axis = loss_axis.twinx()
        epochs = range(1, len(history["loss"]) + 1)

        loss_line, = loss_axis.plot(
            epochs, history["loss"], color="royalblue", label="Loss"
        )
        train_line, = accuracy_axis.plot(
            epochs,
            history["train_accuracy"],
            color="darkorange",
            linestyle="--",
            label="Train Accuracy",
        )
        test_line, = accuracy_axis.plot(
            epochs,
            history["test_accuracy"],
            color="seagreen",
            linestyle="-.",
            label="Test Accuracy",
        )

        loss_axis.set_title(label)
        loss_axis.set_xlabel("Epoch")
        loss_axis.set_ylabel("Loss", color="royalblue")
        accuracy_axis.set_ylabel("Accuracy", color="darkorange")
        accuracy_axis.set_ylim(0, 1)
        accuracy_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        loss_axis.grid(True, linestyle="--", alpha=0.4)
        lines = [loss_line, train_line, test_line]
        loss_axis.legend(lines, [line.get_label() for line in lines], fontsize=8)

    for axis in axes[len(histories):]:
        axis.set_visible(False)

    figure.suptitle("Optimizer Comparison: Loss and Accuracy")
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    figure.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"优化器对比图已保存到: {save_path}")
