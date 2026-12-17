import os

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot_loss_curve(
    loss_history,
    train_accuracy_history,
    test_accuracy_history,
    optimizer_name,
    save_path=None,
):
    if not loss_history or not train_accuracy_history or not test_accuracy_history:
        raise ValueError("loss 和 accuracy 历史记录不能为空")

    if save_path is None:
        save_path = os.path.join(os.path.dirname(__file__), "loss_curve.png")

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    epochs = range(1, len(loss_history) + 1)
    figure, loss_axis = plt.subplots(figsize=(8, 5))
    accuracy_axis = loss_axis.twinx()

    loss_line, = loss_axis.plot(epochs, loss_history, color="royalblue", label="Training Loss")
    train_accuracy_line, = accuracy_axis.plot(
        epochs, train_accuracy_history, color="darkorange", linestyle="--", label="Train Accuracy"
    )
    test_accuracy_line, = accuracy_axis.plot(
        epochs, test_accuracy_history, color="seagreen", linestyle="-.", label="Test Accuracy"
    )

    loss_axis.set_title(f"Training Loss and Accuracy ({optimizer_name})")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Loss", color="royalblue")
    accuracy_axis.set_ylabel("Accuracy", color="darkorange")
    accuracy_axis.set_ylim(0, 1)
    accuracy_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    loss_axis.grid(True, linestyle="--", alpha=0.4)

    lines = [loss_line, train_accuracy_line, test_accuracy_line]
    loss_axis.legend(lines, [line.get_label() for line in lines], loc="best")
    figure.tight_layout()
    figure.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Loss 和 accuracy 曲线已保存到: {save_path}")
