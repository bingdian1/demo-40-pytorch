import os

import torch
from torch.utils.data import DataLoader, TensorDataset

from data import XDataset
from loss import XLoss
from model import FC_Network
from ploting import plot_optimizer_comparison


OPTIMIZER_CONFIGS = [
    {
        "name": "SGD",
        "label": "SGD (lr=0.1)",
        "epochs": 200,
        "class": torch.optim.SGD,
        "kwargs": {"lr": 0.1},
    },
    {
        "name": "Momentum",
        "label": "Momentum (lr=0.03)",
        "epochs": 80,
        "class": torch.optim.SGD,
        "kwargs": {"lr": 0.03, "momentum": 0.9},
    },
    {
        "name": "NAG",
        "label": "NAG (lr=0.03)",
        "epochs": 80,
        "class": torch.optim.SGD,
        "kwargs": {"lr": 0.03, "momentum": 0.9, "nesterov": True},
    },
    {
        "name": "Adagrad",
        "label": "Adagrad (lr=0.01)",
        "epochs": 50,
        "class": torch.optim.Adagrad,
        "kwargs": {"lr": 0.01},
    },
    {
        "name": "Adadelta",
        "label": "Adadelta (lr=1.0)",
        "epochs": 60,
        "class": torch.optim.Adadelta,
        "kwargs": {"lr": 1.0},
    },
    {
        "name": "RMSprop",
        "label": "RMSprop (lr=0.01)",
        "epochs": 60,
        "class": torch.optim.RMSprop,
        "kwargs": {"lr": 0.01},
    },
    {
        "name": "Adam",
        "label": "Adam (lr=0.001)",
        "epochs": 40,
        "class": torch.optim.Adam,
        "kwargs": {"lr": 0.001},
    },
]


def cache_dataset(dataset):
    samples = [dataset[index] for index in range(len(dataset))]
    images = torch.stack([sample[0] for sample in samples])
    labels = torch.tensor([sample[1] for sample in samples], dtype=torch.long)
    return TensorDataset(images, labels)


def compare_optimizers(num_class, train_dir, test_dir, batch_size=64):
    train_dataset = cache_dataset(XDataset(train_dir))
    test_dataset = cache_dataset(XDataset(test_dir))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = XLoss()

    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
        print(f"训练设备: GPU ({torch.cuda.get_device_name(device)})")
    else:
        print("训练设备: CPU")

    initial_model = FC_Network(num_cla=num_class)
    initial_state = {
        name: value.detach().clone()
        for name, value in initial_model.state_dict().items()
    }
    histories = {}

    for config in OPTIMIZER_CONFIGS:
        optimizer_epochs = config["epochs"]
        plot_label = f"{config['label']}, {optimizer_epochs} epochs"
        model = FC_Network(num_cla=num_class)
        model.load_state_dict(initial_state)
        model.to(device)
        optimizer = config["class"](model.parameters(), **config["kwargs"])

        generator = torch.Generator().manual_seed(42)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        )
        test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

        history = {"loss": [], "train_accuracy": [], "test_accuracy": []}
        print(f"\n开始训练: {plot_label}", flush=True)

        for epoch in range(optimizer_epochs):
            model.train()
            epoch_loss = 0.0
            sample_count = 0
            train_correct = 0

            for data, label in train_loader:
                data = data.to(device)
                label = label.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, label)
                train_correct += (output.argmax(dim=1) == label).sum().item()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.detach().item() * label.size(0)
                sample_count += label.size(0)

            model.eval()
            test_correct = 0
            test_sample_count = 0
            with torch.no_grad():
                for data, label in test_loader:
                    data = data.to(device)
                    label = label.to(device)
                    output = model(data)
                    test_correct += (output.argmax(dim=1) == label).sum().item()
                    test_sample_count += label.size(0)

            average_loss = epoch_loss / sample_count
            train_accuracy = train_correct / sample_count
            test_accuracy = test_correct / test_sample_count
            history["loss"].append(average_loss)
            history["train_accuracy"].append(train_accuracy)
            history["test_accuracy"].append(test_accuracy)

            current_epoch = epoch + 1
            if current_epoch == 1 or current_epoch % 10 == 0:
                print(
                    f"{config['name']} Epoch [{current_epoch}/{optimizer_epochs}], "
                    f"Loss: {average_loss:.4f}, "
                    f"Train Accuracy: {train_accuracy:.2%}, "
                    f"Test Accuracy: {test_accuracy:.2%}",
                    flush=True,
                )

        histories[plot_label] = history

    plot_optimizer_comparison(histories)
    return histories


if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    compare_optimizers(
        num_class=10,
        train_dir=os.path.join(project_dir, "data", "training_img"),
        test_dir=os.path.join(project_dir, "data", "test_img"),
        batch_size=64,
    )
