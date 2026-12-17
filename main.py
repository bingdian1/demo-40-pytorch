from train import train


def main():
    train(
        num_class=10,
        train_dir="data/training_img",
        test_dir="data/test_img",
        epochs=50,
    )


if __name__ == "__main__":
    main()
