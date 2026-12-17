import os

import torch
from torch.utils.data import DataLoader

from data import XDataset
from loss import XLoss
from model import FC_Network
from ploting import plot_loss_curve


def train(num_class, train_dir, test_dir, epochs):
    model = FC_Network(num_cla=num_class)  # 初始化全连接神经网络。

    train_dataset = XDataset(train_dir)  # 加载训练集。
    test_dataset = XDataset(test_dir)  # 加载测试集。
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)  # 创建训练数据加载器。
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)  # 创建测试数据加载器。

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 选择可用的训练设备。
    model.to(device)  # 将模型移动到训练设备。
    if device.type == "cuda":  # 检查是否使用 NVIDIA GPU。
        print(f"训练设备: GPU ({torch.cuda.get_device_name(device)})")  # 打印 GPU 名称。
    else:  # 当前没有可用的 CUDA GPU。
        print("训练设备: CPU")  # 打印当前使用 CPU。

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # 创建 Adam 优化器。

    # optimizer = torch.optim.SGD(model.parameters(),lr=0.05,momentum=0.9,)  # 创建 SGD 优化器。
    # optimizer = torch.optim.Adadelta(model.parameters(),lr=0.1)  # 创建 Adadelta 优化器。

    criterion = XLoss()  # 创建交叉熵损失函数。
    save_dir = "./weight"  # 设置模型权重保存目录。
    os.makedirs(save_dir, exist_ok=True)  # 目录不存在时自动创建。
    loss_history = []  # 保存每轮训练的平均损失，用于绘制下降曲线。
    train_accuracy_history = []  # 保存每轮训练准确率。
    test_accuracy_history = []  # 保存每轮测试准确率。

    for epoch in range(epochs):  # 按指定轮数重复训练。
        model.train(True)  # 设置为训练模式。
        epoch_loss = 0.0  # 累计当前轮所有批次的损失。
        sample_count = 0  # 累计当前轮处理的样本数。
        train_correct = 0  # 累计当前轮训练批次中预测正确的数量。
        for data, label in train_loader:  # 每次读取一批训练图片和标签。
            data = data.to(device)  # 将图片数据移动到训练设备。
            label = label.to(device)  # 将标签移动到训练设备。
            optimizer.zero_grad()  # 清除上一批数据留下的梯度。
            pre_out = model(data)  # 前向传播，得到模型预测结果。
            train_correct += (pre_out.argmax(dim=1) == label).sum().item()  # 累计训练批次的正确预测数。
            loss = criterion(pre_out, label)  # 根据预测结果和真实标签计算损失。
            loss.backward()  # 反向传播，计算梯度。
            optimizer.step()  # 使用梯度更新模型参数。
            epoch_loss += loss.detach().item() * label.size(0)  # 按批次大小累计损失。
            sample_count += label.size(0)  # 累计本批次的样本数。

        model.eval()  # 切换到评估模式。
        correct = 0  # 记录测试集中预测正确的数量。
        test_sample_count = 0  # 记录测试样本总数。
        with torch.no_grad():  # 评估时不计算梯度。
            for data, label in test_loader:  # 按批读取测试图片和标签。
                data = data.to(device)  # 将图片移动到训练设备。
                label = label.to(device)  # 将标签移动到训练设备。
                pre_out = model(data)  # 计算测试图片的预测结果。
                predicted = pre_out.argmax(dim=1)  # 取分数最高的类别作为预测标签。
                correct += (predicted == label).sum().item()  # 累计预测正确的数量。
                test_sample_count += label.size(0)  # 累计测试样本数量。

        accuracy = correct / test_sample_count  # 用正确数量除以测试样本总数，得到准确率。
        train_accuracy = train_correct / sample_count  # 计算当前轮训练批次上的准确率。
        average_loss = epoch_loss / sample_count  # 计算当前轮的平均训练损失。
        loss_history.append(average_loss)  # 记录当前轮的损失。
        train_accuracy_history.append(train_accuracy)  # 记录当前轮的训练准确率。
        test_accuracy_history.append(accuracy)  # 记录当前轮的测试准确率。
        current_epoch = epoch + 1  # 将从 0 开始的索引转换成从 1 开始的轮数。
        if current_epoch == 1 or current_epoch % 10 == 0:  # 第 1 轮以及之后每 10 轮打印一次。
            print(
                f"Epoch [{current_epoch}/{epochs}], "
                f"Loss: {average_loss:.4f}, "
                f"Train Accuracy: {train_accuracy:.2%}, "
                f"Test Accuracy: {accuracy:.2%}"
            )  # 打印平均损失、训练准确率和测试准确率。

        if current_epoch % 50 == 0:  # 每训练 50 轮保存一次模型参数。
            save_path = os.path.join(save_dir, f"weight_epoch_{current_epoch}.pth")  # 生成带轮数的权重文件名。
            torch.save(model.state_dict(), save_path)  # 保存当前模型参数。
            print(f"模型已保存到: {save_path}")  # 打印保存位置。

    if epochs % 50 != 0:  # 如果最后一轮不是 50 的倍数，也保存最终模型。
        save_path = os.path.join(save_dir, f"weight_epoch_{epochs}.pth")  # 使用最终轮数生成权重文件名。
        torch.save(model.state_dict(), save_path)  # 保存训练结束时的模型参数。
        print(f"最终模型已保存到: {save_path}")  # 打印最终权重的保存位置。

    optimizer_name = optimizer.__class__.__name__  # 获取实际使用的优化器名称。
    plot_loss_curve(
        loss_history,
        train_accuracy_history,
        test_accuracy_history,
        optimizer_name,
    )  # 绘制并保存包含优化器名称的损失和准确率曲线。

if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    train(
        num_class=10,
        train_dir=os.path.join(project_dir, "data", "training_img"),
        test_dir=os.path.join(project_dir, "data", "test_img"),
        epochs=50,
    )



    # python -m train.trainer
