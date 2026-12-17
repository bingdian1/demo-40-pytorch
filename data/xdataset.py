import os  # 用于读取目录内容和拼接文件路径。

from PIL import Image  # 用于打开图片文件。
from PIL.ImageOps import grayscale
from torch.utils.data import Dataset  # PyTorch 自定义数据集的基类。
from torchvision import transforms  # 提供图片缩放和张量转换操作。


class XDataset(Dataset):  # 定义图片数据集，并继承 PyTorch 的 Dataset。
    def __init__(self, root_dir):  # 初始化数据集，root_dir 是图片所在目录。
        self.root_dir = os.path.expanduser(root_dir)  # 展开路径中的 ~，并保存图片目录。
        self.image_size = (32, 32)  # 规定每张图片统一调整为 32×32 像素。
        self.transforms = [  # 按顺序保存图片预处理操作。
            transforms.Resize(self.image_size),  # 将图片缩放到指定尺寸。
            transforms.ToTensor(),  # 将图片转换为 PyTorch 张量，并把像素缩放到 [0, 1]。
        ]  # 图片预处理操作列表结束。
        self.image_paths = []  # 保存图片完整路径的列表。
        self.labels = []  # 按图片路径顺序保存对应标签的列表。

        for file_name in sorted(os.listdir(self.root_dir)):  # 按文件名排序，逐个检查目录中的文件。
            if file_name.lower().endswith(".png"):  # 只处理 PNG 图片，忽略文件名大小写。
                label = int(file_name.split("_")[0])  # 取下划线前的数字为标签，例如 3_12.png 的标签是 3。
                self.image_paths.append(os.path.join(self.root_dir, file_name))  # 拼出图片完整路径并保存。
                self.labels.append(label)  # 保存当前图片的标签，使它与路径位置一一对应。

        if not self.image_paths:  # 如果没有找到 PNG 图片，就无法创建数据集。
            raise ValueError(f"目录中没有 PNG 图片: {self.root_dir}")  # 抛出错误并指出检查的目录。

        self.num_classes = max(self.labels) + 1  # 标签从 0 开始，因此类别数等于最大标签加 1。

    def __len__(self):  # 实现数据集长度接口，供 len(dataset) 和 DataLoader 使用。
        return len(self.image_paths)  # 返回图片总数。

    def __getitem__(self, index):  # 实现按索引读取样本的接口，DataLoader 会调用它。
        with Image.open(self.image_paths[index]) as source:  # 打开当前索引对应的图片文件。
            image = source.convert("L")  # 将图片转换为单通道灰度图。
            for transform in self.transforms:  # 按顺序遍历图片预处理操作。
                image = transform(image)  # 对图片执行当前预处理操作。

        return image, self.labels[index]  # 返回图片张量和对应标签。


__all__ = ["XDataset"]  # 指定从该模块公开导出的名称。
