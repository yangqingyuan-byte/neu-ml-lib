import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

# 定义超参数
INPUT_SIZE = 28 * 28  # 784
HIDDEN_1_SIZE = 512
HIDDEN_2_SIZE = 256
OUTPUT_SIZE = 10
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 10
DROPOUT_RATE = 0.5
L2_LAMBDA = 0.001 # L2正则化系数

# 检查是否有可用的GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据加载和预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 定义神经网络模型
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # 全连接层
        self.fc1 = nn.Linear(INPUT_SIZE, HIDDEN_1_SIZE)
        self.fc2 = nn.Linear(HIDDEN_1_SIZE, HIDDEN_2_SIZE)
        self.fc3 = nn.Linear(HIDDEN_2_SIZE, OUTPUT_SIZE)
        # Dropout层
        self.dropout = nn.Dropout(p=DROPOUT_RATE)

    def forward(self, x):
        # 将输入展平为一维向量
        x = x.view(-1, INPUT_SIZE)
        # 第一个隐藏层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        # 第二个隐藏层
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        # 输出层，不使用Softmax，因为CrossEntropyLoss已包含
        x = self.fc3(x)
        return x

# 实例化模型、损失函数和优化器
model = Net().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=L2_LAMBDA)

# 训练模型
def train(model, device, train_loader, optimizer, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')

# 测试模型
def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({100. * correct / len(test_loader.dataset):.0f}%)\n')

# 运行训练和测试
for epoch in range(1, EPOCHS + 1):
    train(model, device, train_loader, optimizer, epoch)
test(model, device, test_loader)
