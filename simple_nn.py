import torch
import torch.nn as nn # 用于构建神经网络层
import torch.optim as optim # 用于优化器
import numpy as np # 用于数据处理 (生成假数据)
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt # 用于绘图
# 添加这两行来解决中文字体问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# --- 1. 准备数据 ---
# 我们生成一些简单的线性数据：y = 2x + 1 + 噪声
print("--- 1. 准备数据 ---")
X_np = np.linspace(0, 10, 100).astype(np.float32) # 生成从0到10的100个点作为输入X
y_np = (2 * X_np + 1 + np.random.randn(100) * 2).astype(np.float32) # 生成对应的y，并加上一些随机噪声

print("X_np 的形状 (shape):", X_np.shape)

# 将NumPy数组转换为PyTorch张量
# PyTorch模型处理的是张量(Tensor)
X = torch.from_numpy(X_np).unsqueeze(1) # unsqueeze(1) 将形状从 (100,) 变为 (100, 1)
y = torch.from_numpy(y_np).unsqueeze(1) # unsqueeze(1) 将形状从 (100,) 变为 (100, 1)

print(f"X (输入数据) 形状: {X.shape}")
print(f"y (真实标签) 形状: {y.shape}")
print(f"X 的前5个值:\n{X[:5].T}")
print(f"X 的后5个值:\n{X[-5:].T}")
print(f"y 的前5个值:\n{y[:5].T}")

# --- 2. 定义神经网络模型 ---
# 这是一个最简单的神经网络，只有一个线性层 (本质上就是 y = wx + b)
print("\n--- 2. 定义神经网络模型 ---")
class SimpleLinearModel(nn.Module):
    def __init__(self):
        super(SimpleLinearModel, self).__init__()
        # 定义一个线性层：输入特征维度是1，输出特征维度也是1
        # 这意味着模型会学习一个权重 w 和一个偏置 b
        self.linear = nn.Linear(in_features=1, out_features=1)

    def forward(self, x):
        # 定义前向传播路径：输入x通过线性层
        return self.linear(x)

# 实例化我们的模型
model = SimpleLinearModel()
print("模型结构:\n", model)

# 打印初始的权重和偏置 (随机初始化的)
print("模型初始权重 (w):", model.linear.weight.item())
print("模型初始偏置 (b):", model.linear.bias.item())

# --- 3. 定义损失函数和优化器 ---
# 损失函数：衡量模型预测值与真实值之间的差距
# 这里我们用均方误差 (Mean Squared Error, MSE)，适用于回归问题
print("\n--- 3. 定义损失函数和优化器 ---")
criterion = nn.MSELoss()

# 优化器：根据损失函数的梯度来更新模型的权重和偏置
# 这里我们用随机梯度下降 (Stochastic Gradient Descent, SGD)
# model.parameters() 告诉优化器要优化模型的哪些参数
# lr (learning rate) 学习率，控制每次更新的步长
optimizer = optim.SGD(model.parameters(), lr=0.01)
print("损失函数: MSELoss")
print("优化器: SGD (学习率=0.01)")

# --- 4. 训练模型 ---
print("\n--- 4. 训练模型 ---")
num_epochs = 200 # 训练轮数

# 记录每次训练的损失值，用于可视化
losses = []

for epoch in range(num_epochs):
    # 前向传播：模型根据输入X进行预测
    outputs = model(X)

    # 计算损失：比较预测值outputs和真实值y
    loss = criterion(outputs, y)

    # 记录损失
    losses.append(loss.item())

    # 反向传播：计算损失相对于模型参数的梯度
    optimizer.zero_grad() # 首先清零之前的梯度
    loss.backward()       # 计算梯度

    # 更新模型参数：根据梯度和学习率调整权重和偏置
    optimizer.step()

    # 每20轮打印一次损失
    if (epoch + 1) % 20 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

print("\n模型训练完成！")
# 打印最终学习到的权重和偏置
print("模型最终权重 (w):", model.linear.weight.item())
print("模型最终偏置 (b):", model.linear.bias.item())

# --- 5. 进行预测和可视化 ---
print("\n--- 5. 进行预测和可视化 ---")
model.eval() # 将模型设置为评估模式 (在训练时通常有Dropout/BatchNorm等，评估时需要禁用)
with torch.no_grad(): # 在预测时不需要计算梯度，节省内存和计算
    predicted = model(X).numpy() # 使用训练好的模型进行预测，并转回NumPy数组

# 绘制原始数据点
plt.scatter(X_np, y_np, label='原始数据点', s=10)

# 绘制模型学习到的直线
plt.plot(X_np, predicted, color='red', label='模型拟合直线')

plt.xlabel('X')
plt.ylabel('y')
plt.title('简单的线性回归神经网络')
plt.legend()
plt.grid(True)
plt.show()

print("\nDemo 运行成功！你应该看到了一个散点图和一条拟合的红线。")