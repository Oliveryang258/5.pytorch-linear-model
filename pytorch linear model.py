import torch
#步骤一：准备数据集
#创建初始数据集，将x，y都构造为一个3x1的向量
#这里x_data实际上是一个batch这个batch有三个样本(三行)，每个样本一个输入特征(一列)
x_data = torch.Tensor([[1.0],[2.0],[3.0]])
y_data = torch.Tensor([[2.0],[4.0],[6.0]])

#步骤二：使用类来设计模型
#这里括号里面的torch.nn.Module代表着LinearModel继承了torch.nn.Module的所有属性，所以在这个类里面就能使用torch.nn.Module的所有函数
#即LinearModel为子类torch.nn.Module为父类
class LinearModel(torch.nn.Module):
    def __init__(self):
        #super()函数的作用是获取父类
        #在这里它的作用就是获取LinearModel的父类，即torch.nn.Module并且使用它的init函数
        super(LinearModel,self).__init__()

        #这里实际上是构建了神经网络中的一个层，这个层的名字被命名为linear
        #这里的(1,1)表示了对于单个样本。这个层期望样本有1个输入特征，并且他会为每个样本计算出一个输出特征
        #创建完这个层以后，这个层内部已经自动创建了一个1x1的w和一个1x1的b
        self.linear = torch.nn.Linear(1,1)

    #这里是重定义forward函数
    #在pytorch的源代码中forward函数内部是空的，forward函数要怎么实现必须需要自己定义
    def forward(self,x):
        #self.linear(x)的本质是把x作为输入的样本，让里面的所有内容经过这个层
        #所以使用这个函数就有了前面几次写出的的计算前馈的作用
        #调用这一层就相当于进行了一个y = x*w + b的线性运算
        y_pred = self.linear(x)
        return y_pred
#创建一个模型    
model = LinearModel()

#步骤三：通过pytorch里的接口来创建损失计算和优化器
#在batch数量基本没有大偏差的情况下不开平均的效果不会有什么影响
criterion = torch.nn.MSELoss(reduction='sum')

#这里的lr即为学习率
#这里建立了一个优化器，后续的功能得调用它下面的函数
optimizer = torch.optim.SGD(model.parameters(),lr=0.01)

#步骤四,利用前馈函数，反馈函数，更新函数来构造训练循环
for epoch in range(1000):
    #在这里我们把model这个对象当做了函数来调用
    #python在看到这里会自动将其转换为y_pred = model.__call__(x_data)
    #因为model是LinearModel的实例，LinearModel又继承自nn.Module，而在那当中已经定义好了call方法
    #在那里经过pytorch自身的处理会最终调用你的forward函数
    #所以在这里最好的方式就是只写model()而不是使用model.forward
    y_pred = model(x_data)
    loss = criterion(y_pred,y_data)
    print(epoch,loss.item())
    #清空旧的梯度
    optimizer.zero_grad()
    #计算新的梯度
    loss.backward()
    #更新参数，即做到了w = w - lr*grad
    optimizer.step()

print('w = ',model.linear.weight.item())
print('b = ',model.linear.bias.item())

#最后提供测试集的数据来验证模型的有效性
x_test = torch.Tensor([[4.0]])
y_test = model(x_test)
print('y_pred = ',y_test.data)