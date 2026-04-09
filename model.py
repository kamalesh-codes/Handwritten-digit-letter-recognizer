import torch.nn as nn
import torch
import torch.nn.functional as F

class CNN(nn.Module):
  def __init__(self):
    super(CNN, self).__init__()

    self.conv1=nn.Conv2d(1, 32, 3, padding=1)
    self.btn1=nn.BatchNorm2d(32)
    self.conv2=nn.Conv2d(32, 64, 3, padding=1)
    self.btn2=nn.BatchNorm2d(64)
    self.conv3=nn.Conv2d(64, 128, 3, padding=1)
    self.btn3=nn.BatchNorm2d(128)
    self.pool=nn.MaxPool2d(2, 2)
    self.dropout = torch.nn.Dropout(p=0.5)

    self.fc1=nn.Linear(128*3*3,256)
    self.btn4=nn.BatchNorm1d(256)
    self.fc2=nn.Linear(256,128)
    self.btn5=nn.BatchNorm1d(128)
    self.fc3 = nn.Linear(128,47)

  def forward(self, x):
    x=self.pool(F.relu(self.btn1(self.conv1(x))))
    x=self.pool(F.relu(self.btn2(self.conv2(x))))
    x=self.pool(F.relu(self.btn3(self.conv3(x))))
    x=x.view(-1, 128*3*3)
    x=F.relu(self.btn4(self.fc1(x)))
    x = self.dropout(x)
    x=F.relu(self.btn5(self.fc2(x)))
    x = self.dropout(x)
    x=self.fc3(x)
    return x
  
  