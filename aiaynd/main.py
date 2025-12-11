import torch
from torch import nn
from torch import optim
from torch import functional as F

lr = 0.01
EPOCHS = 10
DEVICE = "mps" if torch.mps.is_available() else "gpu"

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear()
    
    def forward(self, xb):
        return self.layer(xb)

def accuracy(preds, truth):
    return None

def fit(self, model, optimizer, X_trian, y_train, X_test, y_test):

    X_train = X_trian.to(DEVICE)
    y_train = y_train.to(DEVICE)
    X_test = X_test.to(DEVICE)
    y_test = y_test.to(DEVICE)
    
    for epoch in range(EPOCHS):
        model.train()
        preds = model(X_train)
        loss =  nn.CrossEntropyLoss(preds, y_train)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        with torch.no_grad():
            test_preds = model(X_test)
            test_loss = nn.CrossEntropyLoss(test_preds, y_train)

        if epoch % 5 == 0:
            acc = accuracy(test_preds, y_test)
            print(f"Epoch  Test Loss {test_loss.item()} Tran Loss {loss.item()} Accuracy {acc}")




    


def get_model():
    model = Transformer()
    model = model.to(DEVICE)
    optimizer = optim.SGD(params=model.parameters(), lr=lr)
    return model, optimizer


model, optimizer = get_model()
