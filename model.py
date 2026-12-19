"""Train on a user-supplied dataset with independent, source-disjoint splits."""
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

WEIGHTS = EfficientNet_B0_Weights.DEFAULT


def build(pretrained=False):
    net=efficientnet_b0(weights=WEIGHTS if pretrained else None)
    net.requires_grad_(False)
    net.classifier[1]=nn.Linear(net.classifier[1].in_features,2)
    return net


def train():
    torch.manual_seed(10)
    train_set, validation = [ImageFolder('data/'+p,transform=WEIGHTS.transforms()) for p in ('train','val')]
    if train_set.class_to_idx!={'fake':0,'real':1} or validation.class_to_idx!=train_set.class_to_idx:
        raise ValueError('Expected fake and real subfolders in both splits.')
    net=build(True)
    net.eval()
    optimizer=torch.optim.Adam(net.classifier.parameters(),lr=.002)
    for epoch in range(4):
        net.classifier.train()
        for x,y in DataLoader(train_set,batch_size=16,shuffle=True):
            optimizer.zero_grad()
            loss=nn.functional.cross_entropy(net(x),y)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            hits=sum((net(x).argmax(1)==y).sum().item() for x,y in DataLoader(validation,batch_size=16))
        print(f'Epoch {epoch+1} • validation accuracy {hits/len(validation):.3f}')
    torch.save(net.state_dict(),'weights.pt')


@torch.inference_mode()
def scores(images):
    net=build()
    net.load_state_dict(torch.load('weights.pt',map_location='cpu',weights_only=True))
    net.eval()
    transform=WEIGHTS.transforms()
    return [net(transform(im).unsqueeze(0)).softmax(1)[0,0].item() for im in images]


if __name__=='__main__':
    train()
