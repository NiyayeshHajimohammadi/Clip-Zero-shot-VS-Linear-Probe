import torch
from torch import nn, optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import open_clip

device= 'cuda' if torch.cuda.is_available() else 'cpu'
model,_,preprocess= open_clip.create_model_and_transforms('ViT-B-16',
    pretrained="openai"
)
model=model.to(device)
model.eval()
transform= transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])
train_dataset= datasets.MNIST(
    root='.\data',
    train=True,
    download=True,
    transform=transform
)
test_dataset= datasets.MNIST(
    root='.\data',
    train=False,
    download=True,
    transform=transform
)
train_loader= DataLoader(train_dataset,batch_size=64,shuffle=True)
test_loader= DataLoader(test_dataset,batch_size=64,shuffle=False)
        
feature_dim= model.visual.output_dim 

num_classes=10
all_features = []
all_labels = []
with torch.no_grad():
    for images, labels in train_loader:
        images = images.to(device)
        features = model.encode_image(images)
        features = features / features.norm(dim=-1, keepdim=True)
        all_features.append(features.cpu())
        all_labels.append(labels)

train_features = torch.cat(all_features)
train_labels = torch.cat(all_labels)

torch.save(train_features, 'train_features.pt')
torch.save(train_labels, 'train_labels.pt')

all_features = []
all_labels = []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        features = model.encode_image(images)
        features = features / features.norm(dim=-1, keepdim=True)
        all_features.append(features.cpu())
        all_labels.append(labels)

test_features = torch.cat(all_features)
test_labels = torch.cat(all_labels)

torch.save(test_features, 'test_features.pt')
torch.save(test_labels, 'test_labels.pt')
print('test dataset features saved')

linear_probe= nn.Linear(feature_dim,num_classes).to(device)
criterion= nn.CrossEntropyLoss()
optimizer= optim.Adam(linear_probe.parameters(),lr=5e-2)
total_loss=0
epochs = 150
train_features = torch.load('train_features.pt').to(device)
train_labels = torch.load('train_labels.pt').to(device)

linear_probe.train()
for epoch in range(epochs):
    optimizer.zero_grad()
    logits = linear_probe(train_features)
    loss = criterion(logits, train_labels)
    loss.backward()
    optimizer.step()
    preds = logits.argmax(dim=1)
    correct = (preds == train_labels).sum().item()
    total = train_labels.size(0)
    accuracy = correct / total * 100

    print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f} - Train Accuracy: {accuracy:.2f}%")

        
total = 0
correct = 0
test_features = torch.load('test_features.pt').to(device)
test_labels = torch.load('test_labels.pt').to(device)
linear_probe.eval()
with torch.no_grad():
    logits = linear_probe(test_features)
    preds = logits.argmax(dim=1)
    correct = (preds == test_labels).sum().item()
    total = test_labels.size(0)

accuracy = correct / total * 100
print(f"Linear Probe Accuracy: {accuracy:.2f}%")
