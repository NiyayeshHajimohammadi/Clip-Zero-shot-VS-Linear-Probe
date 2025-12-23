import open_clip
import torch
from torchvision import datasets,transforms
from torch.utils.data import DataLoader

device= 'cuda' if torch.cuda.is_available() else 'cpu'
model, _, preprocess= open_clip.create_model_and_transforms(
    'ViT-B-16',
    pretrained="openai"
)
model= model.to(device)
model.eval()
tokenizer = open_clip.get_tokenizer('ViT-B-16')
# print(preprocess)
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711)
    )
])

test_dataset= datasets.MNIST(
    root='.\data',
    train= False,
    download=True,
    transform=transform
)
test_loader= DataLoader(test_dataset,batch_size=64,shuffle=False)

class_names = ['zero','one','two','three','four','five','six','seven','eight','nine']
templates = [
    "a photo of the digit {}",
    "a photo of the number {}",
    "a handwritten digit {}",
    "the number {} written by hand",
    "a handwritten number {}",
    "a grayscale image of handwritten number {}",
    "a photo of a handwritten number {}",
    "a black and white photo of the number {}",
    "a hand-drawn number {}",
    "a close-up of the number {}",
    "the number {} written on paper",
    "a picture of the number {}",
    "a drawing of the number {}",
    "a sketch of the number {}"
]
best_templates_acc=0
best_template=''
for template in templates:
    prompts= [template.format(c) for c in class_names]
    with torch.no_grad():
        text_tokens = torch.cat([tokenizer(p) for p in prompts]).to(device)
        text_features= model.encode_text(text_tokens)
        text_features= text_features/text_features.norm(dim=-1, keepdim=True)
    total=0
    correct=0 
    with torch.no_grad():
        for images, labels in test_loader:
            images= images.to(device)
            labels= labels.to(device)
            
            image_features= model.encode_image(images)
            image_features= image_features/image_features.norm(dim=-1, keepdim=True)
            similarity= image_features@ text_features.T 
            predictions= similarity.argmax(dim=1)
            correct+= (predictions==labels).sum().item()
            total+= labels.size(0)

    accuracy = correct / total * 100
    if best_templates_acc< accuracy:
        best_templates_acc= accuracy
        best_template=template
    print(f"Template: '{template}' --> Accuracy: {accuracy:.2f}%")

class_name_digit= [i for i in range(0,10)]
prompts= [template.format(c) for c in class_name_digit]
with torch.no_grad():
    text_tokens= tokenizer(prompts).to(device)
    text_features= model.encode_text(text_tokens)
    text_features= text_features/text_features.norm(dim=-1, keepdim=True)
total=0
correct=0 
with torch.no_grad():
    for images, labels in test_loader:
        images= images.to(device)
        labels= labels.to(device)
        
        image_features= model.encode_image(images)
        image_features= image_features/image_features.norm(dim=-1, keepdim=True)
        similarity= image_features@ text_features.T 
        predictions= similarity.argmax(dim=1)
        correct+= (predictions==labels).sum().item()
        total+= labels.size(0)

accuracy = correct / total * 100
print(f"Template: '{template} With Class Names {class_name_digit}' --> Accuracy: {accuracy:.2f}%")