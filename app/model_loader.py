import torch
import torchvision.models as models

def load_model():
    model = models.resnet50(pretrained=True)
    model.eval()

    # Remove final classification layer
    model = torch.nn.Sequential(*list(model.children())[:-1])

    return model
