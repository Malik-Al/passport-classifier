import torch
import torch.nn as nn
from torchvision import models


def create_model(num_classes=3, freeze_backbone=True):
    """
    Создаёт модель на базе ResNet18 для классификации паспортов.
    
    num_classes — сколько у нас классов (3: not_passport, front, back)
    freeze_backbone — заморозить ли веса предобученной части
                      True = быстрее обучается, нужно меньше данных
                      False = точнее, но нужно больше данных и времени
    """
    # Загружаем ResNet18 с весами, обученными на ImageNet
    # weights=models.ResNet18_Weights.DEFAULT — современный способ
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # Замораживаем веса всех слоёв (опционально)
    # "Замораживаем" = эти веса не будут обновляться при обучении
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    
    # У ResNet18 последний слой называется .fc и выдаёт 1000 классов
    # Заменяем его на свой, под наши 3 класса
    # in_features=512 — это размер вектора признаков на входе .fc
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    
    # Новый слой fc по умолчанию НЕ заморожен,
    # значит именно он будет обучаться на наших данных
    
    return model


# Проверка что модель создаётся и работает
if __name__ == "__main__":
    model = create_model(num_classes=3)
    
    # Создаём фиктивный батч из 4 картинок, чтобы проверить размерности
    dummy_input = torch.randn(4, 3, 224, 224)
    
    # Прогоняем через модель
    output = model(dummy_input)
    
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")  # должно быть [4, 3]
    print(f"Output sample:\n{output}")
    
    # Считаем сколько параметров будет обучаться
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nВсего параметров:    {total_params:,}")
    print(f"Обучаемых параметров: {trainable_params:,}")