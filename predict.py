import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from dataset import val_transform
from model import create_model


# Классы должны идти в ТОМ ЖЕ ПОРЯДКЕ, что и в dataset.py
# ImageFolder сортирует папки по алфавиту → 0_not_passport, 1_front, 2_back
CLASS_NAMES = ["0_not_passport", "1_front", "2_back"]


def load_model(weights_path="best_model.pth", device="cpu"):
    """
    Создаёт архитектуру модели и загружает в неё обученные веса.
    """
    model = create_model(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()  # обязательно — переводим в режим инференса
    return model


def predict(image_path, model, device="cpu"):
    """
    Делает предсказание для одной картинки.
    Возвращает (имя_класса, уверенность, все_вероятности).
    """
    # 1. Загружаем картинку с диска
    image = Image.open(image_path).convert("RGB")
    
    # 2. Применяем те же трансформации, что и на валидации
    # ВАЖНО: НЕ train_transform, т.к. там аугментации (случайные повороты и т.д.)
    image_tensor = val_transform(image)
    
    # 3. Добавляем batch-размерность: [3, 224, 224] → [1, 3, 224, 224]
    # Модель всегда ждёт батч, даже если в нём 1 картинка
    image_tensor = image_tensor.unsqueeze(0).to(device)
    
    # 4. Прогоняем через модель БЕЗ градиентов
    with torch.no_grad():
        outputs = model(image_tensor)              # [1, 3] — логиты
        probabilities = F.softmax(outputs, dim=1)  # [1, 3] — вероятности (сумма = 1)
    
    # 5. Находим класс с максимальной вероятностью
    confidence, predicted_idx = probabilities.max(1)
    
    predicted_class = CLASS_NAMES[predicted_idx.item()]
    confidence_value = confidence.item()
    all_probs = probabilities[0].tolist()
    
    return predicted_class, confidence_value, all_probs


def main():
    # Парсер аргументов командной строки
    parser = argparse.ArgumentParser(description="Классификация паспорта Кыргызстана")
    parser.add_argument("image", help="Путь к картинке")
    parser.add_argument("--weights", default="best_model.pth", help="Путь к весам модели")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")
    
    # Загружаем модель
    model = load_model(args.weights, device)
    
    # Делаем предсказание
    predicted_class, confidence, all_probs = predict(args.image, model, device)
    
    # Выводим результат
    print(f"\nКартинка: {args.image}")
    print(f"Предсказание: {predicted_class}")
    print(f"Уверенность: {confidence * 100:.1f}%")
    print(f"\nВероятности по всем классам:")
    for class_name, prob in zip(CLASS_NAMES, all_probs):
        bar = "█" * int(prob * 30)
        print(f"  {class_name:20s} {prob * 100:5.1f}%  {bar}")


if __name__ == "__main__":
    main()