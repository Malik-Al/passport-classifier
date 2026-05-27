import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_loaders
from model import create_model


def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Прогоняет ОДНУ эпоху обучения по всем батчам train.
    Возвращает средний loss и accuracy за эпоху.
    """
    model.train()  # переводим модель в режим обучения
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in loader:
        # Перемещаем данные на GPU (если есть) или CPU
        images = images.to(device)
        labels = labels.to(device)
        
        # === 5 ШАГОВ ОБУЧЕНИЯ ===
        
        # 1. Forward pass — прогоняем картинки через модель
        outputs = model(images)
        
        # 2. Loss — сравниваем предсказания с правильными метками
        loss = criterion(outputs, labels)
        
        # 5. Zero grad — обнуляем градиенты (ставим в начало, т.к. PyTorch их накапливает)
        optimizer.zero_grad()
        
        # 3. Backward pass — считаем градиенты
        loss.backward()
        
        # 4. Optimizer step — обновляем веса
        optimizer.step()
        
        # === МЕТРИКИ ===
        total_loss += loss.item()
        
        # Argmax по размерности классов: из [4, 3] получаем [4] — индекс победителя
        _, predicted = outputs.max(1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def validate(model, loader, criterion, device):
    """
    Прогоняет ОДНУ эпоху валидации.
    БЕЗ обновления весов — просто смотрим как модель работает.
    """
    model.eval()  # переводим модель в режим инференса
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    # torch.no_grad() — не считаем градиенты, экономим память и время
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def main():
    # === НАСТРОЙКИ ===
    EPOCHS = 10                  # сколько раз пройдём по всему датасету
    LEARNING_RATE = 0.001        # размер шага оптимизатора
    BATCH_SIZE = 4               # размер батча (под маленький датасет)
    
    # Определяем устройство: GPU если есть, иначе CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используем устройство: {device}")
    
    # === ЗАГРУЖАЕМ ДАННЫЕ ===
    train_loader, val_loader, classes = get_loaders(batch_size=BATCH_SIZE)
    print(f"Классы: {classes}")
    print(f"Train батчей: {len(train_loader)}, Val батчей: {len(val_loader)}")
    
    # === СОЗДАЁМ МОДЕЛЬ ===
    model = create_model(num_classes=len(classes))
    model = model.to(device)
    
    # === LOSS FUNCTION ===
    # CrossEntropyLoss — стандарт для классификации
    # Она сама применяет softmax к выходам модели и считает разницу с метками
    criterion = nn.CrossEntropyLoss()
    
    # === OPTIMIZER ===
    # Adam — современный оптимизатор, работает хорошо "из коробки"
    # Передаём ТОЛЬКО те параметры, которые требуют обучения (наш fc слой)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=LEARNING_RATE)
    
    # === ЦИКЛ ОБУЧЕНИЯ ===
    best_val_acc = 0.0
    
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )
        
        print(
            f"Epoch {epoch:2d}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f}, acc: {train_acc:.1f}% | "
            f"Val loss: {val_loss:.4f}, acc: {val_acc:.1f}%"
        )
        
        # Сохраняем лучшую модель по валидации
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print(f"  → Лучшая модель сохранена (val_acc={val_acc:.1f}%)")
    
    print(f"\nОбучение завершено. Лучшая val_acc: {best_val_acc:.1f}%")


if __name__ == "__main__":
    main()