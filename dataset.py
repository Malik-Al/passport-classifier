from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# Размер картинки на входе модели
IMG_SIZE = 224

# Стандартные значения нормализации (ImageNet)
# Их используют почти все, потому что предобученные модели на них обучены
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# Трансформации для ТРЕНИРОВКИ — с аугментациями
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(15),           # случайный поворот ±15°
    transforms.ColorJitter(                  # случайные изменения цвета
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.RandomHorizontalFlip(p=0.3),  # иногда отзеркалить
    transforms.ToTensor(),                   # в тензор [3, 224, 224]
    transforms.Normalize(MEAN, STD),         # нормализация
])

# Трансформации для ВАЛИДАЦИИ — БЕЗ аугментаций
# На валидации мы хотим честно проверить как модель работает на реальных фото
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def get_loaders(data_dir="data", batch_size=4, num_workers=2):
    """
    Создаёт DataLoader для train и val.
    
    data_dir — папка где лежат train/ и val/
    batch_size — сколько картинок за один проход через модель
    num_workers — сколько процессов параллельно грузят картинки с диска
    """
    train_dataset = datasets.ImageFolder(
        root=f"{data_dir}/train",
        transform=train_transform
    )
    val_dataset = datasets.ImageFolder(
        root=f"{data_dir}/val",
        transform=val_transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,            # перемешивать на каждой эпохе
        num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,           # на валидации перемешивать не надо
        num_workers=num_workers
    )
    
    return train_loader, val_loader, train_dataset.classes


# Проверка что всё работает
if __name__ == "__main__":
    train_loader, val_loader, classes = get_loaders()
    
    print(f"Классы: {classes}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Возьмём один батч и посмотрим
    images, labels = next(iter(train_loader))
    print(f"Shape батча: {images.shape}")  # должно быть [32, 3, 224, 224]
    print(f"Labels: {labels[:10]}")