"""Train the simple dual-use CNN model for MNIST object detection and classification from the Exercises.
Data must already be extracted into train/test directories with images/labels.
"""

import csv
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision.io import read_image, ImageReadMode
from torchvision.ops import box_iou
from torchvision.utils import draw_bounding_boxes, save_image


# 1. Custom dataset ----------------------------------------------------------
class mnist_od_Dataset(Dataset):
    def __init__(self, root, split):
        self.image_dir = Path(root) / split / "images"
        self.label_dir = Path(root) / split / "labels"
        self.image_paths = sorted(self.image_dir.glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"No PNG images found in {self.image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = read_image(str(image_path), mode=ImageReadMode.GRAY)
        label_path = self.label_dir / f"{image_path.stem}.txt"

        with label_path.open() as file:
            row = next(csv.DictReader(file))
        label = int(row["label"])
        box = [float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax")]

        # Convert image intensities and box coordinates to relative values.
        height, width = image.shape[-2:]
        image = image.float() / 255
        norm_box = torch.tensor(box) / torch.tensor([width, height, width, height])
        return image, torch.tensor(label), norm_box


# 2. Model (the final architecture from the notebook) ------------------------
class dual_use_CNN_v2(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Preserve spatial information for bounding-box regression.
        self.predict_box = nn.Sequential(
            nn.AdaptiveAvgPool2d((20, 20)),
            nn.Flatten(),
            nn.Linear(128 * 20 * 20, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 4),
            nn.Sigmoid(),
        )

        # Global max pooling for position-independent digit recognition.
        self.predict_class = nn.Sequential(
            nn.AdaptiveMaxPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, 10),
        )

    def forward(self, x):
        features = self.features(x)
        return self.predict_box(features), self.predict_class(features)


# 3. Training ---------------------------------------------------------------
def train_dual_use_model(model, train_loader, criterion_box, criterion_class,
                         optimizer, num_epochs, device, output_dir):
    model.train()
    with (output_dir / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "loss", "box_loss", "class_loss"])
        for epoch in range(num_epochs):
            totals = [0.0, 0.0, 0.0]
            count = 0
            for i, (images, labels, boxes) in enumerate(train_loader):
                images = images.to(device)
                labels = labels.to(device)
                boxes = boxes.to(device)

                pred_boxes, class_scores = model(images)
                loss_box = criterion_box(pred_boxes, boxes)
                loss_class = criterion_class(class_scores, labels)
                loss = loss_box + loss_class

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                batch_size = labels.size(0)
                count += batch_size
                for j, value in enumerate((loss, loss_box, loss_class)):
                    totals[j] += value.item() * batch_size

                if (i + 1) % 25 == 0:
                    print(f"Epoch {epoch + 1}/{num_epochs}, "
                          f"step {i + 1}/{len(train_loader)}, "
                          f"loss: {loss.item():.6f}", flush=True)

            means = [value / count for value in totals]
            writer.writerow([epoch + 1, *means])
            file.flush()
            print(f"Epoch {epoch + 1}/{num_epochs} | Loss: {means[0]:.6f} | "
                  f"Box: {means[1]:.6f} | Class: {means[2]:.6f}", flush=True)


# 4. Evaluation -------------------------------------------------------------
@torch.inference_mode()
def eval_dual_use_model(model, data_loader, device, output_dir, samples=3):
    model.eval()
    all_ious = []
    correct = total = invalid_count = saved = 0

    for images, labels, boxes in data_loader:
        pred_boxes, class_scores = model(images.to(device))
        pred_boxes = pred_boxes.cpu()
        class_scores = class_scores.cpu()

        # Sigmoid constrains coordinates but does not guarantee valid xyxy boxes.
        # Count invalid predictions as zero IoU instead of silently reordering them.
        valid = (pred_boxes[:, 2:] > pred_boxes[:, :2]).all(dim=1)
        ious = torch.zeros(len(boxes))
        if valid.any():
            ious[valid] = box_iou(boxes[valid], pred_boxes[valid]).diagonal()
        all_ious.append(ious)
        invalid_count += (~valid).sum().item()

        pred_labels = class_scores.argmax(dim=1)
        correct += (pred_labels == labels).sum().item()
        total += labels.size(0)

        # Save example predictions rather than opening interactive plots.
        for i in range(min(samples - saved, len(images))):
            height, width = images[i].shape[-2:]
            scale = torch.tensor([width, height, width, height])
            display_boxes = [boxes[i] * scale]
            colors = ["red"]
            names = [f"True: {labels[i].item()}"]
            if valid[i]:
                display_boxes.append(pred_boxes[i] * scale)
                colors.append("green")
                names.append(f"Pred: {pred_labels[i].item()}")
            result = draw_bounding_boxes(
                (images[i] * 255).to(torch.uint8),
                torch.stack(display_boxes), labels=names, colors=colors, width=2,
            )
            save_image(result.float() / 255, output_dir / f"prediction_{saved + 1}.png")
            saved += 1

    return {
        "mean_iou": torch.cat(all_ious).mean().item(),
        "accuracy": correct / total,
        "invalid_box_fraction": invalid_count / total,
    }


# 5. Main script ------------------------------------------------------------
def main():
    # Experiment configuration
    data_dir = Path("data/mnist_detection")
    output_dir = Path("results")
    num_epochs = 10
    batch_size = 100
    learning_rate = 0.001
    num_workers = 0

    # Select GPU if available, otherwise use CPU.
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")

    # Load the training and test datasets.
    train_data = mnist_od_Dataset(data_dir, "train")
    test_data = mnist_od_Dataset(data_dir, "test")

    train_loader = DataLoader(train_data, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_data, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)

    # Initialize model, loss functions and optimizer.
    model = dual_use_CNN_v2(hidden_size=128).to(device)
    criterion_box = nn.MSELoss()
    criterion_class = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Train the model.
    start = perf_counter()
    train_dual_use_model(model, train_loader, criterion_box, criterion_class,
                         optimizer, num_epochs, device, output_dir)
    training_seconds = perf_counter() - start

    # Evaluate and save results.
    metrics = eval_dual_use_model(model, test_loader, device, output_dir)
    metrics["training_seconds"] = training_seconds

    torch.save(model.state_dict(), output_dir / "model.pth")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"Average IoU: {metrics['mean_iou']:.3f}")
    print(f"Classification accuracy: {metrics['accuracy']:.2%}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
