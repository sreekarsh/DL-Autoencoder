# DL- Convolutional Autoencoder for Image Denoising

## AIM
To develop a convolutional autoencoder for image denoising application.

## Problem Statement and Dataset


## DESIGN STEPS
## Step 1:
Load Dataset
Import required libraries.
Load MNIST handwritten digit dataset.
Convert images into tensor format.
## Step 2:
Add Noise to Images
Add random Gaussian noise to input images.
Clip pixel values between 0 and 1.
## Step 3: 
Create DataLoader
Divide dataset into training and testing sets.
Use DataLoader to create batches for training.
## Step 4: 
Build Autoencoder Model
Design encoder using convolution layers to compress image features.
Design decoder using transpose convolution layers to reconstruct images.
## Step 5: 
Train the Model
Pass noisy images as input and original images as target.
Compute reconstruction loss using Mean Squared Error.
Update model weights using Adam optimizer.
## Step 6: 
Test and Visualize Output
Feed noisy test images to trained model.
Generate denoised images.
Compare original, noisy and reconstructed images visually.




## PROGRAM

### Name: RAMYA P

### Register Number: 212223240137

```python
# Autoencoder for Image Denoising using PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torchsummary import summary

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transform: Normalize and convert to tensor
transform = transforms.Compose([
    transforms.ToTensor()
])

# Load MNIST dataset
dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Add noise to images
def add_noise(inputs, noise_factor=0.5):
    noisy = inputs + noise_factor * torch.randn_like(inputs)
    return torch.clamp(noisy, 0., 1.)


from torch.nn.modules.conv import ConvTranspose2d
# Define Autoencoder
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
      super(DenoisingAutoencoder, self).__init__()
      self.encoder = nn.Sequential(
          nn.Conv2d(1, 16, kernel_size = 3, stride = 2, padding = 1),
          nn.ReLU(),
          nn.Conv2d(16, 32, kernel_size = 3, stride = 2, padding =1),
          nn.ReLU()
      )

      self.decoder = nn.Sequential(
          nn.ConvTranspose2d(32, 16, kernel_size = 2, stride = 2),
          nn.ReLU(),
          nn.ConvTranspose2d(16, 1, kernel_size = 2, stride = 2)
      )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# Re-initialize model with the fixed architecture, loss function and optimizer
model = DenoisingAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr = 1e-3)

# Print model summary
print('Name: RAMYA P')
print('Register Number: 212223240137')
summary(model, input_size=(1, 28, 28))

# Train the autoencoder
def train(model, loader, criterion, optimizer, epochs=5):
  model.train()
  print('Name: RAMYA P')
  print('Register Number: 212223240137')
  for epoch in range(epochs):
        running_loss = 0.0
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)

            outputs = model(noisy_images)
            loss = criterion(outputs, images)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(loader):.4f}")

# Evaluate and visualize
def visualize_denoising(model, loader, num_images=10):
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)
            outputs = model(noisy_images)
            break

    images = images.cpu().numpy()
    noisy_images = noisy_images.cpu().numpy()
    outputs = outputs.cpu().numpy()

    print('Name: RAMYA P')
    print('Register Number: 212223240137')
    plt.figure(figsize=(18, 6))

    for i in range(num_images):
        # Original
        ax = plt.subplot(3, num_images, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title("Original")
        plt.axis("off")

        # Noise
        ax = plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow(noisy_images[i].squeeze(), cmap='gray')
        ax.set_title("Noisy")
        plt.axis("off")

        # Denoise
        ax = plt.subplot(3, num_images, i + 1 + 2 * num_images)
        plt.imshow(outputs[i].squeeze(), cmap='gray')
        ax.set_title("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

# Run training and visualization with the fixed model
train(model, train_loader, criterion, optimizer, epochs = 5)
visualize_denoising(model, test_loader)
```

### OUTPUT

### Model Summary
<img width="1312" height="800" alt="image" src="https://github.com/user-attachments/assets/eef21027-4100-4659-804e-649eb16eef9a" />





### Training loss
<img width="1575" height="672" alt="image" src="https://github.com/user-attachments/assets/cab656f2-100d-47f0-baa0-58db841c4629" />





## Original vs Noisy Vs Reconstructed Image
<img width="1765" height="608" alt="image" src="https://github.com/user-attachments/assets/46ca77df-0065-4eb6-b24c-2b30a03f6d19" />



## RESULT
The autoencoder model was successfully trained to remove noise from images and reconstruct clear handwritten digit images.
