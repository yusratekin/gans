"""
images generation:  MNIST veri seti
"""
import torch
import torch.nn as nn
import torch.optim as optim  # <-- düzeltme: optim kullanıldığı için eklendi
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.utils as utils
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np


# %% veri seti hazirlama

# <-- düzeltme: cuda kontrolü is_available olmalı
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

batch_size = 128                # mini batch boyutu
image_size = 28*28              # goruntu boyutu

transform = transforms.Compose([
    transforms.ToTensor(),      # goruntuleri tensore cevir
    transforms.Normalize((0.5,), (0.5,))  # <-- düzeltme: tek kanallı MNIST için tuple verilmeli
])

# MNIST veri setini yukleme
dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)

# veri setinin batchler halinde yukle
DataLoader = DataLoader(dataset, batch_size=batch_size, shuffle=True)  # (degisken adi korunarak) instance olusturuldu


# %% Discriminator olustur

class Discriminator(nn.Module):  # ayirt edici: generatorin uretmis oldugu goruntulerin gercek mi sahte mi oldugunu anlamaya calisacak
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(image_size, 1024),     # input: image size, 1024: noron sayisi yani bu layerin outputu
            nn.LeakyReLU(0.2),               # aktivasyon fonksiyonu ve 0.2 lik egim
            nn.Linear(1024, 512),            # 1024'ten 512 dugum
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),             # 512'den 256'ya
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),               # 256'dan tek bir cikti: gercek mi sahte mi
            nn.Sigmoid()                     # ciktiyi 0-1 arasina getirir
        )

    def forward(self, img):  # <-- düzeltme: forward fonksiyonu __init__ disina cikarildi (indent hatasi)
        return self.model(img.view(-1, image_size))  # goruntuyu duzlestirerek modele ver


# %% generator olustur

class Generator(nn.Module):     # goruntu olusturma
    def __init__(self, z_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(z_dim, 256),    # giristen 256 dugume tam bagli katman
            nn.ReLU(),
            nn.Linear(256, 512),      # 256'dan 512 dugume
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, image_size),    # 1024'ten 784'e (28*28) cevrim
            nn.Tanh()                        # cikis aktivasyon fonksiyonu
        )

    def forward(self, x):
        return self.model(x).view(-1, 1, 28, 28)  # ciktiyi 28x28'lik goruntuye cevirir


# %% gan training

# hyperparameters
learning_rate = 0.0002     # learning rate
z_dim = 100                # rastgele gurultu vektor boyutu (noise goruntusu)
epochs = 20                # egitim dongusu sayisi

# model baslatma: generator ve discriminator tanimla
generator = Generator(z_dim).to(device)
discriminator = Discriminator().to(device)

# kayip fonksiyonu ve optimizasyon algoritmalarinin tanimlanmasi
criterion = nn.BCELoss()      # binary cross entropy
g_optimizer = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))  # <-- düzeltme: Adam buyuk harf
d_optimizer = optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))  # <-- düzeltme: Adam buyuk harf

# egitim dongusunun baslatilmasi
for epoch in range(epochs):
    for i, (real_imgs, _) in enumerate(DataLoader):  # goruntulerin yuklenmesi
        real_imgs = real_imgs.to(device)
        batch_size = real_imgs.size(0)       # mevcut batchin boyutunu al
        real_labels = torch.ones(batch_size, 1, device=device)
        fake_labels = torch.zeros(batch_size, 1, device=device)

        # discriminator egitimi
        z = torch.randn(batch_size, z_dim, device=device)      # rastgele gurultu uret
        fake_imgs = generator(z)                # generator ile sahte goruntu olusturma
        real_loss = criterion(discriminator(real_imgs), real_labels)          # gercek goruntu kaybi
        fake_loss = criterion(discriminator(fake_imgs.detach()), fake_labels) # sahte goruntulerin kaybi
        d_loss = real_loss + fake_loss     # toplam discriminator kaybi

        d_optimizer.zero_grad()     # gradyanlari sifirla
        d_loss.backward()           # geriye yayilim
        d_optimizer.step()          # parametreleri guncelle

        # generator egitilmesi
        g_loss = criterion(discriminator(fake_imgs), real_labels)  # generator kaybi
        g_optimizer.zero_grad()            # gradyanlari sifirla
        g_loss.backward()                  # geriye yayilim
        g_optimizer.step()                 # parametreleri guncelle

    print(f"Epoch {epoch + 1}/{epochs}, d_loss: {d_loss.item():.3f}, g_loss: {g_loss.item():.3f}")


# %% model testing and performance evaluation

# rastgele gurultu ile goruntu olusturma
with torch.no_grad():
    z = torch.randn(16, z_dim, device=device)       # 16 adet rastgele gurultu olustur
    sample_imgs = generator(z).cpu()                # <-- düzeltme: .cup() yazım hatası -> .cpu()
    # <-- düzeltme: make_grid tensordur; numpy'a cevrilmeden np.transpose kullanilamaz
    grid = utils.make_grid(sample_imgs, nrow=4, normalize=True).permute(1, 2, 0).numpy()
    plt.imshow(grid)
    plt.axis("off")
    plt.show()  # <-- düzeltme: fonksiyon cagrisina parantez eklendi
