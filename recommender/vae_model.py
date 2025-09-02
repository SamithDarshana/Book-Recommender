import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from .config import EMB_NPY, VAE_PATH


class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU()
        )
        self.mu = nn.Linear(128, latent_dim)
        self.logvar = nn.Linear(128, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, input_dim)
        )

    def forward(self, x):
        h = self.enc(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        recon = self.dec(z)
        return recon, mu, logvar


def loss_fn(x, recon, mu, logvar):
    mse = nn.functional.mse_loss(recon, x, reduction='mean')
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return mse + 1e-3 * kld


def train_vae(epochs=10, batch_size=256, lr=1e-3):
    embs = np.load(EMB_NPY)
    data = TensorDataset(torch.from_numpy(embs))
    dl = DataLoader(data, batch_size=batch_size, shuffle=True)
    vae = VAE(input_dim=embs.shape[1], latent_dim=64)
    opt = torch.optim.Adam(vae.parameters(), lr=lr)
    vae.train()
    for e in range(epochs):
        total = 0.0
        for (x,) in dl:
            x = x.float()
            opt.zero_grad()
            recon, mu, logvar = vae(x)
            loss = loss_fn(x, recon, mu, logvar)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
        print(f'epoch {e+1} loss {total/len(data):.6f}')
    torch.save(vae.state_dict(), VAE_PATH)
    print('saved vae to', VAE_PATH)


if __name__ == '__main__':
    train_vae()
