import torch
import numpy as np


class TxtDataset():
    def __init__(self, file_path, mode="train", device="cpu"):

        self.file_path = file_path
        self.mode = mode
        self.device = device

        data = np.loadtxt(file_path, delimiter=',', dtype=np.float32)
        self.x = torch.from_numpy(data[:, :-3]).clone()   # [N, C-3]
        self.y = torch.from_numpy(data[:, -3:]).clone()    # [N, 3]

        N = self.x.size(0)
        perm = torch.randperm(N)
        self.x = self.x[perm].contiguous().to(device)
        self.y = self.y[perm].contiguous().to(device)

        mask = self.y[:, 1] <= 0
        self.y[mask, 1] = 1e-5


        self.mean, self.std = self.get_norm_p()
        self.norm_x = (self.x - self.mean) / self.std
        self.norm_y = self.y
        self.norm_y[:, :2] = torch.log(self.norm_y[:, :2])  # log-transform the first two columns; the third is left as-is


    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.norm_x[idx], self.norm_y[idx]

    def get_norm_p(self):
        self.x = torch.sign(self.x) * torch.log1p(torch.abs(self.x))
        if self.mode == "train":
            x_mean = self.x.mean(dim=0)
            x_std = self.x.std(dim=0)
            x_std[x_std == 0] = 1.0
            torch.save({"mean": x_mean, "std": x_std},
                    self.file_path.replace("data_train.txt", "norm.pt"))
        else:
            norm_info = torch.load(self.file_path.replace("data_validate.txt", "norm.pt"))
            x_mean = norm_info["mean"]
            x_std = norm_info["std"]

        return x_mean.to(self.device), x_std.to(self.device)
