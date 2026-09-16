import torch.nn as nn
import torch.optim as optim
import torch
from dataset import TxtDataset
from net import Net
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--n_epochs", type=int, default=50)
parser.add_argument("--batch_size", type=int, default=8 * 1024)
parser.add_argument("--lr", type=float, default=1e-2)
parser.add_argument("--data_filename", type=str, default="data/Llama-3.1-8B-Instruct")
parser.add_argument("--metadata_method", type=str, default="quest", choices=["quest", "mean", "infllm"])

args = parser.parse_args()


device = args.device
n_epochs = args.n_epochs
batch_size = args.batch_size
lr = args.lr
data_filename = args.data_filename
data_dir = f"{data_filename}/{args.metadata_method}"


train_dataset = TxtDataset(f"{data_dir}/data_train.txt", mode="train", device="cuda:0")
validate_dataset = TxtDataset(f"{data_dir}/data_validate.txt", mode="validate", device="cuda:0")

x_train = train_dataset.norm_x
y_train = train_dataset.norm_y

x_validate = validate_dataset.norm_x
y_validate = validate_dataset.norm_y


model = Net().to(device)
criterion_reg = nn.SmoothL1Loss(beta=1)
criterion_cls = nn.BCEWithLogitsLoss()
optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
update_step = 1
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=update_step, gamma=0.95)


open(f"{data_dir}/Net.txt", "w").close()

for epoch in tqdm(range(n_epochs), desc="Epochs"):

    model.train()
    for i in range(0, len(x_train), batch_size):
        xb = x_train[i:i+batch_size].to(device)
        yb = y_train[i:i+batch_size].to(device)

        optimizer.zero_grad()
        pred1, pred2, pred3 = model(xb)

        loss1 = criterion_reg(pred1, yb[:, 0:1])
        loss2 = criterion_reg(pred2, yb[:, 1:2])
        loss3 = criterion_cls(pred3, yb[:, 2:3])
        loss = loss1 + loss2 + loss3
        loss.backward()
        optimizer.step()

    scheduler.step()

    model.eval()
    train_preds = [[], [], []]
    train_gts   = [[], [], []]
    val_preds = [[], [], []]
    val_gts   = [[], [], []]

    total_train_loss = 0.0
    total_val_loss   = 0.0
    eval_bsz = 1024 * 1024

    with torch.no_grad():
        for i in range(0, len(x_train), eval_bsz):
            xb = x_train[i:i+eval_bsz].to(device)
            yb = y_train[i:i+eval_bsz].to(device)
            p1, p2, p3 = model(xb)

            for j, pred in enumerate([p1, p2, p3]):
                train_preds[j].append(pred.cpu())
            for j, gt in enumerate([yb[:,0:1], yb[:,1:2], yb[:,2:3]]):
                train_gts[j].append(gt.cpu())

            loss1 = criterion_reg(p1, yb[:,0:1])
            loss2 = criterion_reg(p2, yb[:,1:2])
            loss3 = criterion_cls(p3, yb[:,2:3])

            total_train_loss += (loss1 + loss2 + loss3).item() * xb.size(0)

        for i in range(0, len(x_validate), eval_bsz):
            xb = x_validate[i:i+eval_bsz].to(device)
            yb = y_validate[i:i+eval_bsz].to(device)
            p1, p2, p3 = model(xb)

            for j, pred in enumerate([p1, p2, p3]):
                val_preds[j].append(pred.cpu())
            for j, gt in enumerate([yb[:,0:1], yb[:,1:2], yb[:,2:3]]):
                val_gts[j].append(gt.cpu())

            loss1 = criterion_reg(p1, yb[:,0:1])
            loss2 = criterion_reg(p2, yb[:,1:2])
            loss3 = criterion_cls(p3, yb[:,2:3])
            total_val_loss += (loss1 + loss2 + loss3).item() * xb.size(0)

    train_preds = [torch.cat(lst, dim=0) for lst in train_preds]
    train_gts   = [torch.cat(lst, dim=0) for lst in train_gts]
    val_preds   = [torch.cat(lst, dim=0) for lst in val_preds]
    val_gts     = [torch.cat(lst, dim=0) for lst in val_gts]

    def compute_reg_metrics(pred, gt):
        err = pred - gt
        mae = torch.mean(torch.abs(err)).item()
        rmse = torch.sqrt(torch.mean(err**2)).item()
        rel = torch.mean(torch.abs(err) / (torch.abs(gt)+1e-4)).item()  # small constant keeps REL stable
        max_err = torch.max(torch.abs(err)).item()
        median_ae = torch.median(torch.abs(err)).item()
        var_gt = torch.var(gt, unbiased=False)
        r2 = (1 - torch.mean(err**2) / (var_gt+1e-8)).item()
        return mae, rmse, rel, max_err, median_ae, r2

    def compute_cls_metrics(pred, gt):
        pred_label = (torch.nn.functional.sigmoid(pred) >= 0.5).float()
        tp = ((pred_label==1) & (gt==1)).sum().item()
        fp = ((pred_label==1) & (gt==0)).sum().item()
        fn = ((pred_label==0) & (gt==1)).sum().item()
        tn = ((pred_label==0) & (gt==0)).sum().item()

        acc = (tp+tn)/(tp+tn+fp+fn)

        precision1 = tp / (tp+fp+1e-8)
        recall1 = tp / (tp+fn+1e-8)
        f1_1 = 2*precision1*recall1/(precision1+recall1+1e-8)

        precision0 = tn / (tn+fn+1e-8)
        recall0 = tn / (tn+fp+1e-8)
        f1_0 = 2*precision0*recall0/(precision0+recall0+1e-8)

        return acc, (precision1, recall1, f1_1), (precision0, recall0, f1_0)

    reg_metrics_train = [compute_reg_metrics(train_preds[i], train_gts[i]) for i in range(2)]
    reg_metrics_val   = [compute_reg_metrics(val_preds[i], val_gts[i]) for i in range(2)]

    cls_metrics_train = compute_cls_metrics(train_preds[2], train_gts[2])
    cls_metrics_val   = compute_cls_metrics(val_preds[2], val_gts[2])

    avg_train_loss = total_train_loss / len(x_train)
    avg_val_loss   = total_val_loss / len(x_validate)

    with open(f"{data_dir}/Net.txt", "a") as f:
        f.write(f"Epoch {epoch+1}\n")
        f.write(f"Avg Loss: [Train: {avg_train_loss:.6f}, Val: {avg_val_loss:.6f}]\n")

        for i in range(2):
            f.write(f"Reg{i+1} - Train: MAE {reg_metrics_train[i][0]:.4f}, RMSE {reg_metrics_train[i][1]:.4f}, REL {reg_metrics_train[i][2]:.4f}, MaxErr {reg_metrics_train[i][3]:.4f}, MedianAE {reg_metrics_train[i][4]:.4f}, R2 {reg_metrics_train[i][5]:.4f}\n")
            f.write(f"Reg{i+1} - Val:   MAE {reg_metrics_val[i][0]:.4f}, RMSE {reg_metrics_val[i][1]:.4f}, REL {reg_metrics_val[i][2]:.4f}, MaxErr {reg_metrics_val[i][3]:.4f}, MedianAE {reg_metrics_val[i][4]:.4f}, R2 {reg_metrics_val[i][5]:.4f}\n")

        f.write(f"Cls - Train: Acc {cls_metrics_train[0]:.4f}, Pos(Prec/Rec/F1) {cls_metrics_train[1]}, Neg(Prec/Rec/F1) {cls_metrics_train[2]}\n")
        f.write(f"Cls - Val:   Acc {cls_metrics_val[0]:.4f}, Pos(Prec/Rec/F1) {cls_metrics_val[1]}, Neg(Prec/Rec/F1) {cls_metrics_val[2]}\n\n")

    torch.save(model.state_dict(), f"{data_dir}/Net.pth")
