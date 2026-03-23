import torch
from torch.cuda.amp import autocast, GradScaler

from .losses import higita_loss


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def train_one_epoch(model, loader, optimizer, scaler, cfg, device):
    model.train()
    total_loss = 0.0
    step = 0
    loss_terms_sum = {
        "loss_s": 0.0,
        "loss_shat": 0.0,
        "loss_r": 0.0,
        "loss_rhat": 0.0,
        "loss_u": 0.0,
    }
    print('0')
    optimizer.zero_grad(set_to_none=True)
    print('1')

    for i, batch in enumerate(loader):
        print('2')
        batch = to_device(batch, device)
        with autocast(enabled=cfg["amp"]):
            outputs = model(
                images=batch["images"],
                radical_ids=batch["radical_ids"],
                stroke_ids=batch["stroke_ids"],
                structure_ids=batch["structure_ids"],
                radical_lengths=batch["radical_lengths"],
                stroke_lengths=batch["stroke_lengths"],
            )
            loss, loss_terms = higita_loss(
                outputs=outputs,
                class_ids=batch["class_ids"],
                alpha=cfg["alpha"],
                beta=cfg["beta"],
                gamma=cfg["gamma"],
                fcc_lambda=outputs["fcc_lambda"],
            )
            loss = loss / cfg["grad_accum_steps"]

        scaler.scale(loss).backward()
        if ((i + 1) % cfg["grad_accum_steps"]) == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
        total_loss += float(loss.detach().cpu()) * cfg["grad_accum_steps"]
        for k in loss_terms_sum.keys():
            loss_terms_sum[k] += float(loss_terms[k])

    denom = float(max(len(loader), 1))
    avg_terms = {}
    for k, v in loss_terms_sum.items():
        avg_terms[k] = v / denom
    avg_terms["loss"] = total_loss / denom
    avg_terms["optimizer_steps"] = step
    return avg_terms


@torch.no_grad()
def build_class_text_bank(model, class_items, device):
    radical_ids = torch.stack([x["radical_ids"] for x in class_items], dim=0).to(device)
    radical_lengths = torch.tensor([x["radical_length"] for x in class_items], dtype=torch.long, device=device)
    stroke_ids = torch.stack([x["stroke_ids"] for x in class_items], dim=0).to(device)
    stroke_lengths = torch.tensor([x["stroke_length"] for x in class_items], dtype=torch.long, device=device)
    structure_ids = torch.tensor([x["structure_id"] for x in class_items], dtype=torch.long, device=device)
    class_ids = torch.tensor([x["class_id"] for x in class_items], dtype=torch.long, device=device)
    text_emb = model.encode_text_for_retrieval(
        radical_ids,
        stroke_ids,
        structure_ids,
        radical_lengths=radical_lengths,
        stroke_lengths=stroke_lengths,
    )
    return class_ids, text_emb


@torch.no_grad()
def evaluate_top1(model, loader, class_ids_bank, text_bank, device):
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        batch = to_device(batch, device)
        q = model.encode_images_for_retrieval(batch["images"])
        sims = torch.matmul(q, text_bank.t())
        pred_idx = sims.argmax(dim=1)
        pred_class = class_ids_bank[pred_idx]
        correct += int((pred_class == batch["class_ids"]).sum().item())
        total += int(batch["class_ids"].shape[0])
    if total == 0:
        return 0.0
    return float(correct) / float(total)


def make_scaler(cfg):
    return GradScaler(enabled=cfg["amp"])
