import torch
import torch.nn.functional as F


def _info_nce(img, txt, class_ids, temperature=0.07):
    logits = torch.matmul(img, txt.t()) / temperature
    n = logits.size(0)
    labels = torch.arange(n, device=logits.device)

    # Exclude false negatives from duplicated classes in same batch.
    cls1 = class_ids.view(-1, 1)
    same_class = cls1.eq(cls1.t())
    eye = torch.eye(n, dtype=torch.bool, device=logits.device)
    false_neg = same_class & (~eye)
    neg_inf = torch.finfo(logits.dtype).min
    logits = logits.masked_fill(false_neg, neg_inf)

    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_i + loss_t)


def _psi(text_tokens, image_tokens, text_pad_mask=None, lam=5.0):
    # text_tokens: [N, C], image_tokens: [M, C]
    if text_pad_mask is not None:
        valid_mask = ~text_pad_mask
        if valid_mask.sum() == 0:
            return torch.zeros((), dtype=text_tokens.dtype, device=text_tokens.device)
        text_tokens = text_tokens[valid_mask]
    sim = torch.matmul(text_tokens, image_tokens.t())
    sim_norm = F.normalize(sim, p=2, dim=1)
    alpha = torch.softmax(lam * sim_norm, dim=1)
    return (alpha * sim).sum(dim=1).mean()


def _fcc_pair_score(
    vis_tokens_i,
    txt_tokens_j,
    img_u_tokens_i,
    txt_u_tokens_j,
    txt_pad_mask_j=None,
    txt_u_pad_mask_j=None,
    lam=5.0,
):
    psi_detail = _psi(txt_tokens_j, vis_tokens_i, text_pad_mask=txt_pad_mask_j, lam=lam)
    psi_struct = _psi(txt_u_tokens_j, img_u_tokens_i, text_pad_mask=txt_u_pad_mask_j, lam=lam)
    if txt_pad_mask_j is None:
        e = max(int(txt_tokens_j.shape[0]), 1)
    else:
        e = max(int((~txt_pad_mask_j).sum().item()), 1)
    return (psi_detail + psi_struct) / float(e)


def _fcc_nce(
    img_tokens,
    txt_tokens,
    img_u_tokens,
    txt_u_tokens,
    class_ids,
    txt_pad_masks=None,
    txt_u_pad_masks=None,
    temperature=0.07,
    lam=5.0,
):
    bsz = img_tokens.shape[0]
    logits = torch.zeros((bsz, bsz), dtype=img_tokens.dtype, device=img_tokens.device)
    for i in range(bsz):
        for j in range(bsz):
            txt_pad_mask_j = None if txt_pad_masks is None else txt_pad_masks[j]
            txt_u_pad_mask_j = None if txt_u_pad_masks is None else txt_u_pad_masks[j]
            logits[i, j] = _fcc_pair_score(
                img_tokens[i],
                txt_tokens[j],
                img_u_tokens[i],
                txt_u_tokens[j],
                txt_pad_mask_j=txt_pad_mask_j,
                txt_u_pad_mask_j=txt_u_pad_mask_j,
                lam=lam,
            )
    logits = logits / temperature
    labels = torch.arange(bsz, device=img_tokens.device)

    cls1 = class_ids.view(-1, 1)
    same_class = cls1.eq(cls1.t())
    eye = torch.eye(bsz, dtype=torch.bool, device=img_tokens.device)
    false_neg = same_class & (~eye)
    neg_inf = torch.finfo(logits.dtype).min
    logits = logits.masked_fill(false_neg, neg_inf)

    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_i + loss_t)


def higita_loss(outputs, class_ids, alpha=1.0, beta=0.1, gamma=1.0, fcc_lambda=5.0):
    loss_s = _fcc_nce(
        outputs["img_tokens_s"],
        outputs["d_s"],
        outputs["img_tokens_u"],
        outputs["u_tok_s"],
        class_ids,
        txt_pad_masks=outputs["d_s_mask"],
        txt_u_pad_masks=outputs["u_tok_s_mask"],
        lam=fcc_lambda,
    )
    loss_r = _fcc_nce(
        outputs["img_tokens_r"],
        outputs["d_r"],
        outputs["img_tokens_u"],
        outputs["u_tok_r"],
        class_ids,
        txt_pad_masks=outputs["d_r_mask"],
        txt_u_pad_masks=outputs["u_tok_r_mask"],
        lam=fcc_lambda,
    )
    loss_shat = _fcc_nce(
        outputs["img_tokens_shat"],
        outputs["d_shat"],
        outputs["img_tokens_u"],
        outputs["u_tok_shat"],
        class_ids,
        txt_pad_masks=outputs["d_shat_mask"],
        txt_u_pad_masks=outputs["u_tok_shat_mask"],
        lam=fcc_lambda,
    )
    loss_rhat = _fcc_nce(
        outputs["img_tokens_rhat"],
        outputs["d_rhat"],
        outputs["img_tokens_u"],
        outputs["u_tok_rhat"],
        class_ids,
        txt_pad_masks=outputs["d_rhat_mask"],
        txt_u_pad_masks=outputs["u_tok_rhat_mask"],
        lam=fcc_lambda,
    )
    loss_u = _info_nce(outputs["img_u"], outputs["txt_u"], class_ids)
    loss = alpha * (loss_s + loss_shat) + beta * (loss_r + loss_rhat) + gamma * loss_u
    return loss, {
        "loss_s": float(loss_s.detach().cpu()),
        "loss_shat": float(loss_shat.detach().cpu()),
        "loss_r": float(loss_r.detach().cpu()),
        "loss_rhat": float(loss_rhat.detach().cpu()),
        "loss_u": float(loss_u.detach().cpu()),
    }
