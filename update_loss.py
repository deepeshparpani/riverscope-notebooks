import json
import sys

def main():
    with open('olmoearth_zero_shot_unet_448.ipynb', 'r') as f:
        nb = json.load(f)

    # 1. Update Loss Functions (Cell 19)
    for cell in nb['cells']:
        if cell['cell_type'] == 'code' and 'def bce_loss' in ''.join(cell['source']):
            new_source = """import torch.nn.functional as F

CLASS_WEIGHTS_TENSOR = CLASS_WEIGHTS.to(DEVICE)

def ce_loss(logits, targets):
    \"\"\"Cross-entropy loss with class weights for imbalance.
    logits:  [B, 2, H, W]  float32
    targets: [B, H, W]     int64 {0, 1}
    \"\"\"
    return F.cross_entropy(logits, targets, weight=CLASS_WEIGHTS_TENSOR)

def dice_loss(logits, targets, smooth=1.0):
    \"\"\"Soft Dice loss on the foreground (water) class.
    logits:  [B, 2, H, W]  float32
    targets: [B, H, W]     int64 {0, 1}
    \"\"\"
    prob  = torch.softmax(logits.float(), dim=1)[:, 1]   # P(water) [B,H,W]
    gt    = targets.float()
    inter = (prob * gt).sum()
    denom = prob.sum() + gt.sum()
    return 1.0 - (2.0 * inter + smooth) / (denom + smooth)

def combined_loss(logits, targets):
    \"\"\"CE + 0.5×Dice. Both computed at full 448×448.\"\"\"
    return ce_loss(logits, targets) + DICE_WEIGHT * dice_loss(logits, targets)

def compute_metrics(logits, masks):
    \"\"\"Returns dict of F1, IoU, Precision, Recall.
    logits: [B, 2, H, W]  masks: [B, H, W] int64
    \"\"\"
    preds = torch.argmax(logits, dim=1).float()
    gt    = masks.float()
    TP = ((preds == 1) & (gt == 1)).sum().float()
    FP = ((preds == 1) & (gt == 0)).sum().float()
    FN = ((preds == 0) & (gt == 1)).sum().float()
    prec = TP / (TP + FP + 1e-7)
    rec  = TP / (TP + FN + 1e-7)
    f1   = (2 * prec * rec / (prec + rec + 1e-7)).item()
    iou  = (TP / (TP + FP + FN + 1e-7)).item()
    return {'f1': f1, 'iou': iou, 'precision': prec.item(), 'recall': rec.item()}

print('Loss functions defined.')
print(f'Combined loss: CE(weights={CLASS_WEIGHTS.tolist()}) + {DICE_WEIGHT}×Dice')
"""
            cell['source'] = [line + '\n' for line in new_source.split('\n')]
            break

    # 2. Update Training Loop to use compute_metrics
    for cell in nb['cells']:
        if cell['cell_type'] == 'code' and 'def train_one_epoch' in ''.join(cell['source']):
            source = ''.join(cell['source'])
            source = source.replace("f1 = compute_f1_sigmoid(logits, masks)", "f1 = compute_metrics(logits, masks)['f1']")
            source = source.replace("f1 = compute_f1_sigmoid(val_logits, val_masks)", "f1 = compute_metrics(val_logits, val_masks)['f1']")
            cell['source'] = [line + ('\n' if i < len(source.split('\n')) - 1 else '') for i, line in enumerate(source.split('\n'))]

    # 3. Remove Threshold Sweep Cells
    cells_to_keep = []
    skip_next = False
    for i, cell in enumerate(nb['cells']):
        if skip_next:
            skip_next = False
            continue
        if cell['cell_type'] == 'markdown' and '## 10. Threshold Selection' in ''.join(cell['source']):
            skip_next = True # Skip the markdown and the following code cell
            continue
        cells_to_keep.append(cell)
    nb['cells'] = cells_to_keep

    # 4. Update Test Inference
    for cell in nb['cells']:
        if cell['cell_type'] == 'code' and 'prob_map > BEST_THRESHOLD' in ''.join(cell['source']):
            source = ''.join(cell['source'])
            source = source.replace("BEST_THRESHOLD", "0.5") # If it still exists as a fallback
            source = source.replace("prob_map = torch.sigmoid(logits.squeeze(1).float()).cpu().numpy()", "prob_map = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()")
            source = source.replace("pred_mask = (prob_map > BEST_THRESHOLD).astype(np.uint8)", "pred_mask = (prob_map > 0.5).astype(np.uint8)")
            source = source.replace("print(f'  Best LR: {BEST_LR:.0e} | Best threshold: {BEST_THRESHOLD}')", "print(f'  Best LR: {BEST_LR:.0e}')")
            source = source.replace("f'OlmoEarth UNet 448 (LR={BEST_LR:.0e}, thresh={BEST_THRESHOLD})'", "f'OlmoEarth UNet 448 (LR={BEST_LR:.0e})'")
            source = source.replace("f'OlmoEarth UNet 448 — River Segmentation (3m eval, thresh={BEST_THRESHOLD})'", "f'OlmoEarth UNet 448 — River Segmentation (3m eval)'")
            # The test inference block likely has other threshold references
            import re
            source = re.sub(r'threshold=BEST_THRESHOLD', '', source)
            cell['source'] = [line + ('\n' if i < len(source.split('\n')) - 1 else '') for i, line in enumerate(source.split('\n'))]

    with open('olmoearth_zero_shot_unet_448.ipynb', 'w') as f:
        json.dump(nb, f, indent=1)
    
    print("Notebook refactored.")

if __name__ == '__main__':
    main()
