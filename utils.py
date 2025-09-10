import cv2
import torch

def preprocess_crop(crop, img_h=32):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    new_w = int(w * (img_h / h))
    resized = cv2.resize(gray, (new_w, img_h))
    tensor = torch.tensor(resized).float().unsqueeze(0).unsqueeze(0) / 255.0
    return tensor  # shape [1,1,32,W]

def greedy_decode(preds, alphabet="abcdefghijklmnopqrstuvwxyz0123456789"):
    pred_indices = preds.argmax(2).squeeze(1).cpu().numpy()
    text = ""
    prev_idx = -1
    for idx in pred_indices:
        if idx != prev_idx and idx < len(alphabet):
            text += alphabet[idx]
        prev_idx = idx
    return text
