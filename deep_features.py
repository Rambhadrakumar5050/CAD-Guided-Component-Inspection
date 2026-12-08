"""Optional DINOv2 crop similarity; scores are not calibrated probabilities."""
import cv2
import numpy as np

class DinoMatcher:
    def __init__(self, model_id='facebook/dinov2-small'):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch=torch
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.processor=AutoImageProcessor.from_pretrained(model_id)
        self.model=AutoModel.from_pretrained(model_id).eval().to(self.device)

    def similarity(self, cad, real, mask, projected):
        from PIL import Image
        crops=[]
        for img,m in [(cad,mask),(real,projected)]:
            x,y,w,h=cv2.boundingRect(m)
            if min(w,h)<8:return None
            pad=max(3,int(max(w,h)*.12))
            crop=img[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
            crops.append(Image.fromarray(crop))
        batch=self.processor(images=crops,return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            features=self.model(**batch).last_hidden_state[:,0]
            return float(self.torch.nn.functional.cosine_similarity(features[:1],features[1:]).item())
