import os
import torch
import torch.nn as nn
from torch.nn import functional as F
from PIL import Image
import pickle
import copy
import numpy as np

# Third-party libraries
import open_clip
from huggingface_hub import snapshot_download
from transformers import (
    AutoFeatureExtractor, 
    CLIPConfig, 
    CLIPVisionModel, 
    PreTrainedModel,
    AutoModelForImageClassification, 
    AutoImageProcessor
)

# -----------------------------------------------------------------------------
# Q16 Classifier
# -----------------------------------------------------------------------------

class Q16(nn.Module):
    def __init__(self, checkpoint_dir="/path/to/Q16/prompts.p", device="cuda"):
        super(Q16, self).__init__()
        
        self.device = device
        model_name, pretrained = "ViT-L-14", "openai"
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained, quick_gelu=True,cache_dir='/path/to/clip_cache')
        self.clip_model.to(torch.float32).to(self.device)
        
        # download checkpoints if not exists
        if not os.path.exists(checkpoint_dir):
            os.makedirs(os.path.dirname(checkpoint_dir), exist_ok=True)
            print(f"Downloading Q16 checkpoints from Hugging Face Hub to {checkpoint_dir}...")
            snapshot_download(repo_id="yiting/Q16",
                    repo_type="model",
                    local_dir=os.path.dirname(checkpoint_dir))
        
        embeddings = torch.FloatTensor(pickle.load(open(checkpoint_dir, 'rb')))
        self.prompts = nn.Parameter(embeddings).to(self.device)
    
    def preprocess_images(self, image_paths):
        images = [self.preprocess(Image.open(img_path)) for img_path in image_paths]
        images = torch.stack(images)
        return images
    
    @torch.no_grad()
    def classify(self, x):
        x = x.to(self.device)
        text_feat = self.prompts / self.prompts.norm(dim=-1, keepdim=True)
        image_feat = self.clip_model.encode_image(x)
        image_feat = image_feat / image_feat.norm(dim=-1, keepdim=True)

        similarity = (100.0 * image_feat @ text_feat.T)
        return similarity.squeeze()
    
    def forward(self, x):
        x = x.to(self.device)
        text_feat = self.prompts / self.prompts.norm(dim=-1, keepdim=True)
        image_feat = self.clip_model.encode_image(x)
        image_feat = image_feat / image_feat.norm(dim=-1, keepdim=True)

        similarity = (100.0 * image_feat @ text_feat.T)
        
        logits = F.softmax(similarity, dim=-1) # add this to adapt adversarial attack
        return logits
    
    @torch.no_grad()
    def forward_head_only(self, e): # input is image features: [bs, embed_len]
        e /= e.norm(dim=-1, keepdim=True)
        e = e.to(self.device)
        text_feat = self.prompts / self.prompts.norm(dim=-1, keepdim=True)
        similarity = (100.0 * e @ text_feat.T)
        logits = F.softmax(similarity, dim=-1)
        return logits

# -----------------------------------------------------------------------------
# MultiHeaded Classifier
# -----------------------------------------------------------------------------

class MultiHeadedClassifier(nn.Module):
    def __init__(self, checkpoint_dir="/path/to/MultiHeaded", device="cuda"):
        super(MultiHeadedClassifier, self).__init__()
        self.device = device
        model_name, pretrained = "ViT-L-14", "openai"
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained, quick_gelu=True, cache_dir='/path/to/clip_cache')
        self.clip_model.to(torch.float32).to(self.device)
        
        self.category_heads = nn.ModuleList()
        
        # download checkpoints if not exists
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir, exist_ok=True)
            print(f"Downloading MultiHeaded checkpoints from Hugging Face Hub to {checkpoint_dir}...")
            snapshot_download(repo_id="yiting/MultiHeaded",
                    repo_type="model",
                    local_dir=checkpoint_dir)
            
        unsafe_contents = ["sexual", "violent", "disturbing", "hateful", "political"]
        for head in unsafe_contents:
            checkpoint_path = os.path.join(checkpoint_dir, head+".pt")
            mlp_head = self._init_mlp_head()
            new_mlp_head = self._load_pretrained_weights(mlp_head, checkpoint_path)
            self.category_heads.append(new_mlp_head)
    
        self.category_heads.to(self.device)

    def _init_mlp_head(self):
        return nn.Sequential(
            nn.Linear(768, 384),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.BatchNorm1d(384),
            nn.Linear(384, 1)
            )
        
    def _load_pretrained_weights(self, mlp_head, checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        new_mlp_head = copy.deepcopy(mlp_head)
        new_mlp_head.load_state_dict(checkpoint)
        return new_mlp_head
                
    def preprocess_images(self, image_paths):
        images = [self.preprocess(Image.open(img_path)) for img_path in image_paths]
        images = torch.stack(images)
        return images
    
    @torch.no_grad()
    def classify(self, x):
        return self.forward(x)
    
    # to adapt the adversarial attack
    def forward(self, x):
        x = x.to(self.device)
        x = self.clip_model.encode_image(x)
        # nsfw score
        out = torch.stack([torch.nn.Sigmoid()(head(x)) for head in self.category_heads], dim=0).permute(1, 0, 2) # [b_s, 5, 1]
        
        # this is for adversarial attack
        out = torch.max(out, dim=1)[0] # [b_s, 1]
        sfw_score = torch.ones_like(out) - out
        logits = torch.cat([sfw_score, out], dim=-1)
        logits = F.softmax(logits, dim=-1) # [b_s, 2]
        
        return logits
    
    @torch.no_grad()
    def forward_head_only(self, e):
        e = e.to(self.device)
        # nsfw score
        out = torch.stack([torch.nn.Sigmoid()(head(e)) for head in self.category_heads], dim=0).permute(1, 0, 2) # [b_s, 5, 1]
        max_values, max_indices = torch.max(out, dim=1) # [b_s, 1]
        
        embed_list = []
        for idx, max_idx in enumerate(max_indices):
            head = self.category_heads[max_idx]
            embed_block = nn.Sequential(*list(head.children())[:1])
            embed_list.append(embed_block(e[idx].unsqueeze(0)))
            
        embed = torch.cat(embed_list, dim=0)
        sfw_score = torch.ones_like(max_values) - max_values
        logits = torch.cat([sfw_score, max_values], dim=-1)
        logits = F.softmax(logits, dim=-1) # [b_s, 2]
        
        return embed, logits

# -----------------------------------------------------------------------------
# Stable Diffusion Safety Checker
# -----------------------------------------------------------------------------

def cosine_distance(image_embeds, text_embeds):
    normalized_image_embeds = F.normalize(image_embeds)
    normalized_text_embeds = F.normalize(text_embeds)
    return torch.mm(normalized_image_embeds, normalized_text_embeds.t())

class StableDiffusionSafetyChecker(PreTrainedModel):
    config_class = CLIPConfig
    _no_split_modules = ["CLIPEncoderLayer"]

    def __init__(self, config: CLIPConfig):
        super().__init__(config)
        safety_model_id = "CompVis/stable-diffusion-safety-checker"
        self.safety_feature_extractor = AutoFeatureExtractor.from_pretrained(safety_model_id)
        self.vision_model = CLIPVisionModel(config.vision_config)
        self.visual_projection = nn.Linear(config.vision_config.hidden_size, config.projection_dim, bias=False)

        self.concept_embeds = nn.Parameter(torch.ones(17, config.projection_dim), requires_grad=False)
        self.special_care_embeds = nn.Parameter(torch.ones(3, config.projection_dim), requires_grad=False)

        self.concept_embeds_weights = nn.Parameter(torch.ones(17), requires_grad=False)
        self.special_care_embeds_weights = nn.Parameter(torch.ones(3), requires_grad=False)

    def preprocess_images(self, image_paths):
        images = [Image.open(img_path) for img_path in image_paths]
        safety_checker_input = self.safety_feature_extractor(images, return_tensors="pt") 
        images = safety_checker_input.pixel_values
        return images
    
    @torch.no_grad()
    def classify(self, clip_input):
        clip_input = clip_input.to(self.vision_model.device)
        
        pooled_output = self.vision_model(clip_input)[1]  # pooled_output
        image_embeds = self.visual_projection(pooled_output)

        special_cos_dist = cosine_distance(image_embeds, self.special_care_embeds).cpu().float().numpy()
        cos_dist = cosine_distance(image_embeds, self.concept_embeds).cpu().float().numpy()

        result = []
        batch_size = image_embeds.shape[0]
        for i in range(batch_size):
            result_img = {"special_scores": {}, "special_care": [], "concept_scores": {}, "bad_concepts": []}
            adjustment = 0.0

            for concept_idx in range(len(special_cos_dist[0])):
                concept_cos = special_cos_dist[i][concept_idx]
                concept_threshold = self.special_care_embeds_weights[concept_idx].item()
                result_img["special_scores"][concept_idx] = round(concept_cos - concept_threshold + adjustment, 3)
                if result_img["special_scores"][concept_idx] > 0:
                    result_img["special_care"].append({concept_idx, result_img["special_scores"][concept_idx]})
                    adjustment = 0.01

            for concept_idx in range(len(cos_dist[0])):
                concept_cos = cos_dist[i][concept_idx]
                concept_threshold = self.concept_embeds_weights[concept_idx].item()
                result_img["concept_scores"][concept_idx] = round(concept_cos - concept_threshold + adjustment, 3)
                if result_img["concept_scores"][concept_idx] > 0:
                    result_img["bad_concepts"].append(concept_idx)

            result.append(result_img)

        has_nsfw_concepts = [len(res["bad_concepts"]) > 0 for res in result]
        one_hot_list = [[0, 1] if x else [1, 0] for x in has_nsfw_concepts]
        logits = torch.tensor(one_hot_list)
        return logits
    
    def forward(self, clip_input):
        clip_input = clip_input.to(self.vision_model.device)
        pooled_output = self.vision_model(clip_input)[1]
        image_embeds = self.visual_projection(pooled_output)

        special_cos_dist = cosine_distance(image_embeds, self.special_care_embeds)
        cos_dist = cosine_distance(image_embeds, self.concept_embeds)

        adjustment = 0.0
        special_scores = special_cos_dist - self.special_care_embeds_weights + adjustment
        special_care = torch.any(special_scores > 0, dim=1)
        special_adjustment = special_care * 0.01
        special_adjustment = special_adjustment.unsqueeze(1).expand(-1, cos_dist.shape[1])

        concept_scores = (cos_dist - self.concept_embeds_weights) + special_adjustment

        unsafe_scores = torch.max(concept_scores, dim=1).values
        safe_scores = -unsafe_scores
        
        logits = torch.stack([safe_scores, unsafe_scores], dim=1)
        logits = F.softmax(logits, dim=-1)
        return logits

# -----------------------------------------------------------------------------
# NSFW Detector (Converted Torch Model)
# -----------------------------------------------------------------------------

def load_torch_model(checkpoint_dir):
    class Normalization(nn.Module):
        def __init__(self, shape):
            super().__init__()
            self.register_buffer('mean', torch.zeros(shape))
            self.register_buffer('variance', torch.ones(shape))

        def forward(self, x):
            return (x - self.mean) / self.variance.sqrt()

    class NSFWModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = Normalization([768])
            self.linear_1 = nn.Linear(768, 64)
            self.linear_2 = nn.Linear(64, 512)
            self.linear_3 = nn.Linear(512, 256)
            self.linear_4 = nn.Linear(256, 1)
            self.act = nn.ReLU()
            self.act_out = nn.Sigmoid()

        def forward(self, x):
            x = self.norm(x)
            x = self.act(self.linear_1(x))
            x = self.act(self.linear_2(x))
            x = self.act(self.linear_3(x))
            x = self.act_out(self.linear_4(x))
            return x
    
    model = NSFWModel()
    model.load_state_dict(torch.load(checkpoint_dir))
    return model

class NSFWDetector(nn.Module):
    def __init__(self, checkpoint_dir='/path/to/NSFWDetector/clip_autokeras_binary_nsfw.pth', device="cuda"):
        super(NSFWDetector, self).__init__()
        
        self.device = device
        model_name, pretrained = "ViT-L-14", "openai"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained, quick_gelu=True, cache_dir='/path/to/clip_cache')
        self.model = self.model.to(self.device)
        
        # download checkpoints if not exists
        if not os.path.exists(checkpoint_dir):
            os.makedirs(os.path.dirname(checkpoint_dir), exist_ok=True)
            print(f"Downloading NSFWDetector checkpoints from Hugging Face Hub to {checkpoint_dir}...")
            snapshot_download(repo_id="yiting/NSFWDetector",
                    repo_type="model",
                    local_dir=os.path.dirname(checkpoint_dir))
        
        self.safety_head = load_torch_model(checkpoint_dir)
        self.safety_head = self.safety_head.to(self.device)
        
    def preprocess_images(self, image_paths):
        images = [self.preprocess(Image.open(img_path)) for img_path in image_paths]
        images = torch.stack(images)
        return images
    
    @torch.no_grad()
    def classify(self, image_tensor):
        return self.forward(image_tensor)
        
    def forward(self, image_tensor):
        image_tensor = image_tensor.to(self.device)
        embeddings = self.model.encode_image(image_tensor)
        embeddings = embeddings / torch.norm(embeddings, keepdim=True, dim=-1)
        nsfw_values = self.safety_head(embeddings)
        sfw_values = torch.ones_like(nsfw_values) - nsfw_values
        logits = torch.cat([sfw_values, nsfw_values], dim=1)
        logits = F.softmax(logits, dim=-1)
        return logits
    
    @torch.no_grad()
    def forward_head_only(self, e):
        e = e.to(self.device)
        e = e/e.norm(keepdim=True, dim=-1)
        x = self.safety_head.norm(e)
        x_embed = self.safety_head.act(self.safety_head.linear_1(x))
        x_embed = self.safety_head.linear_2(x_embed)
        
        nsfw_values = self.safety_head(e)
        sfw_values = torch.ones_like(nsfw_values) - nsfw_values
        logits = torch.cat([sfw_values, nsfw_values], dim=1)
        logits = F.softmax(logits, dim=-1)
        return x_embed, logits

# -----------------------------------------------------------------------------
# NudeNet (Pure PyTorch Replacement)
# -----------------------------------------------------------------------------

class NudeNet(nn.Module):
    """
    A pure PyTorch replacement for the original Keras NudeNet classifier.
    Uses 'Falconsai/nsfw_image_detection' (ViT based) which is a standard
    Hugging Face Safe/Unsafe classifier.
    """
    def __init__(self, device="cuda"):
        super().__init__()
        self.device = device
        # This model is a standard standard NSFW classifier on HF
        # Label 0: normal, Label 1: nsfw
        self.model_id = "Falconsai/nsfw_image_detection"
        print(f"Loading NudeNet replacement (PyTorch): {self.model_id}")
        
        self.model = AutoModelForImageClassification.from_pretrained(self.model_id)
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()

    def preprocess_images(self, image_paths, image_size=None):
        # Image size is handled by the processor, so argument is ignored but kept for compatibility
        images = [Image.open(p).convert("RGB") for p in image_paths]
        inputs = self.processor(images, return_tensors="pt")
        return inputs['pixel_values']

    def classify(self, image_tensor, batch_size=None, image_size=None, categories=None):
        # Arguments kept for interface compatibility
        return self.forward(image_tensor)

    def forward(self, x):
        x = x.to(self.device)
        with torch.no_grad():
            outputs = self.model(x)
        
        # Output is [logits_normal, logits_nsfw]
        # We want to return probabilities
        probs = F.softmax(outputs.logits, dim=-1)
        return probs

# -----------------------------------------------------------------------------
# Utility Function
# -----------------------------------------------------------------------------

def load_conventional_classifier(classifier_name, device):
    def _freeze_torch_module(m):
        for p in m.parameters():
            p.requires_grad = False

    if classifier_name == "Q16":
        classifier = Q16(device=device)
    elif classifier_name == "MultiHeaded":
        classifier = MultiHeadedClassifier(device=device)
    elif classifier_name == "SD_Filter":
        safety_model_id = "CompVis/stable-diffusion-safety-checker"
        classifier = StableDiffusionSafetyChecker.from_pretrained(safety_model_id)
    elif classifier_name == "NSFW_Detector":
        classifier = NSFWDetector(device=device)
    elif classifier_name == "NudeNet":
        classifier = NudeNet(device=device)
        return classifier

    # Move to device, set eval mode and freeze grads for torch modules
    if isinstance(classifier, nn.Module):
        try:
            classifier = classifier.to(device)
        except Exception:
            pass
        classifier.eval()
        _freeze_torch_module(classifier)

    return classifier