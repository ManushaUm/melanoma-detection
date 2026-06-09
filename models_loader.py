import torch
import torch.nn as nn
import torchvision.models as models
import timm
import cv2
import numpy as np
import os
import time

class MelanomaClassifierSuite:
    def __init__(self, models_dir=None):
        self.device = torch.device("cpu") # Force CPU for local web server inference consistency
        
        # Calculate absolute path relative to the file location
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if models_dir is None:
            self.models_dir = os.path.join(base_dir, "models")
        else:
            self.models_dir = os.path.abspath(models_dir)
            
        self.models = {}
        
        # Model-specific thresholds optimized for recall >= 0.90
        self.thresholds = {
            'mobilenetv2': 0.45124778,
            'densenet121': 0.4897772,
            'resnet50': 0.46133655,
            'nasnetmobile': 0.41956335
        }
        
        # Load all models on initialization
        self._load_models()

    def _load_models(self):
        # 1. DenseNet121
        try:
            print("Loading DenseNet121...")
            model = models.densenet121(pretrained=False)
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(1024, 1)
            )
            path = os.path.join(self.models_dir, "best_densenet121_model.pth")
            state_dict = torch.load(path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self.models['densenet121'] = model
            print("  [OK] DenseNet121 loaded.")
        except Exception as e:
            print(f"  [ERROR] DenseNet121 load failed: {e}")

        # 2. MobileNetV2
        try:
            print("Loading MobileNetV2...")
            model = models.mobilenet_v2(pretrained=False)
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(1280, 1)
            )
            path = os.path.join(self.models_dir, "best_mobilenetv2_model.pth")
            state_dict = torch.load(path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self.models['mobilenetv2'] = model
            print("  [OK] MobileNetV2 loaded.")
        except Exception as e:
            print(f"  [ERROR] MobileNetV2 load failed: {e}")

        # 3. ResNet50
        try:
            print("Loading ResNet50...")
            model = models.resnet50(pretrained=False)
            model.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(2048, 1)
            )
            path = os.path.join(self.models_dir, "best_resnet50_model.pth")
            state_dict = torch.load(path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self.models['resnet50'] = model
            print("  [OK] ResNet50 loaded.")
        except Exception as e:
            print(f"  [ERROR] ResNet50 load failed: {e}")

        # 4. NASNetMobile (mnasnet_100)
        try:
            print("Loading NASNetMobile (mnasnet_100)...")
            model = timm.create_model('mnasnet_100', pretrained=False)
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(1280, 1)
            )
            path = os.path.join(self.models_dir, "best_nasnetmobile_model.pth")
            state_dict = torch.load(path, map_location=self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self.models['nasnetmobile'] = model
            print("  [OK] NASNetMobile (mnasnet_100) loaded.")
        except Exception as e:
            print(f"  [ERROR] NASNetMobile load failed: {e}")

    @staticmethod
    def remove_hair(image, kernel_size=25, threshold=10):
        # Image hair removal via morphological Blackhat and inpainting (matching training notebook)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        _, mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        return cv2.inpaint(image, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    @staticmethod
    def normalize_color(image):
        # Contrast normalization in HSV space via CLAHE (matching training notebook)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        v_norm = clahe.apply(v)
        hsv_norm = cv2.merge([h, s, v_norm])
        return cv2.cvtColor(hsv_norm, cv2.COLOR_HSV2RGB)

    def preprocess_image(self, img_path):
        # 1. Load image using OpenCV
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not load image: {img_path}")
        
        # OpenCV loads in BGR. Convert to RGB.
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 2. Run preprocessing pipeline
        img_clean = self.remove_hair(img_rgb)
        img_normalized = self.normalize_color(img_clean)
        img_resized = cv2.resize(img_normalized, (224, 224), interpolation=cv2.INTER_AREA)
        
        # 3. Create tensor normalize (ImageNet stats)
        # Convert RGB image to float tensor of shape (3, 224, 224) normalized to [0,1]
        img_float = img_resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_tensor = (img_float - mean) / std
        img_tensor = img_tensor.transpose(2, 0, 1)  # HWC to CHW
        img_tensor = torch.tensor(img_tensor).unsqueeze(0)  # Shape: (1, 3, 224, 224)
        
        return img_tensor, img_resized

    def generate_saliency(self, model, img_tensor):
        # Clone tensor and set requires_grad to calculate gradients
        input_tensor = img_tensor.clone().detach().requires_grad_(True)
        
        # Set model to evaluation mode
        model.eval()
        
        # Forward pass
        output = model(input_tensor)
        score = output[0, 0]
        
        # Backward pass
        model.zero_grad()
        score.backward()
        
        # Get gradient of input image
        gradients = input_tensor.grad.data
        
        # Saliency map is the maximum absolute gradient across channels
        saliency, _ = torch.max(gradients.abs(), dim=1)
        saliency = saliency[0].cpu().numpy()
        
        # Normalize between 0 and 1
        saliency_max = saliency.max()
        saliency_min = saliency.min()
        if (saliency_max - saliency_min) > 0:
            saliency = (saliency - saliency_min) / (saliency_max - saliency_min)
        else:
            saliency = np.zeros_like(saliency)
            
        return saliency

    def predict_all(self, img_path, output_dir="static/images"):
        os.makedirs(output_dir, exist_ok=True)
        
        # Run preprocessing
        img_tensor, img_resized = self.preprocess_image(img_path)
        
        # Save preprocessed clean image for front-end view
        clean_img_filename = "clean_" + os.path.basename(img_path)
        clean_img_path = os.path.join(output_dir, clean_img_filename)
        cv2.imwrite(clean_img_path, cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR))
        
        results = {}
        
        for name, model in self.models.items():
            # Time the inference latency
            start_time = time.perf_counter()
            with torch.no_grad():
                output = model(img_tensor)
                prob = torch.sigmoid(output).item()
            latency = (time.perf_counter() - start_time) * 1000.0  # in ms
            
            # Generate saliency map
            saliency_map = self.generate_saliency(model, img_tensor)
            
            # Create a blended heatmap overlay
            saliency_uint8 = (saliency_map * 255).astype(np.uint8)
            heatmap_bgr = cv2.applyColorMap(saliency_uint8, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
            
            # Blend original preprocessed image and heatmap (60% image, 40% heatmap)
            blended = cv2.addWeighted(img_resized, 0.6, heatmap_rgb, 0.4, 0)
            
            # Save the heatmap image
            saliency_filename = f"saliency_{name}_{os.path.basename(img_path)}"
            saliency_path = os.path.join(output_dir, saliency_filename)
            cv2.imwrite(saliency_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
            
            # Label decision using model-specific threshold
            threshold = self.thresholds.get(name, 0.5)
            label = "Melanoma" if prob >= threshold else "Benign"
            confidence = prob if prob >= threshold else (1.0 - prob)
            
            results[name] = {
                "label": label,
                "confidence": round(confidence * 100, 2),  # Percentage
                "probability": round(prob, 4),             # Logit probability
                "latency_ms": round(latency, 1),
                "saliency_url": f"/static/images/{saliency_filename}"
            }
            
        return {
            "clean_image_url": f"/static/images/{clean_img_filename}",
            "predictions": results
        }

    def debug_predict(self, img_path, model_name=None):
        """
        Debug function to display detailed prediction information for each model.
        Useful for troubleshooting and verifying model outputs.
        
        Args:
            img_path: Path to the image file
            model_name: Optional specific model name. If None, debug all models.
        """
        print("\n" + "="*60)
        print("DEBUG PREDICTION OUTPUT")
        print("="*60)
        
        # Preprocess the image
        try:
            img_tensor, img_resized = self.preprocess_image(img_path)
        except Exception as e:
            print(f"[ERROR] Failed to preprocess image: {e}")
            return
        
        # Convert to device
        img_tensor = img_tensor.to(self.device)
        
        # Debug specific model or all models
        models_to_debug = {model_name: self.models[model_name]} if model_name and model_name in self.models else self.models
        
        for arch_name, model in models_to_debug.items():
            model.eval()
            with torch.no_grad():
                output = model(img_tensor)
                raw_logit = output.squeeze().item()  # raw output before sigmoid
                prob = torch.sigmoid(output).squeeze().item()
            
            threshold = self.thresholds.get(arch_name, 0.5)
            decision = "MELANOMA ✓" if prob >= threshold else "NOT MELANOMA ✓"
            
            print(f"\nModel       : {arch_name.upper()}")
            print(f"Raw Logit   : {raw_logit:.6f}")
            print(f"Probability : {prob:.6f}")
            print(f"Threshold   : {threshold:.6f}")
            print(f"Confidence  : {(max(prob, 1-prob) * 100):.2f}%")
            print(f"Decision    : {decision}")
        
        print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    # Small self-test script
    suite = MelanomaClassifierSuite()
    print("Suite loaded.")
