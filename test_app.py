import os
import cv2
import numpy as np
from models_loader import MelanomaClassifierSuite

def create_dummy_image(filename="test_lesion.jpg"):
    # Create a 400x400 synthetic skin lesion image
    # Skin color background (pinkish/orange)
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    img[:, :] = [180, 200, 255] # Pink/Skin tone in BGR
    
    # Add a lesion spot in the center (dark brown/black circle)
    cv2.circle(img, (200, 200), 75, (40, 50, 80), -1) # Brown circle in BGR
    
    # Add some dummy hairs (dark thin lines)
    cv2.line(img, (50, 100), (350, 300), (10, 15, 20), 2)
    cv2.line(img, (300, 50), (100, 350), (15, 20, 25), 1)
    
    cv2.imwrite(filename, img)
    print(f"Created synthetic test image: {filename}")
    return filename

def test_pipeline():
    test_img = create_dummy_image()
    
    print("\n=== Initializing MelanomaClassifierSuite ===")
    try:
        suite = MelanomaClassifierSuite(models_dir="models")
    except Exception as e:
        print(f"Initialization Failed: {e}")
        return
    
    print("\n=== Running Preprocessing and Inference Pipeline ===")
    try:
        results = suite.predict_all(test_img, output_dir="static/images")
        print("Pipeline Execution: [SUCCESS]")
        
        # Verify result outputs
        print("\n=== Verification Output ===")
        print(f"Clean image saved at: {results['clean_image_url']}")
        print("\nModel Prediction Results:")
        for model_name, data in results['predictions'].items():
            print(f"- {model_name.upper()}:")
            print(f"  Verdict:    {data['label']}")
            print(f"  Confidence: {data['confidence']}% (raw prob: {data['probability']})")
            print(f"  Latency:    {data['latency_ms']} ms")
            print(f"  Saliency:   {data['saliency_url']}")
            
            # Check if saliency file was actually written to disk
            local_path = data['saliency_url'].lstrip('/')
            if os.path.exists(local_path):
                print(f"  [OK] Saliency image written successfully.")
            else:
                print(f"  [ERROR] Saliency image is missing at: {local_path}")
                
    except Exception as e:
        print(f"Pipeline Execution Failed: {e}")
    finally:
        # Clean up test file
        if os.path.exists(test_img):
            os.remove(test_img)
            print("\nCleaned up synthetic test image.")

if __name__ == "__main__":
    test_pipeline()
