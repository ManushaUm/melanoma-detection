import os
import uuid
import shutil
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from models_loader import MelanomaClassifierSuite

base_dir = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, 
            static_folder=os.path.join(base_dir, "static"), 
            template_folder=os.path.join(base_dir, "templates"))

# Configure upload folder
# Note: Generated images (clean_*.*, saliency_*.*, uploads/*) are NOT tracked in git
# These are temporary/cache files generated during inference - see .gitignore
UPLOAD_FOLDER = os.path.join(base_dir, "static", "images", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB limit

# Initialize the model classifier suite
print("Loading PyTorch models suite. This might take a moment...")
classifier_suite = MelanomaClassifierSuite(models_dir=os.path.join(base_dir, "models"))
print("Models suite loaded and ready!")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"status": "error", "message": "No image file provided"}), 400
    
    file = request.files["image"]
    
    if file.filename == "":
        return jsonify({"status": "error", "message": "No file selected"}), 400
    
    if file and allowed_file(file.filename):
        # Generate a unique secure filename to prevent collisions
        ext = file.filename.rsplit(".", 1)[1].lower()
        unique_filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
        
        try:
            # Save uploaded image
            file.save(filepath)
            
            # Run inference and generate saliency maps
            results = classifier_suite.predict_all(filepath, output_dir=os.path.join("static", "images"))
            
            # Add original uploaded image url to response
            relative_uploaded_url = f"/static/images/uploads/{unique_filename}"
            results["original_image_url"] = relative_uploaded_url
            results["status"] = "success"
            
            return jsonify(results)
            
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500
            
    return jsonify({"status": "error", "message": "Invalid file type. Allowed: PNG, JPG, JPEG, WEBP"}), 400

@app.route("/api/debug-predict", methods=["POST"])
def debug_predict():
    """Debug endpoint to display detailed prediction information"""
    if "image" not in request.files:
        return jsonify({"status": "error", "message": "No image file provided"}), 400
    
    file = request.files["image"]
    model_name = request.form.get("model_name", None)  # Optional: specific model to debug
    
    if file.filename == "":
        return jsonify({"status": "error", "message": "No file selected"}), 400
    
    if file and allowed_file(file.filename):
        ext = file.filename.rsplit(".", 1)[1].lower()
        unique_filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
        
        try:
            file.save(filepath)
            # Call debug function (prints to console)
            classifier_suite.debug_predict(filepath, model_name=model_name)
            
            return jsonify({
                "status": "success",
                "message": "Debug info printed to console/terminal"
            })
            
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500
    
    return jsonify({"status": "error", "message": "Invalid file type"}), 400

@app.route("/api/cleanup", methods=["POST"])
def cleanup_generated_images():
    """
    Clean up all generated image files (clean_*.*, saliency_*.*) and uploads.
    These are temporary cache files not needed after inference is complete.
    """
    try:
        images_dir = os.path.join(base_dir, "static", "images")
        deleted_count = 0
        
        # Delete clean_*.* files
        for filename in os.listdir(images_dir):
            if filename.startswith("clean_"):
                filepath = os.path.join(images_dir, filename)
                if os.path.isfile(filepath):
                    os.remove(filepath)
                    deleted_count += 1
        
        # Delete saliency_*.* files
        for filename in os.listdir(images_dir):
            if filename.startswith("saliency_"):
                filepath = os.path.join(images_dir, filename)
                if os.path.isfile(filepath):
                    os.remove(filepath)
                    deleted_count += 1
        
        # Delete uploaded files
        uploads_dir = os.path.join(images_dir, "uploads")
        if os.path.exists(uploads_dir):
            for filename in os.listdir(uploads_dir):
                filepath = os.path.join(uploads_dir, filename)
                if os.path.isfile(filepath):
                    os.remove(filepath)
                    deleted_count += 1
        
        return jsonify({
            "status": "success",
            "message": f"Cleaned up {deleted_count} generated image files"
        })
    
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/training-curves")
def get_training_curves():
    # Helper endpoint to serve training curves image directly from root
    base_dir = os.path.dirname(os.path.abspath(__file__))
    curves_path = os.path.join(base_dir, "training_curves_all_models.png")
    if os.path.exists(curves_path):
        return send_file(curves_path, mimetype="image/png")
    return jsonify({"status": "error", "message": "Curves image not found"}), 404

if __name__ == "__main__":
    # Run server locally on port 5000
    app.run(host="0.0.0.0", port=5000, debug=False)
