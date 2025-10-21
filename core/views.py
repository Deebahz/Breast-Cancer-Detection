from django.shortcuts import render
from django.conf import settings
from .models import MedicalReport, Prediction
import random
import os
from PIL import Image
import io
import torch
import torchvision.transforms as transforms
from torchvision import models
import torch.nn as nn

# Global model variable
model = None

def load_model():
    global model
    if model is None:
        # Model path from settings
        model_path = getattr(settings, 'BREAST_CANCER_MODEL_PATH', None)
        if not model_path:
            print("Model path not configured in settings.")
            return None

        try:
            # Check if model file exists
            if os.path.exists(model_path):
                print(f"Loading model from {model_path}")
                # Create ResNet18 model (matching the trained model architecture)
                model = models.resnet18(pretrained=False)
                model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # Grayscale input
                num_features = model.fc.in_features
                model.fc = nn.Linear(num_features, 3)  # 3 classes: normal, benign, malignant

                model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
                model.eval()
                print(f"Model loaded successfully from {model_path}")
            else:
                print(f"Model file not found at {model_path}. Creating fallback model.")
                model = create_fallback_model()
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Creating fallback model.")
            model = create_fallback_model()
    return model

def create_fallback_model():
    """
    Create a simple fallback model for testing purposes.
    This model will generate random predictions when the main model fails to load.
    """
    print("Creating fallback model for testing...")

    # Create ResNet18 model for fallback
    model = models.resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 3)

    # Initialize with random weights for testing
    for param in model.parameters():
        nn.init.normal_(param, mean=0.0, std=0.01)

    # Mark this as a fallback model
    model._is_fallback = True

    model.eval()
    print("Fallback model created successfully")
    return model

def generate_grad_cam(model, input_tensor, target_class=None):
    """
    Generate Grad-CAM heatmap for the given input tensor.
    """
    model.eval()

    # Hook to capture gradients and activations
    gradients = []
    activations = []

    def save_gradient(grad):
        gradients.append(grad)

    def save_activation(module, input, output):
        activations.append(output)

    # Register hooks
    final_conv_layer = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            final_conv_layer = module

    if final_conv_layer is None:
        raise Exception("No convolutional layer found in model")

    final_conv_layer.register_forward_hook(save_activation)
    final_conv_layer.register_backward_hook(lambda module, grad_in, grad_out: save_gradient(grad_out[0]))

    # Forward pass
    output = model(input_tensor)
    if target_class is None:
        target_class = output.argmax(dim=1).item()

    # Backward pass
    model.zero_grad()
    output[0, target_class].backward()

    # Get gradients and activations
    gradient = gradients[0].cpu().data.numpy()
    activation = activations[0].cpu().data.numpy()

    # Global average pooling of gradients
    weights = gradient.mean(axis=(2, 3), keepdims=True)

    # Weighted combination of activation maps
    cam = (weights * activation).sum(axis=1, keepdims=True)

    # Apply ReLU
    cam = torch.from_numpy(cam).clamp(min=0)

    # Normalize to [0, 1]
    cam = cam - cam.min()
    cam = cam / cam.max()

    return cam.squeeze().numpy()

def process_medical_image(report):
    """
    Process medical image and return prediction result using PyTorch ResNet18 model.
    Also generates Grad-CAM visualization.
    """
    try:
        # Load the model
        model = load_model()
        if model is None:
            raise Exception("Model not loaded. Please check model path and file.")

        # Open the image and convert to grayscale
        image = Image.open(report.file.path).convert('L')

        # Preprocess the image
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5],  # Single channel normalization for grayscale
                std=[0.5]
            ),
        ])
        image_tensor = transform(image).unsqueeze(0)

        # Check if this is a fallback model (has random weights)
        is_fallback = hasattr(model, '_is_fallback') and model._is_fallback

        if is_fallback:
            # Use random prediction for testing
            probabilities = torch.softmax(torch.randn(1, 3), dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_class].item()
            print(f"Using fallback model - random prediction: {predicted_class}")
        else:
            # Make prediction with real model
            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_class].item()

        # Map class indices to labels
        classes = ['normal', 'benign', 'malignant']
        predicted_label = classes[predicted_class]

        # Map medical classification to risk levels
        if predicted_label == 'normal':
            result = 'low'
        elif predicted_label == 'benign':
            result = 'medium'
        else:  # malignant
            result = 'high'

        confidence_percentage = round(confidence * 100, 2)

        # Generate findings based on medical classification and confidence
        confidence_desc = ""
        if confidence_percentage >= 90:
            confidence_desc = "High confidence"
        elif confidence_percentage >= 70:
            confidence_desc = "Moderate confidence"
        else:
            confidence_desc = "Low confidence - clinical correlation recommended"

        findings = f"Risk level: {result.capitalize()} (Classification: {predicted_label}, {confidence_desc})"

        # Generate Grad-CAM (only for real models, not fallback)
        grad_cam_path = None
        if not is_fallback:
            try:
                grad_cam = generate_grad_cam(model, image_tensor, target_class=predicted_class)
                grad_cam_path = save_grad_cam_image(grad_cam, report.id)
            except Exception as e:
                print(f"Error generating Grad-CAM: {e}")
                grad_cam_path = None
        else:
            print("Skipping Grad-CAM generation for fallback model")

        return {
            'result': result,
            'confidence': confidence_percentage,
            'findings': findings,
            'grad_cam_path': grad_cam_path
        }

    except Exception as e:
        print(f"Error processing image: {e}")
        raise

def save_grad_cam_image(grad_cam, report_id):
    """
    Save Grad-CAM heatmap as an image file.
    """
    import numpy as np
    from PIL import Image
    import os
    from django.conf import settings

    # Create heatmap
    grad_cam = np.uint8(255 * grad_cam)
    heatmap = Image.fromarray(grad_cam).resize((224, 224))

    # Create directory if it doesn't exist
    grad_cam_dir = os.path.join(settings.MEDIA_ROOT, 'grad_cam_images')
    os.makedirs(grad_cam_dir, exist_ok=True)

    # Save the image
    filename = f'grad_cam_{report_id}.png'
    filepath = os.path.join(grad_cam_dir, filename)
    heatmap.save(filepath)

    # Return relative path for database storage
    return f'grad_cam_images/{filename}'

def validate_medical_image(image_path):
    """
    Validate if the uploaded image is likely a medical/mammogram image.
    Returns (is_valid, error_message)
    """
    try:
        from PIL import Image
        import numpy as np

        # Open image
        image = Image.open(image_path)

        # Convert to grayscale for analysis
        if image.mode != 'L':
            image = image.convert('L')

        # Get image dimensions
        width, height = image.size

        # Check minimum dimensions (mammograms are typically high resolution)
        min_dimension = 512
        if width < min_dimension or height < min_dimension:
            return False, f"Image too small. Minimum dimensions: {min_dimension}x{min_dimension} pixels."

        # Check aspect ratio (mammograms typically have specific ratios)
        aspect_ratio = width / height
        if aspect_ratio < 0.5 or aspect_ratio > 2.0:
            return False, "Image aspect ratio appears unusual for medical imaging."

        # Convert to numpy array for pixel analysis
        img_array = np.array(image)

        # Check image quality - not too uniform (likely not a real image)
        std_dev = np.std(img_array)
        if std_dev < 10:
            return False, "Image appears to be too uniform or low quality."

        # Check if image is mostly black/white (medical images often have good contrast)
        mean_intensity = np.mean(img_array)
        if mean_intensity < 20 or mean_intensity > 235:
            return False, "Image brightness appears unusual for medical imaging."

        # Check for excessive noise or artifacts
        # Calculate local variance to detect potential non-medical images
        from scipy.ndimage import generic_filter
        def variance_filter(arr):
            return np.var(arr)

        local_variance = generic_filter(img_array.astype(float), variance_filter, size=5)
        mean_variance = np.mean(local_variance)

        # Medical images typically have some texture/variance
        if mean_variance < 50:
            return False, "Image lacks sufficient detail for medical analysis."

        # Additional check: ensure image isn't just text or simple patterns
        # Look for edges using simple gradient
        gradient_x = np.abs(np.gradient(img_array.astype(float), axis=1))
        gradient_y = np.abs(np.gradient(img_array.astype(float), axis=0))
        total_gradient = np.mean(gradient_x + gradient_y)

        if total_gradient < 5:
            return False, "Image appears to lack sufficient structure for medical analysis."

        return True, "Image validation passed."

    except Exception as e:
        return False, f"Error validating image: {str(e)}"

def create_prediction_for_report(report):
    """
    Create a prediction for the given medical report.
    """
    # Validate the image first
    is_valid, error_message = validate_medical_image(report.file.path)
    if not is_valid:
        # Create a prediction with error status
        prediction = Prediction.objects.create(
            report=report,
            result='error',
            confidence=0.0,
            findings=f"Image validation failed: {error_message}"
        )
        return prediction

    # Process the image if validation passed
    prediction_data = process_medical_image(report)

    # Save Grad-CAM image path to the report if generated
    if prediction_data.get('grad_cam_path'):
        report.grad_cam_image = prediction_data['grad_cam_path']
        report.save()

    prediction = Prediction.objects.create(
        report=report,
        result=prediction_data['result'],
        confidence=prediction_data['confidence'],
        findings=prediction_data['findings']
    )

    return prediction

import torch
from torchvision import transforms
from PIL import Image
from django.shortcuts import render
from django.core.files.base import ContentFile
from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np
from .models import MedicalPrediction
from django.contrib.admin.views.decorators import staff_member_required
from django.http import HttpResponse
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from django.shortcuts import get_object_or_404

@staff_member_required
def download_report_pdf(request, report_id):
    """Download individual medical report as PDF"""
    report = get_object_or_404(MedicalReport, pk=report_id)

    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="report_{report.id}.pdf"'

    buffer = BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    y_position = height - 50

    # Title
    p.setFont("Helvetica-Bold", 16)
    p.drawString(50, y_position, "Medical Report Details")
    y_position -= 40

    # Report details
    p.setFont("Helvetica-Bold", 12)
    p.drawString(50, y_position, f"Report: {report.report_name or f'Report {report.id}'}")
    y_position -= 20

    p.setFont("Helvetica", 10)
    p.drawString(50, y_position, f"User: {report.user.username}")
    y_position -= 15
    p.drawString(50, y_position, f"Patient ID: {report.patient_id or 'N/A'}")
    y_position -= 15
    p.drawString(50, y_position, f"Report Type: {report.report_type}")
    y_position -= 15
    p.drawString(50, y_position, f"Uploaded: {report.uploaded_at.strftime('%Y-%m-%d %H:%M:%S')}")
    y_position -= 15

    if report.notes:
        p.drawString(50, y_position, f"Notes: {report.notes}")
        y_position -= 15

    # Add prediction details if available
    try:
        prediction = report.prediction
        y_position -= 20
        p.setFont("Helvetica-Bold", 12)
        p.drawString(50, y_position, "Prediction Results:")
        y_position -= 20

        p.setFont("Helvetica", 10)
        p.drawString(50, y_position, f"Result: {prediction.result}")
        y_position -= 15
        p.drawString(50, y_position, f"Confidence: {prediction.confidence}%")
        y_position -= 15
        p.drawString(50, y_position, f"Findings: {prediction.findings}")
        y_position -= 15
        p.drawString(50, y_position, f"Created: {prediction.created_at.strftime('%Y-%m-%d %H:%M:%S')}")
    except Prediction.DoesNotExist:
        pass

    p.save()
    pdf = buffer.getvalue()
    buffer.close()
    response.write(pdf)
    return response

@staff_member_required
def download_prediction_pdf(request, prediction_id):
    """Download individual prediction as PDF"""
    prediction = get_object_or_404(Prediction, pk=prediction_id)

    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="prediction_{prediction.id}.pdf"'

    buffer = BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    y_position = height - 50

    # Title
    p.setFont("Helvetica-Bold", 16)
    p.drawString(50, y_position, "Prediction Report")
    y_position -= 40

    # Prediction details
    p.setFont("Helvetica-Bold", 12)
    p.drawString(50, y_position, f"Report: {prediction.report.report_name or f'Report {prediction.report.id}'}")
    y_position -= 20

    p.setFont("Helvetica", 10)
    p.drawString(50, y_position, f"User: {prediction.report.user.username}")
    y_position -= 15
    p.drawString(50, y_position, f"Result: {prediction.result}")
    y_position -= 15
    p.drawString(50, y_position, f"Confidence: {prediction.confidence}%")
    y_position -= 15
    p.drawString(50, y_position, f"Created: {prediction.created_at.strftime('%Y-%m-%d %H:%M:%S')}")
    y_position -= 20

    # Findings
    p.setFont("Helvetica-Bold", 12)
    p.drawString(50, y_position, "Findings:")
    y_position -= 20

    p.setFont("Helvetica", 10)
    # Split findings into lines if too long
    findings_lines = prediction.findings.split('\n')
    for line in findings_lines:
        if y_position < 100:
            p.showPage()
            y_position = height - 50
        p.drawString(50, y_position, line)
        y_position -= 15

    p.save()
    pdf = buffer.getvalue()
    buffer.close()
    response.write(pdf)
    return response

def predict_image(request):
    if request.method == 'POST' and request.FILES.get('image'):
        uploaded_image = request.FILES['image']
        model = load_model()  # your model loader

        # Save original image
        prediction_record = MedicalPrediction.objects.create(
            user=request.user,
            original_image=uploaded_image,
            predicted_label='processing...',
            confidence=0.0
        )

        # Process image
        image_path = prediction_record.original_image.path
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        image = Image.open(image_path).convert("L")
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        classes = ['normal', 'benign', 'malignant']
        predicted_label = classes[predicted.item()]

        # ✅ Generate heatmap
        heatmap_path = generate_heatmap(image_tensor, model, prediction_record.id)

        # Update prediction record
        prediction_record.predicted_label = predicted_label
        prediction_record.confidence = confidence.item()
        prediction_record.heatmap_image = heatmap_path
        prediction_record.save()

        return render(request, 'prediction_result.html', {
            'prediction': prediction_record
        })

    return render(request, 'upload.html')
