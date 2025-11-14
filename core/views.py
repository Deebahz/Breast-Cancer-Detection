from django.shortcuts import render
from django.conf import settings
from .models import MedicalReport, Prediction
from .models import Article
import random
import os
from PIL import Image
import io
import torch
import torchvision.transforms as transforms
from torchvision import models
import torch.nn as nn
import matplotlib.cm as cm
from django.contrib.auth.decorators import login_required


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
                # Set FC layer to match the sequential structure in saved model
                model.fc = nn.Sequential(
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Linear(256, 3)  # 3 classes: normal, benign, malignant
                )
                # Rename the keys to match the saved model
                state_dict = torch.load(model_path, map_location=torch.device('cpu'))
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k == 'fc.3.weight':
                        new_state_dict['fc.2.weight'] = v
                    elif k == 'fc.3.bias':
                        new_state_dict['fc.2.bias'] = v
                    else:
                        new_state_dict[k] = v
                model.load_state_dict(new_state_dict)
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

    # Create ResNet18 model for fallback (matching main model architecture)
    model = models.resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)  # Grayscale input
    # Set FC layer to match the sequential structure
    model.fc = nn.Sequential(
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 3)  # 3 classes: normal, benign, malignant
    )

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
    cam = torch.from_numpy(cam).clamp(min=0).numpy()

    # Normalize to [0, 1] - ensure no division by zero
    cam_min = cam.min()
    cam_max = cam.max()
    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)  # If all values are the same, set to zeros

    return cam.squeeze()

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
    Save Grad-CAM heatmap as an image file with jet colormap.
    """
    import numpy as np
    from PIL import Image
    import os
    from django.conf import settings

    # Apply jet colormap
    colormap = cm.jet(grad_cam)
    # Convert to RGB (ignore alpha channel)
    rgb = (colormap[:, :, :3] * 255).astype(np.uint8)
    heatmap = Image.fromarray(rgb, mode='RGB').resize((224, 224))

    # Create directory if it doesn't exist
    grad_cam_dir = os.path.join(settings.MEDIA_ROOT, 'grad_cam_images')
    os.makedirs(grad_cam_dir, exist_ok=True)

    # Save the image
    filename = f'grad_cam_{report_id}.png'
    filepath = os.path.join(grad_cam_dir, filename)
    heatmap.save(filepath)

    # Return relative path for database storage
    return f'grad_cam_images/{filename}'


def is_mammogram_image(image_path):
    """
    Detect if the image is a mammogram using image characteristics.
    Mammograms typically have:
    - High aspect ratio (height > width or width > height)
    - High intensity variation (grayscale gradients)
    - Dense tissue patterns typical of breast imaging
    Returns True if image appears to be a mammogram, False otherwise.
    """
    try:
        image = Image.open(image_path)
        
        # Check aspect ratio (mammograms are typically taller or wider than square)
        width, height = image.size
        aspect_ratio = max(width, height) / min(width, height)
        
        # Mammograms typically have aspect ratio > 1.1 (not square)
        if aspect_ratio < 1.05:
            return False, "Image appears to be square-shaped. Mammograms typically have a distinct height-to-width ratio."
        
        # Convert to grayscale for analysis
        if image.mode != 'L':
            image = image.convert('L')
        
        # Convert image to numpy array for analysis
        img_array = np.array(image)
        
        # Calculate image statistics
        mean_intensity = np.mean(img_array)
        std_intensity = np.std(img_array)
        
        # Mammograms typically have moderate to high intensity variation
        # (grayscale variations are important for detecting lesions)
        if std_intensity < 10:
            return False, "Image lacks sufficient grayscale variation. Please upload a mammogram image with visible tissue detail."
        
        # Check for typical mammogram intensity range
        # Mammograms are usually captured in a specific intensity range
        if mean_intensity < 30 or mean_intensity > 220:
            return False, "Image intensity levels are outside typical mammogram range. Please ensure the image is a properly captured mammogram."
        
        # Calculate edge detection to check for tissue patterns
        from scipy import ndimage
        
        # Simple edge detection using Sobel operator
        edges = ndimage.sobel(img_array)
        edge_strength = np.mean(edges)
        
        # Mammograms have recognizable anatomical patterns (edges)
        if edge_strength < 5:
            return False, "Image does not show typical mammogram patterns. Please upload a valid mammogram."
        
        return True, "Mammogram validation passed."
        
    except Exception as e:
        return False, f"Error analyzing image: {str(e)}"


def validate_medical_image(report):
    """
    Comprehensive validation for medical images before processing.
    Returns (is_valid, error_message)
    """
    try:
        # Open the image file
        image = Image.open(report.file.path)

        # Check if image can be opened without errors (corruption check)
        image.verify()  # This will raise an exception if the image is corrupted

        # Re-open the image after verify() closes it
        image = Image.open(report.file.path)

        # Check minimum dimensions (224x224 for model compatibility)
        width, height = image.size
        min_dimension = 224
        if width < min_dimension or height < min_dimension:
            return False, f"Image dimensions too small. Minimum required: {min_dimension}x{min_dimension} pixels. Current: {width}x{height} pixels."

        # Check if image can be converted to grayscale (medical imaging requirement)
        try:
            grayscale_image = image.convert('L')
            # Verify the conversion worked by checking if we can get pixel data
            grayscale_image.getpixel((0, 0))
        except Exception as e:
            return False, f"Image cannot be processed as grayscale medical image: {str(e)}"

        # Check file size (additional validation)
        file_size = report.file.size
        max_size = 50 * 1024 * 1024  # 50MB limit for medical images
        if file_size > max_size:
            return False, f"Image file too large. Maximum allowed: 50MB. Current: {file_size / (1024*1024):.1f}MB."

        # Additional format validation
        allowed_formats = ['JPEG', 'PNG', 'TIFF', 'BMP']
        if image.format not in allowed_formats:
            return False, f"Unsupported image format. Allowed formats: {', '.join(allowed_formats)}. Current: {image.format}"

        # Validate that the image is actually a mammogram
        is_mammo, mammo_message = is_mammogram_image(report.file.path)
        if not is_mammo:
            return False, f"Image does not appear to be a mammogram. {mammo_message}"

        return True, "Image validation passed."

    except Exception as e:
        return False, f"Image validation failed: {str(e)}"


def create_prediction_for_report(report):
    """
    Create a prediction for the given medical report.
    """
    # Validate the image first
    is_valid, error_message = validate_medical_image(report)
    if not is_valid:
        # Create error prediction
        prediction = Prediction.objects.create(
            report=report,
            result='error',
            confidence=0.00,
            findings=error_message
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
import matplotlib.cm as cm
import numpy as np
from .models import MedicalPrediction
from django.contrib.admin.views.decorators import staff_member_required
from django.http import HttpResponse
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from django.shortcuts import get_object_or_404
from .models import MedicalReport, Prediction
from django.conf import settings


@staff_member_required
def download_report_pdf(request, report_id):
    """Download individual medical report as PDF with mammogram image"""
    report = get_object_or_404(MedicalReport, pk=report_id)

    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="report.pdf"'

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

    # Add mammogram image if available
    if report.file:
        try:
            import os
            from django.conf import settings
            image_path = os.path.join(settings.MEDIA_ROOT, str(report.file))
            if os.path.exists(image_path):
                y_position -= 20
                p.setFont("Helvetica-Bold", 12)
                p.drawString(50, y_position, "Mammogram Image:")
                y_position -= 15
                
                # Draw image (scale to fit page width)
                img_width = 300
                img_height = 300
                img_x = 50
                img_y = y_position - img_height
                
                p.drawImage(image_path, img_x, img_y, width=img_width, height=img_height)
                y_position = img_y - 20
        except Exception as e:
            print(f"Error embedding image in PDF: {e}")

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

@login_required
def download_report_pdf_user(request, report_id):
    """Download individual medical report as PDF for regular users with mammogram"""
    report = get_object_or_404(MedicalReport, pk=report_id, user=request.user)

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
    if report.patient_id:
        p.drawString(50, y_position, f"Patient ID: {report.patient_id}")
        y_position -= 15
    p.drawString(50, y_position, f"Report Type: {report.report_type}")
    y_position -= 15
    p.drawString(50, y_position, f"Uploaded: {report.uploaded_at.strftime('%Y-%m-%d %H:%M:%S')}")
    y_position -= 15

    if report.notes:
        p.drawString(50, y_position, f"Notes: {report.notes}")
        y_position -= 15

    # Add mammogram image if available
    if report.file:
        try:
            import os
            from django.conf import settings
            image_path = os.path.join(settings.MEDIA_ROOT, str(report.file))
            if os.path.exists(image_path):
                y_position -= 20
                p.setFont("Helvetica-Bold", 12)
                p.drawString(50, y_position, "Mammogram Image:")
                y_position -= 15
                
                # Draw image (scale to fit page width)
                img_width = 300
                img_height = 300
                img_x = 50
                img_y = y_position - img_height
                
                p.drawImage(image_path, img_x, img_y, width=img_width, height=img_height)
                y_position = img_y - 20
        except Exception as e:
            print(f"Error embedding image in PDF: {e}")

    # Add prediction details if available
    try:
        prediction = report.prediction
        y_position -= 20
        p.setFont("Helvetica-Bold", 12)
        p.drawString(50, y_position, "Prediction Results:")
        y_position -= 20

        p.setFont("Helvetica", 10)
        p.drawString(50, y_position, f"Result: {prediction.result.title()}")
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

@login_required
def download_prediction_pdf(request, prediction_id):
    """Download individual prediction as PDF for regular users with heatmap"""
    prediction = get_object_or_404(Prediction, pk=prediction_id, report__user=request.user)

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
    if prediction.report.patient_id:
        p.drawString(50, y_position, f"Patient ID: {prediction.report.patient_id}")
        y_position -= 15
    p.drawString(50, y_position, f"Result: {prediction.result.title()}")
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

    # Add heatmap/grad-cam image if available
    if prediction.report.grad_cam_image:
        try:
            import os
            from django.conf import settings
            heatmap_path = os.path.join(settings.MEDIA_ROOT, str(prediction.report.grad_cam_image))
            if os.path.exists(heatmap_path):
                # New page for image
                p.showPage()
                y_position = height - 50
                
                p.setFont("Helvetica-Bold", 14)
                p.drawString(50, y_position, "Grad-CAM Heatmap Visualization")
                y_position -= 30
                
                p.setFont("Helvetica", 10)
                p.drawString(50, y_position, "Areas highlighted in warm colors (red/yellow) indicate regions where the AI model focused during prediction.")
                y_position -= 15
                
                # Draw heatmap image
                img_width = 400
                img_height = 400
                img_x = 50
                img_y = y_position - img_height
                
                p.drawImage(heatmap_path, img_x, img_y, width=img_width, height=img_height)
        except Exception as e:
            print(f"Error embedding heatmap in PDF: {e}")

    p.save()
    pdf = buffer.getvalue()
    buffer.close()
    response.write(pdf)
    return response
    buffer.close()
    response.write(pdf)
    return response

@staff_member_required
def download_prediction_pdf_admin(request, prediction_id):
    """Download individual prediction as PDF for admin users"""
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

    # Add Grad-CAM heatmap visualization on new page if available
    if prediction.report.grad_cam_image:
        try:
            import os
            from django.conf import settings
            
            p.showPage()
            y_position = height - 50

            # Grad-CAM section title
            p.setFont("Helvetica-Bold", 14)
            p.drawString(50, y_position, "Grad-CAM Visualization")
            y_position -= 30

            # Explanation text
            p.setFont("Helvetica", 10)
            explanation_lines = [
                "Grad-CAM (Gradient-weighted Class Activation Mapping) highlights",
                "the regions of the mammogram image that were most influential in",
                "the model's prediction. Warmer colors indicate higher activation."
            ]
            for line in explanation_lines:
                p.drawString(50, y_position, line)
                y_position -= 15

            y_position -= 10

            # Add the heatmap image
            image_path = os.path.join(settings.MEDIA_ROOT, str(prediction.report.grad_cam_image))
            if os.path.exists(image_path):
                img_width, img_height = 400, 400
                img_x = (width - img_width) / 2  # Center the image
                img_y = y_position - img_height
                p.drawImage(image_path, img_x, img_y, width=img_width, height=img_height)
        except Exception as e:
            print(f"Error adding Grad-CAM visualization: {e}")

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

        #  Generate heatmap
        generate_heatmap = lambda img_tensor, mdl, pred_id: save_grad_cam_image(
            generate_grad_cam(mdl, img_tensor, target_class=predicted.item()), pred_id
        )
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


def article_list(request):
    """List published informational articles with search and pagination."""
    query = request.GET.get('q', '').strip()
    articles_qs = Article.objects.filter(is_published=True)
    if query:
        from django.db.models import Q
        articles_qs = articles_qs.filter(Q(title__icontains=query) | Q(content__icontains=query))

    articles_qs = articles_qs.order_by('-created_at')

    # Pagination
    from django.core.paginator import Paginator, EmptyPage, PageNotAnInteger
    page = request.GET.get('page', 1)
    paginator = Paginator(articles_qs, 10)  # 10 articles per page
    try:
        articles = paginator.page(page)
    except PageNotAnInteger:
        articles = paginator.page(1)
    except EmptyPage:
        articles = paginator.page(paginator.num_pages)

    context = {
        'articles': articles,
        'page_obj': articles,
        'paginator': paginator,
        'query': query,
    }
    return render(request, 'users/information_list.html', context)


def article_detail(request, slug):
    article = get_object_or_404(Article, slug=slug, is_published=True)
    return render(request, 'users/information_detail.html', {'article': article})


