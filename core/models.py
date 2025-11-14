from django.db import models
from django.contrib.auth.models import User
from django.core.files.storage import default_storage
import os
from django.utils.text import slugify
from django.utils import timezone

class MedicalReport(models.Model):
    REPORT_TYPES = [
        ('mammogram', 'Mammogram'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE)
    file = models.FileField(upload_to='medical_reports/')
    grad_cam_image = models.ImageField(upload_to='grad_cam_images/', blank=True, null=True)
    report_name = models.CharField(max_length=255, blank=True, null=True, help_text="Name/identifier for this report")
    patient_id = models.CharField(max_length=100, blank=True, null=True, help_text="Patient unique identifier")
    report_type = models.CharField(max_length=20, choices=REPORT_TYPES, default='mammogram')
    notes = models.TextField(blank=True, null=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        report_name = self.report_name or f"Report {self.id}"
        return f"{self.user.username} - {report_name} - {self.uploaded_at.date()}"

    def delete(self, *args, **kwargs):
        # Delete the files from storage when the model is deleted
        if self.file:
            if default_storage.exists(self.file.name):
                default_storage.delete(self.file.name)
        if self.grad_cam_image:
            if default_storage.exists(self.grad_cam_image.name):
                default_storage.delete(self.grad_cam_image.name)
        super().delete(*args, **kwargs)


class Prediction(models.Model):
    RISK_LEVELS = [
        ('low', 'Low Risk'),
        ('medium', 'Medium Risk'),
        ('high', 'High Risk'),
    ]

    report = models.OneToOneField(MedicalReport, on_delete=models.CASCADE)
    result = models.CharField(max_length=20, choices=RISK_LEVELS, default='low')
    confidence = models.DecimalField(max_digits=5, decimal_places=2, help_text="Confidence percentage (0-100)")
    findings = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Prediction for {self.report} - {self.result} ({self.confidence}%)"

    @property
    def risk_color(self):
        if self.result == 'high':
            return 'danger'
        elif self.result == 'medium':
            return 'warning'
        else:
            return 'success'
        
        from django.db import models
from django.contrib.auth.models import User

class MedicalPrediction(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    original_image = models.ImageField(upload_to='mammograms/')
    heatmap_image = models.ImageField(upload_to='heatmaps/', null=True, blank=True)
    predicted_label = models.CharField(max_length=50)
    confidence = models.FloatField()
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} - {self.predicted_label} ({self.confidence:.2f})"


class Article(models.Model):
    """Simple information/article model editable via Django admin."""
    title = models.CharField(max_length=255)
    slug = models.SlugField(max_length=255, unique=True, blank=True)
    content = models.TextField()
    is_published = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return self.title

    def save(self, *args, **kwargs):
        if not self.slug:
            base_slug = slugify(self.title)[:200]
            slug = base_slug
            counter = 1
            from django.db.models import Q
            while Article.objects.filter(slug=slug).exclude(pk=self.pk).exists():
                slug = f"{base_slug}-{counter}"
                counter += 1
            self.slug = slug
        super().save(*args, **kwargs)

