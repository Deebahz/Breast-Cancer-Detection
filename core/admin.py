from django.contrib import admin
from django.http import HttpResponse
from django.urls import reverse
from django.utils.html import format_html
from .models import MedicalReport, Prediction
from .models import Article
import csv
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO
from django.contrib.admin.views.decorators import staff_member_required
from django.utils.decorators import method_decorator

@admin.register(MedicalReport)
class MedicalReportAdmin(admin.ModelAdmin):
    list_display = ('user', 'report_name', 'report_type', 'patient_id', 'uploaded_at', 'download_actions')
    search_fields = ('user__username', 'report_name', 'patient_id')
    list_filter = ('report_type', 'uploaded_at')
    actions = ['download_csv', 'download_pdf']

    def download_actions(self, obj):
        return format_html(
            '<a class="button" href="{}">Download PDF</a>',
            reverse('admin_download_report_pdf', args=[obj.pk])
        )
    download_actions.short_description = 'Actions'

    def download_csv(self, request, queryset):
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="medical_reports.csv"'

        writer = csv.writer(response)
        writer.writerow(['User', 'Report Name', 'Patient ID', 'Report Type', 'Uploaded At', 'Notes'])

        for report in queryset:
            writer.writerow([
                report.user.username,
                report.report_name or '',
                report.patient_id or '',
                report.report_type,
                report.uploaded_at.strftime('%Y-%m-%d %H:%M:%S'),
                report.notes or ''
            ])

        return response
    download_csv.short_description = "Download selected reports as CSV"

    def download_pdf(self, request, queryset):
        response = HttpResponse(content_type='application/pdf')
        response['Content-Disposition'] = 'attachment; filename="medical_reports.pdf"'

        buffer = BytesIO()
        p = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter

        styles = getSampleStyleSheet()
        title_style = styles['Heading1']
        normal_style = styles['Normal']

        y_position = height - 50

        # Title
        p.setFont("Helvetica-Bold", 16)
        p.drawString(50, y_position, "Medical Reports Export")
        y_position -= 40

        for report in queryset:
            if y_position < 100:  # New page if needed
                p.showPage()
                y_position = height - 50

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
            y_position -= 20

        p.save()
        pdf = buffer.getvalue()
        buffer.close()
        response.write(pdf)
        return response
    download_pdf.short_description = "Download selected reports as PDF"

@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ('report', 'result', 'confidence', 'created_at', 'download_actions')
    search_fields = ('report__report_name', 'result')
    list_filter = ('result', 'created_at')
    actions = ['download_csv']

    def download_actions(self, obj):
        return format_html(
            '<a class="button" href="{}">Download PDF</a>',
            reverse('admin_download_prediction_pdf', args=[obj.pk])
        )
    download_actions.short_description = 'Actions'

    def download_csv(self, request, queryset):
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="predictions.csv"'

        writer = csv.writer(response)
        writer.writerow(['Report', 'User', 'Result', 'Confidence', 'Findings', 'Created At'])

        for prediction in queryset:
            writer.writerow([
                prediction.report.report_name or f'Report {prediction.report.id}',
                prediction.report.user.username,
                prediction.result,
                f"{prediction.confidence}%",
                prediction.findings,
                prediction.created_at.strftime('%Y-%m-%d %H:%M:%S')
            ])

        return response
    download_csv.short_description = "Download selected predictions as CSV"


@admin.register(Article)
class ArticleAdmin(admin.ModelAdmin):
    list_display = ('title', 'is_published', 'created_at', 'updated_at')
    search_fields = ('title',)
    list_filter = ('is_published', 'created_at')
    prepopulated_fields = {"slug": ("title",)}
