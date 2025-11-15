from django.urls import include, path
from . import views
from django.contrib.auth import views as auth_views
from core import views as core_views
from django.urls import path
from core import models as core_models

urlpatterns = [
    path('login/', views.user_login, name='login'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('logout/', views.user_logout, name='logout'),
    path('landingpage/', views.landing_page, name='landingpage'),
    path('register/', views.user_register, name='register'),  # Added registration path
    path('verify_otp/', views.verify_otp, name='verify_otp'),
    path('email_verification_pending/', views.email_verification_pending, name='email_verification_pending'),
    path('verify_email/<str:token>/', views.verify_email, name='verify_email'),
    path('', views.landing_page, name='home'),
    path('upload_report/', views.upload_report, name='upload_report'),
    path('view_predictions/', views.view_predictions, name='view_predictions'),
    path('interpretation/', views.interpretation, name='interpretation'),
    path('interpretation/<int:prediction_id>/', views.interpretation_detail, name='interpretation_detail'),
    path('account_settings/', views.account_settings, name='account_settings'),
    path('about/', views.about, name='about'),
    path('admin/user-management/', views.admin_user_management, name='admin_user_management'),
    path('contact/', views.contact_view, name='contact'),
    path('admin/download/report/<int:report_id>/pdf/', core_views.download_report_pdf, name='admin_download_report_pdf'),
    path('download/report/<int:report_id>/pdf/', core_views.download_report_pdf_user, name='download_report_pdf'),
    path('admin/download/prediction/<int:prediction_id>/pdf/', core_views.download_prediction_pdf_admin, name='admin_download_prediction_pdf'),
    path('download/prediction/<int:prediction_id>/pdf/', core_views.download_prediction_pdf, name='download_prediction_pdf'),
    path('information/', core_views.article_list, name='information'),
    path('information/<slug:slug>/', core_views.article_detail, name='information_detail'),
    path('export/reports/csv/', views.export_reports_csv, name='export_reports_csv'),
    path('export/predictions/csv/', views.export_predictions_csv, name='export_predictions_csv'),
    




    # Password reset URLs
    path('login/reset_password/', views.CustomPasswordResetView.as_view(), name='password_reset'),
    path('login/password_reset_done/', views.CustomPasswordResetDoneView.as_view(), name='password_reset_done'),
    path('login/password-reset-confirm/<uidb64>/<token>/', views.CustomPasswordResetConfirmView.as_view(), name='password_reset_confirm'),
    path('password-reset/complete/', views.CustomPasswordResetCompleteView.as_view(), name='password_reset_complete'),


]
