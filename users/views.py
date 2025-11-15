from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.contrib import messages
from django.core.mail import send_mail
from django.http import HttpResponse, HttpResponseRedirect
from django.urls import reverse
from django.contrib.admin.views.decorators import staff_member_required
from django.utils.dateparse import parse_date
from django.db.models import Count
from matplotlib import cm
import numpy as np
from .models import EmailOTP, UserLoginRecord, Profile, EmailVerification
from core.models import MedicalReport, Prediction
from core.views import create_prediction_for_report
import datetime
from django.utils import timezone
from django.contrib.auth.views import PasswordResetView, PasswordResetConfirmView, PasswordResetDoneView, PasswordResetCompleteView

@login_required
def upload_report(request):
    print("Upload report view called")
    if request.method == 'POST':
        report_file = request.FILES.get('report_file')
        report_type = request.POST.get('report_type')
        notes = request.POST.get('notes', '').strip()
        report_name = request.POST.get('report_name', '').strip()
        patient_id = request.POST.get('patient_id', '').strip()

        # Validate file presence
        if not report_file:
            print("No file selected")
            messages.error(request, 'Please select a file to upload.')
            return redirect('upload_report')

        # Validate file type
        allowed_extensions = ['.pdf', '.jpg', '.jpeg', '.png']
        file_extension = '.' + report_file.name.split('.')[-1].lower()
        if file_extension not in allowed_extensions:
            print(f"Invalid extension: {file_extension}")
            messages.error(request, 'Invalid file type. Only PDF, JPG, PNG files are allowed.')
            return redirect('upload_report')

        # Validate file size (10MB limit)
        max_size = 10 * 1024 * 1024  # 10MB in bytes
        if report_file.size > max_size:
            print(f"File too large: {report_file.size}")
            messages.error(request, 'File size too large. Maximum size is 10MB.')
            return redirect('upload_report')

        print("Creating medical report")
        try:
            # Create MedicalReport instance
            medical_report = MedicalReport.objects.create(
                user=request.user,
                file=report_file,
                report_type=report_type,
                notes=notes,
                report_name=report_name if report_name else None,
                patient_id=patient_id if patient_id else None
            )
            print(f"MedicalReport created: {medical_report.id}")

            # Create prediction for the report
            prediction = create_prediction_for_report(medical_report)
            print(f"Prediction created: {prediction.id}")

            # Check prediction result
            if prediction.result == 'error':
                # Validation failed - delete the report and show error
                medical_report.delete()
                messages.error(request, f'Upload failed: {prediction.findings}')
                return redirect('upload_report')

            # Check if fallback model was used
            from core.views import model
            is_fallback = hasattr(model, '_is_fallback') and model._is_fallback

            if is_fallback:
                messages.warning(request, 'Report uploaded successfully! Using test model for prediction (random results). For accurate predictions, please ensure a trained model is available.')
            else:
                messages.success(request, 'Report uploaded successfully! Prediction has been generated.')
            return redirect('view_predictions')

        except Exception as e:
            print(f"Exception during upload: {str(e)}")
            messages.error(request, f'Error uploading report: {str(e)}')
            return redirect('upload_report')

    # GET request - show recent uploads
    recent_reports = MedicalReport.objects.filter(user=request.user).order_by('-uploaded_at')[:5]
    context = {
        'recent_reports': recent_reports
    }
    return render(request, 'users/upload_report.html', context)

@login_required
def view_predictions(request):
    try:
        import pytz
        from django.utils.timezone import localtime

        # Get filter parameters
        date_range = request.GET.get('date_range', 'all')
        risk_level = request.GET.get('risk_level', 'all')
        report_type_filter = request.GET.get('report_type', 'all')

        # Base queryset
        predictions = Prediction.objects.filter(report__user=request.user).select_related('report').order_by('-created_at')

        # Apply filters
        if date_range != 'all':
            from datetime import datetime, timedelta
            if date_range == 'last_30':
                cutoff = datetime.now() - timedelta(days=30)
            elif date_range == 'last_90':
                cutoff = datetime.now() - timedelta(days=90)
            elif date_range == 'last_year':
                cutoff = datetime.now() - timedelta(days=365)
            predictions = predictions.filter(created_at__gte=cutoff)

        if risk_level != 'all':
            predictions = predictions.filter(result=risk_level)

        if report_type_filter != 'all':
            predictions = predictions.filter(report__report_type=report_type_filter)

        # Convert created_at to local time
        import os
        local_tz = pytz.timezone(os.environ.get('TZ', 'UTC'))
        for prediction in predictions:
            prediction.created_at_local = localtime(prediction.created_at, local_tz)

        context = {
            'predictions': predictions,
            'date_range': date_range,
            'risk_level': risk_level,
            'report_type_filter': report_type_filter,
        }
        return render(request, 'users/view_predictions.html', context)
    except Exception as e:
        print(f"Error in view_predictions: {e}")
        import traceback
        traceback.print_exc()
        raise

@login_required
def interpretation(request):
    # Show the latest prediction of the logged-in user
    from core.models import Prediction
    prediction = Prediction.objects.filter(report__user=request.user).order_by('-created_at').first()
    context = {'prediction': prediction}
    return render(request, 'users/interpretation.html', context)

@login_required
def interpretation_detail(request, prediction_id):
    prediction = get_object_or_404(Prediction, id=prediction_id, report__user=request.user)
    context = {
        'prediction': prediction
    }
    return render(request, 'users/interpretation.html', context)

@login_required
def account_settings(request):
    try:
        # Get or create user profile
        profile, created = Profile.objects.get_or_create(
            user=request.user,
            defaults={
                'first_name': '',
                'last_name': '',
                'username': request.user.username
            }
        )

        if request.method == 'POST':
            action = request.POST.get('action')

            if action == 'update_profile':
                # Handle profile updates
                first_name = request.POST.get('first_name', '').strip()
                last_name = request.POST.get('last_name', '').strip()
                email = request.POST.get('email', '').strip()

                # Validate required fields
                if not first_name or not last_name:
                    messages.error(request, 'First name and last name are required.')
                    return redirect('account_settings')

                if not email:
                    messages.error(request, 'Email address is required.')
                    return redirect('account_settings')

                # Validate email format
                import re
                email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
                if not re.match(email_pattern, email):
                    messages.error(request, 'Please enter a valid email address.')
                    return redirect('account_settings')

                # Validate email uniqueness (if changed)
                if email != request.user.email:
                    if User.objects.filter(email=email).exclude(id=request.user.id).exists():
                        messages.error(request, 'Email already exists. Please use a different email.')
                        return redirect('account_settings')

                try:
                    # Update user email
                    request.user.email = email
                    request.user.save()

                    # Update profile
                    profile.first_name = first_name
                    profile.last_name = last_name
                    profile.save()

                    messages.success(request, 'Profile updated successfully!')
                    return redirect('account_settings')
                except Exception as e:
                    messages.error(request, f'Error updating profile: {str(e)}')
                    return redirect('account_settings')

            elif action == 'change_password':
                # Handle password changes
                current_password = request.POST.get('current_password')
                new_password = request.POST.get('new_password')
                confirm_password = request.POST.get('confirm_password')

                # Validate current password
                if not current_password:
                    messages.error(request, 'Current password is required.')
                    return redirect('account_settings')

                # Verify current password
                if not request.user.check_password(current_password):
                    messages.error(request, 'Current password is incorrect.')
                    return redirect('account_settings')

                # Validate new password
                if not new_password:
                    messages.error(request, 'New password is required.')
                    return redirect('account_settings')

                if len(new_password) < 8:
                    messages.error(request, 'New password must be at least 8 characters long.')
                    return redirect('account_settings')

                # Check password strength
                import re
                if not re.search(r'[A-Z]', new_password):
                    messages.error(request, 'New password must contain at least one uppercase letter.')
                    return redirect('account_settings')

                if not re.search(r'[a-z]', new_password):
                    messages.error(request, 'New password must contain at least one lowercase letter.')
                    return redirect('account_settings')

                if not re.search(r'\d', new_password):
                    messages.error(request, 'New password must contain at least one number.')
                    return redirect('account_settings')

                if new_password != confirm_password:
                    messages.error(request, 'New passwords do not match.')
                    return redirect('account_settings')

                # Check if new password is different from current
                if current_password == new_password:
                    messages.error(request, 'New password must be different from current password.')
                    return redirect('account_settings')

                try:
                    # Update password
                    request.user.set_password(new_password)
                    request.user.save()

                    # Update session to prevent logout
                    from django.contrib.auth import update_session_auth_hash
                    update_session_auth_hash(request, request.user)

                    messages.success(request, 'Password changed successfully!')
                    return redirect('account_settings')
                except Exception as e:
                    messages.error(request, f'Error changing password: {str(e)}')
                    return redirect('account_settings')

        # GET request - display current profile data
        context = {
            'profile': profile,
            'user': request.user,
        }
        return render(request, 'users/account_settings.html', context)

    except Exception as e:
        messages.error(request, f'An error occurred: {str(e)}')
        return redirect('account_settings')

def landing_page(request):
    return render(request, 'users/landingpage.html')

def about(request):
    return render(request, 'users/about.html')


def user_login(request):
    if request.method == "POST":
        try:
            username_or_email = request.POST.get('username_or_email')
            password = request.POST.get('password')
            user = None
            # Try to get user by username
            try:
                user = User.objects.get(username=username_or_email)
            except User.DoesNotExist:
                # Try to get user by email
                try:
                    user_obj = User.objects.get(email=username_or_email)
                    user = user_obj
                except User.DoesNotExist:
                    user = None
            if user is not None:
                user = authenticate(request, username=user.username, password=password)
            if user is not None:
                # Check if user is staff or superuser
                if user.is_staff or user.is_superuser:
                    return redirect('/admin/')
                # Generate OTP and send email
                otp_code = EmailOTP.generate_otp()
                EmailOTP.objects.create(user=user, otp_code=otp_code)
                send_mail(
                    'Your Login OTP',
                    f'Your OTP code is {otp_code}\nThis OTP is valid for 10 minutes.\nIf you did not request this, please ignore this email.',
                    'no-reply@cancermamo.com',
                    [user.email],
                    fail_silently=False,
                )
                request.session['otp_user_id'] = user.id
                return redirect('verify_otp')
            else:
                return render(request, 'users/login.html', {'error': 'Invalid credentials'})
        except Exception as e:
            import traceback
            traceback.print_exc()
            return render(request, 'users/login.html', {'error': f'An error occurred: {str(e)}'})
    return render(request, 'users/login.html')

@login_required
def dashboard(request):
    """Dashboard view showing user's prediction statistics."""
    # Get user's reports and predictions
    user_reports = MedicalReport.objects.filter(user=request.user)
    user_predictions = Prediction.objects.filter(report__user=request.user)
    
    # Calculate statistics
    total_scans = user_reports.count()
    high_risk_count = user_predictions.filter(result='high').count()
    medium_risk_count = user_predictions.filter(result='medium').count()
    low_risk_count = user_predictions.filter(result='low').count()
    
    context = {
        'total_scans': total_scans,
        'high_risk_count': high_risk_count,
        'medium_risk_count': medium_risk_count,
        'low_risk_count': low_risk_count,
        'recent_reports': user_reports.order_by('-uploaded_at')[:5],
        # Recent predictions for the logged-in user
        'recent_predictions': user_predictions.select_related('report').order_by('-created_at')[:8],
        # For user chart: malignant vs non-malignant
        'user_malignant_count': user_predictions.filter(result='high').count(),
        'user_non_malignant_count': user_predictions.exclude(result='high').count(),
    }
    return render(request, 'users/dashboard.html', context)

def user_logout(request):
    logout(request)
    return redirect('home')

def user_register(request):
    if request.method == "POST":
        first_name = request.POST.get('first_name')
        last_name = request.POST.get('last_name')
        username = request.POST.get('username')
        email = request.POST.get('email')
        password = request.POST.get('password')

        # Check if username already exists
        if User.objects.filter(username=username).exists():
            return render(request, 'users/register.html', {'error': 'Username already exists'})

        # Check if email already exists
        if User.objects.filter(email=email).exists():
            return render(request, 'users/register.html', {'error': 'Email already exists'})

        try:
            # Create inactive user (not active until email is verified)
            user = User.objects.create_user(
                username=username, 
                password=password, 
                email=email,
                is_active=False  # User cannot login until email is verified
            )
            
            # Create profile
            Profile.objects.create(
                user=user,
                first_name=first_name,
                last_name=last_name,
                username=username
            )

            # Generate verification token
            token = EmailVerification.generate_token()
            expires_at = timezone.now() + timezone.timedelta(hours=24)  # Token valid for 24 hours
            
            EmailVerification.objects.create(
                user=user,
                token=token,
                expires_at=expires_at,
                is_verified=False
            )

            # Send verification email
            verification_link = request.build_absolute_uri(reverse('verify_email', args=[token]))
            email_subject = 'Verify Your CancerMamo Account'
            email_message = f"""
Dear {first_name},

Thank you for registering with CancerMamo. Please verify your email address to activate your account.

Click the link below to verify your email (valid for 24 hours):
{verification_link}

If you did not create this account, please ignore this email.

Best regards,
CancerMamo Team
            """
            
            send_mail(
                email_subject,
                email_message,
                'noreply@cancermamo.com',
                [email],
                fail_silently=False,
            )
            
            # Show success message and redirect to confirmation page
            messages.success(request, 'Registration successful! Please check your email to verify your account.')
            return redirect('email_verification_pending')
            
        except Exception as e:
            messages.error(request, f'Registration error: {str(e)}')
            return render(request, 'users/register.html')
    
    return render(request, 'users/register.html')

def verify_otp(request):
    user_id = request.session.get('otp_user_id')
    registration_email = request.session.get('registration_email')
    registration_password = request.session.get('registration_password')
    registration_username = request.session.get('registration_username')
    registration_first_name = request.session.get('registration_first_name')
    registration_last_name = request.session.get('registration_last_name')
    registration_otp = request.session.get('registration_otp')
    user = None
    if user_id:
        user = User.objects.get(id=user_id)
    if request.method == "POST":
        otp_input = request.POST.get('otp')
        if user:
            # OTP verification for login
            try:
                otp_record = EmailOTP.objects.filter(user=user, otp_code=otp_input, is_verified=False).latest('created_at')
                if otp_record.is_expired():
                    messages.error(request, 'OTP expired. Please request a new one.')
                    return redirect('login')
                otp_record.is_verified = True
                otp_record.save()

                # Clean up old OTPs for this user
                EmailOTP.objects.filter(
                    user=user,
                    is_verified=False
                ).exclude(id=otp_record.id).delete()

                login(request, user)
                # Send login confirmation email
                send_mail(
                    'Login Successful',
                    'You have successfully logged in to CancerMamo.',
                    'no-reply@cancermamo.com',
                    [user.email],
                    fail_silently=True,
                )
                return redirect('dashboard')
            except EmailOTP.DoesNotExist:
                messages.error(request, 'Invalid OTP. Please try again.')
        elif registration_email and registration_password and registration_otp:
            # OTP verification for registration
            # Check expiration for registration OTP (10 minutes)
            otp_created_time = request.session.get('registration_otp_created_at')
            if otp_created_time:
                from datetime import datetime
                otp_created_time_dt = datetime.fromisoformat(otp_created_time)
                otp_age = timezone.now() - otp_created_time_dt
                if otp_age.total_seconds() > 600:
                    messages.error(request, 'OTP expired. Please request a new one.')
                    return redirect('register')
            if otp_input == registration_otp:
                # Create user after successful OTP verification
                user = User.objects.create_user(username=registration_username, password=registration_password, email=registration_email)

                # Create and populate Profile
                Profile.objects.create(
                    user=user,
                    first_name=registration_first_name,
                    last_name=registration_last_name,
                    username=registration_username
                )

                # Mark OTP as verified in DB
                EmailOTP.objects.create(user=user, otp_code=otp_input, is_verified=True)

                # Clean up any old OTPs for this user
                EmailOTP.objects.filter(
                    user=user,
                    is_verified=False
                ).delete()

                # Clear registration session data
                if 'registration_first_name' in request.session:
                    del request.session['registration_first_name']
                if 'registration_last_name' in request.session:
                    del request.session['registration_last_name']
                if 'registration_username' in request.session:
                    del request.session['registration_username']
                if 'registration_email' in request.session:
                    del request.session['registration_email']
                if 'registration_password' in request.session:
                    del request.session['registration_password']
                if 'registration_otp' in request.session:
                    del request.session['registration_otp']
                if 'registration_otp_created_at' in request.session:
                    del request.session['registration_otp_created_at']
                
                # Send registration confirmation email
                send_mail(
                    'Good News: Registration Successful',
                    f'Dear {registration_first_name}, You have successfully registered at CancerMamo. Please log in to get started.',
                    'no-reply@cancermamo.com',
                    [registration_email],
                    fail_silently=True,
                )
                
                # Show success message and redirect to login
                messages.success(request, f'Registration successful! Welcome {registration_first_name}. Please log in with your credentials.')
                return redirect('login')
            else:
                messages.error(request, 'Invalid OTP. Please try again.')
        else:
            messages.error(request, 'Session expired or invalid. Please try again.')
            return redirect('register')
    return render(request, 'users/verify_otp.html')

def email_verification_pending(request):
    """Show page informing user to verify their email"""
    return render(request, 'users/email_verification_pending.html')

def verify_email(request, token):
    """Verify email with token from link"""
    try:
        email_verification = EmailVerification.objects.get(token=token)
        
        # Check if token is expired
        if email_verification.is_expired():
            messages.error(request, 'Verification link has expired. Please register again.')
            return redirect('register')
        
        # Check if already verified
        if email_verification.is_verified:
            messages.info(request, 'This account has already been verified. Please log in.')
            return redirect('login')
        
        # Mark as verified and activate user
        user = email_verification.user
        user.is_active = True
        user.save()
        
        email_verification.is_verified = True
        email_verification.save()
        
        # Send confirmation email
        send_mail(
            'Welcome to CancerMamo - Account Verified',
            f"""
Dear {user.first_name or user.username},

Your email has been successfully verified! Your account is now active.

You can now log in to CancerMamo with your credentials.

Log in here: {request.build_absolute_uri(reverse('login'))}

Best regards,
CancerMamo Team
            """,
            'noreply@cancermamo.com',
            [user.email],
            fail_silently=True,
        )
        
        messages.success(request, 'Email verified successfully! Your account is now active. Please log in.')
        return redirect('login')
    
    except EmailVerification.DoesNotExist:
        messages.error(request, 'Invalid verification link.')
        return redirect('register')
    except Exception as e:
        messages.error(request, f'Verification error: {str(e)}')
        return redirect('register')

def about(request):
    return render(request, 'users/about.html')


#Admin user management view

@staff_member_required
def admin_user_management(request):
    from django.core.paginator import Paginator
    
    start_date_str = request.GET.get('start_date')
    end_date_str = request.GET.get('end_date')
    username_search = request.GET.get('username_search', '').strip()
    start_date = None
    end_date = None

    # Validate and parse dates
    try:
        if start_date_str:
            start_date = parse_date(start_date_str)
        if end_date_str:
            end_date = parse_date(end_date_str)
    except Exception:
        messages.error(request, 'Invalid date format provided.')
        start_date = None
        end_date = None

    # Filter UserLoginRecord by date range
    login_records = UserLoginRecord.objects.all()
    if start_date:
        login_records = login_records.filter(login_time__date__gte=start_date)
    if end_date:
        login_records = login_records.filter(login_time__date__lte=end_date)

    # Calculate statistics
    total_logins = login_records.count()
    user_login_counts = login_records.values('user__id', 'user__username', 'user__email').annotate(login_count=Count('id')).order_by('-login_count')
    user_count = user_login_counts.count()
    average_logins = total_logins / user_count if user_count > 0 else 0

    # Get prediction statistics for charts
    from core.models import Prediction
    prediction_stats = Prediction.objects.all()

    # Recent reports and predictions for admin view - apply filters
    recent_reports = MedicalReport.objects.all()
    if start_date:
        recent_reports = recent_reports.filter(uploaded_at__date__gte=start_date)
    if end_date:
        recent_reports = recent_reports.filter(uploaded_at__date__lte=end_date)
    if username_search:
        recent_reports = recent_reports.filter(user__username__icontains=username_search)
    recent_reports = recent_reports.order_by('-uploaded_at')

    recent_predictions = Prediction.objects.select_related('report', 'report__user').all()
    if start_date:
        recent_predictions = recent_predictions.filter(created_at__date__gte=start_date)
    if end_date:
        recent_predictions = recent_predictions.filter(created_at__date__lte=end_date)
    if username_search:
        recent_predictions = recent_predictions.filter(report__user__username__icontains=username_search)
    recent_predictions = recent_predictions.order_by('-created_at')

    # Pagination for reports and predictions
    page_num = request.GET.get('page', 1)
    page_pred_num = request.GET.get('page_pred', 1)
    
    reports_paginator = Paginator(recent_reports, 20)
    page_obj = reports_paginator.get_page(page_num)
    
    predictions_paginator = Paginator(recent_predictions, 20)
    pred_page_obj = predictions_paginator.get_page(page_pred_num)

    # Count predictions by result
    malignant_count = prediction_stats.filter(result='high').count()
    benign_count = prediction_stats.filter(result='medium').count()
    normal_count = prediction_stats.filter(result='low').count()
    total_predictions = prediction_stats.count()

    # Handle user deletion
    if request.method == 'POST':
        user_id_to_delete = request.POST.get('delete_user_id')
        if user_id_to_delete:
            try:
                user_to_delete = User.objects.get(id=user_id_to_delete)
                if user_to_delete.is_staff:
                    messages.error(request, 'Cannot delete staff users.')
                else:
                    user_to_delete.delete()
                    messages.success(request, f'User {user_to_delete.username} has been deleted successfully.')
                return HttpResponseRedirect(reverse('admin_user_management'))
            except User.DoesNotExist:
                messages.error(request, 'User not found.')
            except Exception as e:
                messages.error(request, f'Error deleting user: {str(e)}')

    context = {
        'user_login_counts': user_login_counts,
        'start_date': start_date_str,
        'end_date': end_date_str,
        'username_search': username_search,
        'user_count': user_count,
        'total_logins': total_logins,
        'average_logins': round(average_logins, 2),
        'malignant_count': malignant_count,
        'benign_count': benign_count,
        'normal_count': normal_count,
        'total_predictions': total_predictions,
        'page_obj': page_obj,
        'pred_page_obj': pred_page_obj,
    }
    return render(request, 'users/admin_user_management.html', context)
# Contact form view
def contact_view(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        email = request.POST.get('email')
        message = request.POST.get('message')

        # Validate required fields
        if not name or not email or not message:
            messages.error(request, 'All fields are required.')
            return redirect('')

        # Validate email format
        import re
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if not re.match(email_pattern, email):
            messages.error(request, 'Please enter a valid email address.')
            return redirect('')

        try:
            # Send email to admin
            admin_email = 'abdimujib385@gmail.com'  # Your email
            subject = f'New Contact Form Message from {name}'
            email_message = f"""
New message from CancerMamo contact form:

Name: {name}
Email: {email}

Message:
{message}

---
This message was sent from the CancerMamo website contact form.
            """

            send_mail(
                subject,
                email_message,
                'no-reply@cancermamo.com',
                [admin_email],
                fail_silently=False,
            )

            # Send confirmation email to user
            user_subject = 'Thank you for contacting CancerMamo'
            user_message = f"""
Hi {name},

Thank you for reaching out to CancerMamo! We have received your message and will get back to you within 24-48 hours.

Your message:
{message}

Best regards,
The CancerMamo Team
            """

            send_mail(
                user_subject,
                user_message,
                'no-reply@cancermamo.com',
                [email],
                fail_silently=True,
            )

            messages.success(request, 'Thank you for your message! We will get back to you soon.')
            return redirect('home')

        except Exception as e:
            messages.error(request, f'Error sending message: {str(e)}')
            return redirect('')

    return redirect('')

# Custom password reset views
class CustomPasswordResetView(PasswordResetView):
    template_name = 'users/password_reset.html'
    email_template_name = 'users/password_reset_email.html'
    success_url = '/login/password_reset_done/'
    

class CustomPasswordResetConfirmView(PasswordResetConfirmView):
    template_name = 'users/password_reset_confirm.html'
    success_url = '/password_reset/complete/'

class CustomPasswordResetDoneView(PasswordResetDoneView):
    template_name = 'users/password_reset_done.html'

class CustomPasswordResetCompleteView(PasswordResetCompleteView):
    template_name = 'users/password_reset_complete.html'

from django import template
register = template.Library()
@register.filter
def sum_field(queryset, field_name):
    """Sum a specific field from a queryset of dictionaries"""
    return sum(int(item[field_name]) for item in queryset if field_name in item)

@staff_member_required
def download_report_pdf(request, report_id):
    """Download individual medical report as PDF"""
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


@staff_member_required
def export_reports_csv(request):
    """Export medical reports as CSV"""
    import csv
    
    # Get all reports or filtered reports
    reports = MedicalReport.objects.all().order_by('-uploaded_at')
    
    # Apply filters if provided
    start_date_str = request.GET.get('start_date')
    end_date_str = request.GET.get('end_date')
    username_search = request.GET.get('username_search', '').strip()
    
    if start_date_str:
        try:
            start_date = parse_date(start_date_str)
            reports = reports.filter(uploaded_at__date__gte=start_date)
        except:
            pass
    
    if end_date_str:
        try:
            end_date = parse_date(end_date_str)
            reports = reports.filter(uploaded_at__date__lte=end_date)
        except:
            pass
    
    if username_search:
        reports = reports.filter(user__username__icontains=username_search)
    
    # Create CSV response
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="medical_reports.csv"'
    
    writer = csv.writer(response)
    writer.writerow(['Report ID', 'User', 'Report Name', 'Type', 'Uploaded At', 'Patient ID', 'Notes'])
    
    for report in reports:
        writer.writerow([
            report.id,
            report.user.username,
            report.report_name or '',
            report.get_report_type_display(),
            report.uploaded_at.strftime('%Y-%m-%d %H:%M:%S'),
            report.patient_id or '',
            report.notes or ''
        ])
    
    return response


@staff_member_required
def export_predictions_csv(request):
    """Export predictions as CSV"""
    import csv
    
    # Get all predictions or filtered predictions
    predictions = Prediction.objects.select_related('report', 'report__user').order_by('-created_at')
    
    # Apply filters if provided
    start_date_str = request.GET.get('start_date')
    end_date_str = request.GET.get('end_date')
    username_search = request.GET.get('username_search', '').strip()
    
    if start_date_str:
        try:
            start_date = parse_date(start_date_str)
            predictions = predictions.filter(created_at__date__gte=start_date)
        except:
            pass
    
    if end_date_str:
        try:
            end_date = parse_date(end_date_str)
            predictions = predictions.filter(created_at__date__lte=end_date)
        except:
            pass
    
    if username_search:
        predictions = predictions.filter(report__user__username__icontains=username_search)
    
    # Create CSV response
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="predictions.csv"'
    
    writer = csv.writer(response)
    writer.writerow(['Prediction ID', 'Report ID', 'User', 'Result', 'Confidence %', 'Created At', 'Findings'])
    
    for prediction in predictions:
        # Sanitize findings to remove newlines for CSV
        findings = prediction.findings.replace('\n', ' ').replace('\r', ' ') if prediction.findings else ''
        writer.writerow([
            prediction.id,
            prediction.report.id,
            prediction.report.user.username,
            prediction.result,
            prediction.confidence or 0,
            prediction.created_at.strftime('%Y-%m-%d %H:%M:%S'),
            findings
        ])
    
    return response