"""
URL configuration for detection project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import include, path
from django.conf import settings
from django.conf.urls.static import static
from core import views as core_views


urlpatterns = [
    # Custom admin download endpoints need to come before the admin site's catch-all
    path('admin/download/report/<int:report_id>/pdf/', core_views.download_report_pdf, name='download_pdf'),
    path('admin/download/prediction/<int:prediction_id>/pdf/', core_views.download_prediction_pdf_admin, name='admin_download_prediction_pdf'),
    path('admin/', admin.site.urls),
    path('', include('users.urls')),
]
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
