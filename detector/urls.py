from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('video_feed', views.video_feed, name='video_feed'),
    path('detections_list', views.detections_list, name='detections_list'),
    path('detection_image/<str:filename>', views.detection_image, name='detection_image'),
    path('detect', views.detect_api, name='detect_api'),
]
