"""Celery application entry point. `celery -A config worker -l info -Q classification --concurrency=8`"""
from __future__ import annotations

import os

from celery import Celery

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

app = Celery("shopify_classifier")
app.config_from_object("django.conf:settings", namespace="CELERY")
app.autodiscover_tasks()

# acks_late + a modest prefetch multiplier: a worker that dies mid-task
# returns the task, unacked, to Redis for redelivery instead of losing it --
# this is what makes chunk-level resume in tasks.py actually safe.
app.conf.task_acks_late = True
app.conf.worker_prefetch_multiplier = 1
app.conf.task_default_queue = "classification"
app.conf.task_routes = {
    "taxonomy.dispatch_batch": {"queue": "orchestration"},
    "taxonomy.resume_batch": {"queue": "orchestration"},
    "taxonomy.classify_chunk": {"queue": "classification"},
    "taxonomy.classify_one_product": {"queue": "classification"},
}
