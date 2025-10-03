# celery_app/worker.py
from celery_app.tasks import app

if __name__ == "__main__":
    # Start worker via python -m celery -A celery_app.tasks worker --loglevel=info
    app.worker_main()
