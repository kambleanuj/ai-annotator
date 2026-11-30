"""Small shared helpers for route handlers."""

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.models import Image, Label, Project


def get_project_or_404(db: Session, project_id: int) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Project not found.")
    return project


def get_label_or_404(db: Session, label_id: int) -> Label:
    label = db.get(Label, label_id)
    if label is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Label not found.")
    return label


def get_image_or_404(db: Session, image_id: int) -> Image:
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found.")
    return image
