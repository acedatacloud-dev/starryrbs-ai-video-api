"""Seedance video generation and task retrieval through Ace Data Cloud."""

from datetime import datetime, timezone
from math import gcd
from typing import Union

import requests

from video_generation.base import (
    BaseVideoGenerator,
    ImageToVideoRequest,
    SubjectReferenceRequest,
    TaskStatus,
    TextToVideoRequest,
    VideoProvider,
    VideoTaskResponse,
    VideoTaskStatus,
)


GenerationRequest = Union[TextToVideoRequest, ImageToVideoRequest, SubjectReferenceRequest]


class AceDataCloudSeedanceGenerator(BaseVideoGenerator):
    """Submit asynchronous renders and query the original platform task ID."""

    base_url = "https://api.acedata.cloud/seedance"
    default_model = "doubao-seedance-2-0-fast-260128"

    def _get_provider(self) -> VideoProvider:
        return VideoProvider.ACEDATACLOUD_SEEDANCE

    def text_to_video(self, request: TextToVideoRequest) -> VideoTaskResponse:
        return self._submit(request, [{"type": "text", "text": request.prompt}])

    def image_to_video(self, request: ImageToVideoRequest) -> VideoTaskResponse:
        return self._submit_with_image(request, request.image_url, "first_frame")

    def subject_reference(self, request: SubjectReferenceRequest) -> VideoTaskResponse:
        return self._submit_with_image(request, request.reference_url, "reference_image")

    def _submit_with_image(self, request: Union[ImageToVideoRequest, SubjectReferenceRequest], url: str, role: str) -> VideoTaskResponse:
        image = {"type": "image_url", "role": role, "image_url": {"url": url}}
        content = [{"type": "text", "text": request.prompt}] if request.prompt else []
        return self._submit(request, [*content, image])

    def _submit(self, request: GenerationRequest, content: list[dict]) -> VideoTaskResponse:
        ratio = request.aspect_ratio
        if ratio is None:
            if request.width <= 0 or request.height <= 0:
                raise ValueError("Seedance width and height must both be positive")
            divisor = gcd(request.width, request.height)
            ratio = f"{request.width // divisor}:{request.height // divisor}"

        payload = {
            "model": self.model or self.default_model,
            "content": content,
            "resolution": request.resolution or "720p",
            "ratio": ratio,
            "duration": request.duration,
            "async": True,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        result = self._post("videos", payload)
        task_id = result.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Seedance response did not include a platform task ID")
        return VideoTaskResponse(
            task_id=task_id,
            provider=self.provider,
            status=TaskStatus.PENDING,
            create_time=datetime.now(timezone.utc),
        )

    def get_task_status(self, task_id: str) -> VideoTaskStatus:
        task = self._post("tasks", {"id": task_id, "action": "retrieve"})
        if task.get("id", task_id) != task_id:
            raise ValueError("Seedance returned a different platform task ID")

        response = task.get("response") or {}
        result = response.get("data") or {}
        finished_at = task.get("finished_at")
        started_at = task.get("started_at")
        video_url = result.get("video_url")
        provider_status = result.get("status")
        error_message = None

        if finished_at in (None, ""):
            status = TaskStatus.PROCESSING if started_at else TaskStatus.PENDING
        elif response.get("success") is True and provider_status == "succeeded" and isinstance(video_url, str) and video_url:
            status = TaskStatus.COMPLETED
        else:
            status = TaskStatus.FAILED
            error = response.get("error") or result.get("error")
            error_message = self._error_message(
                error,
                "Seedance task finished without a usable video URL",
            )

        now = datetime.now(timezone.utc)
        created_at = task.get("created_at")
        updated_at = finished_at or started_at
        return VideoTaskStatus(
            task_id=task_id,
            provider=self.provider,
            status=status,
            progress=1.0 if status == TaskStatus.COMPLETED else 0.0,
            create_time=datetime.fromtimestamp(created_at, timezone.utc) if created_at is not None else now,
            update_time=datetime.fromtimestamp(updated_at, timezone.utc) if updated_at is not None else now,
            video_url=video_url if status == TaskStatus.COMPLETED else None,
            error_message=error_message,
        )

    @staticmethod
    def _error_message(error, default: str) -> str:
        if isinstance(error, dict):
            return error.get("message") or error.get("code") or default
        return error if isinstance(error, str) and error else default

    def _post(self, endpoint: str, payload: dict) -> dict:
        response = requests.post(
            f"{self.base_url}/{endpoint}",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"},
            timeout=(10, 30),
        )
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError("Unexpected Seedance response format")
        if result.get("success") is False:
            message = self._error_message(result.get("error"), "Seedance request failed")
            raise RuntimeError(message)
        return result
