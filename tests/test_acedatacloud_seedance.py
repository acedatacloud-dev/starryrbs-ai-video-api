"""Exercise the adapter through the public factory with a local HTTP fixture."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import pytest
import requests

from video_generation.base import (
    ImageToVideoRequest,
    SubjectReferenceRequest,
    TaskStatus,
    TextToVideoRequest,
    VideoProvider,
)
from video_generation.factory import VideoGeneratorFactory


@pytest.fixture
def api():
    requests_seen = []
    replies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests_seen.append((self.path, payload, self.headers.get("Authorization")))
            status, response = replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = VideoGeneratorFactory.create_generator(
            VideoProvider.ACEDATACLOUD_SEEDANCE, "fixture-only"
        )
        client.base_url = f"http://127.0.0.1:{server.server_port}/seedance"
        try:
            yield client, requests_seen, replies
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    ("method", "request_data", "expected_role"),
    [
        ("text_to_video", TextToVideoRequest(prompt="Paper boat", seed=0), None),
        ("image_to_video", ImageToVideoRequest("https://example.com/frame.png", "Drift"), "first_frame"),
        ("subject_reference", SubjectReferenceRequest("https://example.com/prop.png", "Drift"), "reference_image"),
    ],
)
def test_submission_uses_platform_id_and_image_role(api, method, request_data, expected_role):
    client, seen, replies = api
    replies.append((200, {"task_id": "platform-task", "trace_id": "track-only"}))
    task = getattr(client, method)(request_data)
    assert task.task_id == "platform-task"
    assert task.status == TaskStatus.PENDING
    path, payload, auth = seen[0]
    assert (path, auth) == ("/seedance/videos", "Bearer fixture-only")
    assert payload["model"] == "doubao-seedance-2-0-fast-260128"
    assert payload["async"] is True and payload["ratio"] == "16:9"
    assert payload["resolution"] == "720p" and payload["duration"] == 4
    assert payload["content"][0] == {"type": "text", "text": request_data.prompt}
    if expected_role is None:
        assert len(payload["content"]) == 1 and payload["seed"] == 0
    else:
        assert payload["content"][1]["role"] == expected_role


@pytest.mark.parametrize(
    ("fields", "expected", "url"),
    [
        ({}, TaskStatus.PENDING, None),
        ({"started_at": 2}, TaskStatus.PROCESSING, None),
        (
            {
                "finished_at": 3,
                "response": {
                    "success": True,
                    "data": {"status": "succeeded", "video_url": "https://example.com/video.mp4"},
                },
            },
            TaskStatus.COMPLETED,
            "https://example.com/video.mp4",
        ),
        ({"finished_at": 3, "response": {"success": True, "data": {"status": "succeeded"}}}, TaskStatus.FAILED, None),
        ({"finished_at": 3, "response": {"success": False, "error": {"message": "render failed"}}}, TaskStatus.FAILED, None),
    ],
)
def test_poll_uses_original_id_and_requires_a_deliverable(api, fields, expected, url):
    client, seen, replies = api
    replies.append((200, {"id": "original", "created_at": 1, **fields}))
    task = client.get_task_status("original")
    assert task.task_id == "original" and task.status == expected and task.video_url == url
    assert len(seen) == 1
    assert seen[0][:2] == ("/seedance/tasks", {"id": "original", "action": "retrieve"})
    if expected == TaskStatus.FAILED:
        assert task.error_message
    if fields.get("response", {}).get("success") is False:
        assert task.error_message == "render failed"


def test_http_error_and_different_task_are_reported(api):
    client, seen, replies = api
    replies.extend([(401, {}), (200, {"id": "unrelated"})])
    with pytest.raises(requests.HTTPError):
        client.get_task_status("original")
    with pytest.raises(ValueError, match="different platform task ID"):
        client.get_task_status("original")
    assert all(path == "/seedance/tasks" for path, _, _ in seen)
