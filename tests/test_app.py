import io
import pytest
from app import create_app


@pytest.fixture
def client():
    app = create_app(testing=True)
    with app.test_client() as c:
        yield c


def test_index_returns_200(client):
    response = client.get("/")
    assert response.status_code == 200


def test_upload_rejects_no_file(client):
    response = client.post("/upload", data={}, content_type="multipart/form-data")
    assert response.status_code == 400


def test_upload_rejects_wrong_extension(client):
    data = {"video": (io.BytesIO(b"fake"), "test.txt")}
    response = client.post("/upload", data=data, content_type="multipart/form-data")
    assert response.status_code == 400


def test_upload_valid_mp4_redirects(client):
    import io
    data = {"video": (io.BytesIO(b"fake video content"), "fire_clip.mp4")}
    response = client.post("/upload", data=data, content_type="multipart/form-data")
    assert response.status_code == 302
    assert "/stream/" in response.headers["Location"]
