import io
from PIL import Image
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock, AsyncMock
from main import app  # Cambia 'main' si tu archivo principal tiene otro nombre

client = TestClient(app)


def crear_imagen_prueba_bytes() -> bytes:
    """Genera una imagen JPEG válida en memoria para pasar la validación de Pillow."""
    img = Image.new("RGB", (100, 100), color="blue")
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    return buffer.getvalue()


def test_cp03_analizar_imagen_unitario():
    mock_groq_instance = MagicMock()
    mock_groq_instance.chat.completions.create.return_value = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(
                    content='{"status": "exito", "confiabilidad_porcentaje": 94.5, "material": "Botella", "tamano": "mediano"}'
                )
            )
        ]
    )

    mock_http_response = MagicMock(status_code=200, text="OK")
    mock_async_client = AsyncMock()
    mock_async_client.__aenter__.return_value.post = AsyncMock(return_value=mock_http_response)

    with patch("main.GROQ_API_KEY", "fake_key", create=True), \
         patch("os.getenv", side_effect=lambda k, d=None: "fake_key" if k == "GROQ_API_KEY" else "http://localhost:8080/"), \
         patch("main.Groq", return_value=mock_groq_instance), \
         patch("main.subir_cloudinary", return_value="https://res.cloudinary.com/winbin/image/upload/prueba.jpg"), \
         patch("httpx.AsyncClient", return_value=mock_async_client):

        imagen_bytes = crear_imagen_prueba_bytes()
        response = client.post(
            "/api/ia-analisis",
            data={"id_session": "550e8400-e29b-41d4-a716-446655440000"},
            files={"file": ("botella_test.jpg", imagen_bytes, "image/jpeg")},
            headers={"Authorization": "Bearer token_jwt_simulado"},
        )

    assert response.status_code == 200
    datos = response.json()
    assert datos["status"] == "exito"
    assert datos["objeto_detectado"] == "Botella"
    assert datos["acertacion_confianza"] > 60
    assert datos["id_categoria_puntaje"] == 2  # 

    print(f"\nCP-03 OK | Status: {response.status_code} | JSON: {datos}")