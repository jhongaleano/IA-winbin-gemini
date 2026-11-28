import io
import os
import httpx
from PIL import Image
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from main import app

client = TestClient(app)


def test_cp09_integracion_ia_con_backend_aws():
    login_res = httpx.post(
        "https://winbin-api.duckdns.org/api/auth/login",
        json={"documento": "0000000000", "contrasenna": "clave_prueba"},
        timeout=10.0,
    )
    assert login_res.status_code == 200
    token_real = login_res.json()["token"]

    # 2. Generar imagen JPEG válida en memoria
    img = Image.new("RGB", (120, 120), color="green")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")

    # 3. Simular Groq y Cloudinary para probar la integración real autenticada con Spring Boot
    mock_groq = MagicMock()
    mock_groq.chat.completions.create.return_value = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(
                    content='{"status": "exito", "confiabilidad_porcentaje": 91.0, "material": "Carton", "tamano": "pequeno"}'
                )
            )
        ]
    )

    id_session_prueba = "00000000-0000-0000-0000-000000000000"

    with patch("main.SpringBoot_url", "https://winbin-api.duckdns.org/"), \
         patch("os.getenv", side_effect=lambda k, d=None: "fake_key" if k == "GROQ_API_KEY" else os.environ.get(k, d)), \
         patch("main.Groq", return_value=mock_groq), \
         patch("main.subir_cloudinary", return_value="https://res.cloudinary.com/winbin/image/upload/carton_cp08.jpg"):

        response = client.post(
            "/api/ia-analisis",
            data={"id_session": id_session_prueba},
            files={"file": ("carton_test.jpg", buf.getvalue(), "image/jpeg")},
            headers={"Authorization": f"Bearer {token_real}"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["objeto_detectado"] == "Carton"
    assert data["id_categoria_puntaje"] == 4
    print(f"\nCP-09 OK | Status: {response.status_code} | Integración autenticada: {data}")