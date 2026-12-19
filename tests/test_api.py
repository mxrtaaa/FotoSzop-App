import json
import os

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


def load_gemini_client() -> genai.Client:
    """Ładuje zmienne z pliku .env i zwraca skonfigurowanego klienta Gemini API."""
    load_dotenv()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Brak zmiennej GEMINI_API_KEY. Dodaj ją do pliku .env w repozytorium "
            "(wzorującąc się na .env.example) lub ustaw w środowisku systemowym."
        )

    return genai.Client(api_key=api_key)


def list_available_models(client: genai.Client) -> None:
    """Wypisuje modele dostępne dla aktualnego klucza API."""
    print("Dostępne modele dla tego klucza API:")
    for model in client.models.list():
        print(f" - {model.name}")


def parse_detection(response_text: str) -> dict:
    czysty_tekst = response_text.replace("```json", "").replace("```", "").strip()

    try:
        dane = json.loads(czysty_tekst)
    except json.JSONDecodeError as error:
        raise ValueError("Odpowiedź modelu nie jest poprawnym formatem JSON.") from error

    if isinstance(dane, list):
        if not dane or not isinstance(dane[0], dict):
            raise ValueError("Odpowiedź modelu musi zawierać obiekt detekcji.")
        dane = dane[0]

    if not isinstance(dane, dict):
        raise ValueError("Odpowiedź modelu musi być obiektem JSON.")

    return dane


def test_gemini() -> None:
    client = load_gemini_client()

    model_name = os.environ.get("GEMINI_MODEL", "").strip()
    if not model_name:
        print("Zmienna GEMINI_MODEL jest pusta — sprawdzam połączenie i listę modeli.\n")
        list_available_models(client)
        print("\nWpisz wybraną nazwę modelu do pliku .env jako GEMINI_MODEL=...")
        return

    current_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(current_dir, "malina.jpg")
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Nie znaleziono pliku testowego: {image_path}")

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type="image/jpeg",
    )

    prompt = (
        "Zidentyfikuj główny obiekt na tym zdjęciu. "
        "Zwróć odpowiedź w formacie JSON. "
        'Format musi wyglądać dokładnie tak: {"obiekt": "nazwa", "bounding_box": [ymin, xmin, ymax, xmax]}'
    )

    response = client.models.generate_content(
        model=model_name,
        contents=[prompt, image_part],
    )

    if not response.text:
        raise RuntimeError("API nie zwróciło treści tekstowej (odpowiedź pusta lub zablokowana).")

    print(response.text)
    dane = parse_detection(response.text)

    box = dane.get("bounding_box")
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError(f"Nieprawidłowe pole bounding_box: {box!r}")

    stream = np.fromfile(image_path, dtype=np.uint8)
    img_cv = cv2.imdecode(stream, cv2.IMREAD_COLOR)
    if img_cv is None:
        raise ValueError(f"Nie udało się zdekodować obrazu: {image_path}")

    height, width, _ = img_cv.shape
    ymin = int((box[0] / 1000) * height)
    xmin = int((box[1] / 1000) * width)
    ymax = int((box[2] / 1000) * height)
    xmax = int((box[3] / 1000) * width)

    cv2.rectangle(img_cv, (xmin, ymin), (xmax, ymax), (0, 255, 0), 1)
    cv2.imshow(f"Znaleziono: {dane.get('obiekt')}", img_cv)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        test_gemini()
    except errors.APIError as error:
        print(f"Błąd Gemini API: {error}")