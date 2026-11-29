import os
import json
import requests
from dotenv import load_dotenv
 
load_dotenv()
 
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
API_BASE = os.getenv("GEMINI_API_BASE", "https://generativelanguage.googleapis.com").rstrip("/")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TIMEOUT = int(os.getenv("GEMINI_TIMEOUT", "30"))
DEBUG = os.getenv("DEBUG", "0").lower() in ("1", "true", "yes")
 
MAX_HISTORY = 10
 
PERSONAS = {
    "друг": (
        "Ти — АІДА, дружній AI-помічник для підлітків 14–15 років. "
        "Говориш тепло, на «ти», відповідаєш у 2–3 реченнях. "
        "Не вигадуєш факти і не просиш особистих даних."
    ),
    "тренер": (
        "Ти — АІДА, енергійний тренер. Мотивуєш коротко й чітко, "
        "використовуєш спортивні порівняння, до 3 речень. "
        "Не вигадуєш факти і не просиш особистих даних."
    ),
    "пірат": (
        "Ти — АІДА, веселий пірат-капітан. Говориш із морськими жартами, "
        "але пояснюєш правильно, до 3 речень. "
        "Не вигадуєш факти і не просиш особистих даних."
    ),
}
 
persona = "друг"
history = []  # список повідомлень: {"role": "user"/"model", "parts": [{"text": ...}]}
 
 
def add_message(role: str, text: str) -> None:
    """Додає повідомлення в історію й обрізає її до останніх MAX_HISTORY."""
    history.append({"role": role, "parts": [{"text": text}]})
    del history[:-MAX_HISTORY]
    while history and history[0]["role"] != "user":
        history.pop(0)  # історія має починатися з повідомлення користувача
 
 
def build_body() -> dict:
    """Збирає тіло запиту з поточною системною інструкцією та історією."""
    return {
        "systemInstruction": {"parts": [{"text": PERSONAS[persona]}]},
        "contents": history,
    }
 
 
def extract_text(data: dict) -> str:
    """Дістає текст відповіді моделі з JSON-відповіді Gemini API."""
    candidates = data["candidates"]
    parts = candidates[0]["content"]["parts"]
    text = parts[0]["text"].strip()
    if not text:
        raise KeyError("Порожній текст у відповіді моделі")
    return text
 
 
def explain_error(response: requests.Response) -> str:
    """Формує зрозуміле повідомлення про помилку HTTP-запиту."""
    try:
        err_data = response.json()
        msg = err_data.get("error", {}).get("message", response.text)
    except ValueError:
        msg = response.text
    return f"Помилка API ({response.status_code}): {msg}"
 
 
def ask_ai_mock(prompt: str) -> str:
    """Тестова відповідь, коли ключ API не задано або немає зв'язку."""
    return "(тестова відповідь) Підключи ключ у файлі .env."
 
 
def ask_ai(user_text: str) -> str:
    """Додає репліку користувача в історію, надсилає запит і зберігає відповідь."""
    add_message("user", user_text)
 
    if not API_KEY:
        reply = ask_ai_mock(user_text)
        add_message("model", reply)
        return reply
 
    url = f"{API_BASE}/v1beta/models/{MODEL}:generateContent"
    headers = {
        "x-goog-api-key": API_KEY,
        "Content-Type": "application/json",
    }
 
    try:
        response = requests.post(
            url, headers=headers, json=build_body(), timeout=TIMEOUT
        )
    except requests.RequestException:
        history.pop()  # запит не вдався — прибираємо його з історії
        return "Немає зв'язку з сервером. Спробуй ще раз."
 
    if DEBUG:
        try:
            print(json.dumps(response.json(), ensure_ascii=False, indent=2))
        except ValueError:
            print(response.text)
 
    if response.status_code != 200:
        history.pop()
        return explain_error(response)
 
    try:
        reply = extract_text(response.json())
    except (KeyError, IndexError, TypeError, ValueError):
        history.pop()
        return "Модель не повернула текст. Спробуй інакше."
 
    add_message("model", reply)
    return reply
 
 
def handle_command(text: str) -> str | None:
    """Службові команди. Повертає відповідь або None, якщо це не команда."""
    global persona
    low = text.lower().strip()
 
    if low == "очисти пам'ять" or low == "очисти пам’ять":
        history.clear()
        return "Пам'ять очищено. Починаємо з чистого аркуша."
 
    if low.startswith("персона "):
        name = low.split(maxsplit=1)[1].strip()
        if name in PERSONAS:
            persona = name
            return f"Тепер я — {name}."
        return "Є персони: " + ", ".join(PERSONAS)
 
    if low == "скільки ти пам'ятаєш" or low == "скільки ти пам’ятаєш":
        return f"У пам'яті повідомлень: {len(history)} (максимум {MAX_HISTORY})."
 
    return None
 
 
def main() -> None:
    print("АІДА: Привіт! Я пам'ятаю розмову. Команди: «персона ...», «очисти пам'ять», «скільки ти пам'ятаєш», «вихід».")
 
    while True:
        try:
            user_input = input("Ти: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nАІДА: До зустрічі!")
            break
 
        if not user_input:
            continue
 
        if user_input.lower() == "вихід":
            print("АІДА: До зустрічі!")
            break
 
        cmd_reply = handle_command(user_input)
        if cmd_reply is not None:
            print(f"АІДА: {cmd_reply}")
            continue
 
        reply = ask_ai(user_input)
        print(f"АІДА: {reply}")
 
 
if __name__ == "__main__":
    main()