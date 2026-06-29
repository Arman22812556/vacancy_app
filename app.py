import json
import re
import sqlite3
import os
from flask import Flask, render_template, request, jsonify, g
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = Flask(__name__)
DB_PATH = os.path.join(os.path.dirname(__file__), "vacancies.db")
JSONL_PATH = os.environ.get("JSONL_PATH", r"C:\Users\Arman\Desktop\vacancy_app1\hh_raw_vacancies.jsonl")

PROFESSIONS = {
    "backend_python": {
        "label": "Backend (Python)",
        "keywords": ["python", "django", "flask", "fastapi", "питон"],
    },
    "backend_java": {
        "label": "Backend (Java)",
        "keywords": ["java", "spring", "kotlin"],
    },
    "backend_go": {
        "label": "Backend (Go)",
        "keywords": [" go ", "golang", "голанг"],
    },
    "frontend": {
        "label": "Frontend (React/Vue)",
        "keywords": ["frontend", "front-end", "фронтенд", "react", "vue", "angular"],
    },
    "fullstack": {
        "label": "Fullstack",
        "keywords": ["fullstack", "full-stack", "фулстек", "full stack"],
    },
}

ALL_KEYWORDS = [kw for p in PROFESSIONS.values() for kw in p["keywords"]]


def get_db():
    """
    Возвращает соединение с базой данных для текущего запроса.
    Если соединение ещё не открыто — открывает его и сохраняет в объекте g.
    row_factory позволяет обращаться к полям по имени: row["name"].
    """
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exc=None):
    """
    Закрывает соединение с базой данных после завершения каждого запроса.
    Вызывается автоматически Flask-ом через декоратор teardown_appcontext.
    """
    db = g.pop("db", None)
    if db:
        db.close()


def init_db():
    """
    Инициализирует базу данных при первом запуске приложения.
    Создаёт таблицы vacancies и skills если они не существуют.
    Если данные уже загружены — пропускает загрузку.
    Читает вакансии из JSONL-файла построчно, определяет профессию,
    извлекает навыки и зарплату, затем сохраняет всё в базу данных.
    """
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS vacancies (
            id TEXT PRIMARY KEY,
            name TEXT,
            employer TEXT,
            url TEXT,
            description TEXT,
            text_clean TEXT,
            profession TEXT,
            salary_from INTEGER,
            salary_to INTEGER,
            salary_currency TEXT
        );
        CREATE TABLE IF NOT EXISTS skills (
            vacancy_id TEXT,
            skill TEXT
        );
    """)
    if db.execute("SELECT COUNT(*) FROM vacancies").fetchone()[0] > 0:
        db.close()
        return

    print("Загрузка вакансий в БД...")
    rows, skill_rows = [], []
    with open(JSONL_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                v = json.loads(line)
            except Exception:
                continue
            name_lower = " " + v.get("name", "").lower() + " "
            prof = _detect_profession(name_lower)
            if not prof:
                continue
            desc_html = v.get("description", "")
            text = html_to_text(desc_html)
            skills = extract_skills(text)
            sal_from, sal_to, currency = extract_salary(text)
            rows.append((
                v["id"], v.get("name", ""), v.get("employer", ""),
                v.get("url", ""), desc_html, text, prof,
                sal_from, sal_to, currency,
            ))
            for sk in skills:
                skill_rows.append((v["id"], sk))

    db.executemany("INSERT OR IGNORE INTO vacancies VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    db.executemany("INSERT INTO skills VALUES (?,?)", skill_rows)
    db.commit()
    print(f"Загружено {len(rows)} вакансий")
    db.close()


def html_to_text(html: str) -> str:
    """
    Преобразует HTML-строку в чистый текст без тегов.
    Использует BeautifulSoup для парсинга.
    Аргументы:
        html: строка с HTML-разметкой
    Возвращает:
        строку с текстом без HTML-тегов
    """
    return BeautifulSoup(html, "html.parser").get_text(" ", strip=True)


def _detect_profession(name_lower: str) -> str | None:
    """
    Определяет профессию вакансии по ключевым словам в названии.
    Fullstack проверяется первым чтобы избежать ложного попадания
    в backend или frontend при наличии обоих ключевых слов.
    Аргументы:
        name_lower: название вакансии в нижнем регистре с пробелами по краям
    Возвращает:
        ключ профессии из словаря PROFESSIONS или None если не найдено
    """
    for prof_key in ["fullstack", "backend_python", "backend_java", "backend_go", "frontend"]:
        for kw in PROFESSIONS[prof_key]["keywords"]:
            if kw in name_lower:
                return prof_key
    return None


def extract_salary(text: str) -> tuple:
    """
    Извлекает вилку зарплаты из текста вакансии с помощью регулярных выражений.
    Сначала убирает пробелы внутри чисел (150 000 -> 150000).
    Проверяет три шаблона: диапазон от/до, диапазон через тире, одиночная сумма.
    Отсекает неправдоподобные значения (менее 10 000 и более 5 000 000).
    Аргументы:
        text: чистый текст описания вакансии
    Возвращает:
        кортеж (salary_from, salary_to, currency) или (None, None, None)
    """
    text_n = re.sub(r"(\d)\s(\d)", r"\1\2", text)
    patterns = [
        r"от\s*(\d{4,7})\s*(?:до\s*(\d{4,7}))?",
        r"(\d{4,7})\s*[-–—]\s*(\d{4,7})\s*(?:₽|руб)",
        r"(\d{4,7})\s*(?:₽|руб)",
    ]
    for pat in patterns:
        m = re.search(pat, text_n, re.IGNORECASE)
        if m:
            groups = m.groups()
            sal_from = int(groups[0]) if groups[0] else None
            sal_to = int(groups[1]) if len(groups) > 1 and groups[1] else None
            if sal_from and not (10000 <= sal_from <= 5_000_000):
                continue
            return sal_from, sal_to, "RUR"
    return None, None, None


def extract_skills(text: str) -> list[str]:
    """
    Извлекает технические навыки из текста вакансии.
    Сравнивает текст со словарём из 40+ технологий.
    Использует границы слова \\b чтобы избежать частичных совпадений:
    например 'go' не найдётся внутри слова 'golang'.
    Аргументы:
        text: чистый текст описания вакансии
    Возвращает:
        список найденных навыков в нижнем регистре
    """
    SKILL_DICT = [
        "python", "django", "flask", "fastapi", "celery",
        "java", "spring", "hibernate", "maven", "gradle",
        "go", "golang", "gin", "echo",
        "javascript", "typescript", "react", "vue", "angular", "next.js", "nuxt",
        "html", "css", "sass", "webpack", "vite",
        "sql", "postgresql", "mysql", "sqlite", "mongodb", "redis", "elasticsearch",
        "docker", "kubernetes", "ci/cd", "git", "linux", "nginx", "kafka",
        "rest", "graphql", "grpc", "api",
        "aws", "gcp", "azure",
        "pytest", "junit", "jest",
    ]
    text_lower = text.lower()
    return [s for s in SKILL_DICT if re.search(r"\b" + re.escape(s) + r"\b", text_lower)]


def normalize_skill(skill: str) -> str:
    """
    Нормализует название навыка заменяя сокращения на полные названия.
    Аргументы:
        skill: навык в любом регистре
    Возвращает:
        нормализованное название навыка в нижнем регистре
    """
    synonyms = {"js": "javascript", "ts": "typescript", "pg": "postgresql", "k8s": "kubernetes"}
    return synonyms.get(skill.lower(), skill.lower())


@app.route("/")
def index():
    """
    Главная страница приложения.
    Передаёт словарь профессий в шаблон для построения выпадающих списков.
    Возвращает: отрендеренный HTML-шаблон index.html
    """
    return render_template("index.html", professions=PROFESSIONS)


@app.route("/api/overview")
def api_overview():
    """
    Эндпоинт для блока Обзор.
    Возвращает общую статистику: количество вакансий, распределение по профессиям,
    топ работодателей, топ навыков и вилку зарплат по всем вакансиям.
    Возвращает: JSON с полями total, by_profession, top_employers, top_skills, salary_range
    """
    db = get_db()
    total = db.execute("SELECT COUNT(*) FROM vacancies").fetchone()[0]
    by_prof = db.execute(
        "SELECT profession, COUNT(*) as cnt FROM vacancies GROUP BY profession"
    ).fetchall()
    employers = db.execute(
        "SELECT employer, COUNT(*) as cnt FROM vacancies GROUP BY employer ORDER BY cnt DESC LIMIT 10"
    ).fetchall()
    top_skills = db.execute(
        "SELECT skill, COUNT(*) as cnt FROM skills GROUP BY skill ORDER BY cnt DESC LIMIT 15"
    ).fetchall()
    sal = db.execute(
        "SELECT salary_from, salary_to FROM vacancies WHERE salary_from >= 10000"
    ).fetchall()
    sal_from_vals = [r["salary_from"] for r in sal if r["salary_from"]]
    sal_to_vals   = [r["salary_to"]   for r in sal if r["salary_to"]]
    salary_range = {
        "min":         int(min(sal_from_vals))      if sal_from_vals else None,
        "max":         int(max(sal_to_vals))         if sal_to_vals   else None,
        "median_from": int(np.median(sal_from_vals)) if sal_from_vals else None,
        "median_to":   int(np.median(sal_to_vals))   if sal_to_vals   else None,
        "count":       len(sal_from_vals),
    }
    return jsonify({
        "total": total,
        "by_profession": [{"profession": PROFESSIONS[r["profession"]]["label"], "count": r["cnt"]} for r in by_prof],
        "top_employers": [{"employer": r["employer"], "count": r["cnt"]} for r in employers],
        "top_skills":    [{"skill": r["skill"], "count": r["cnt"]} for r in top_skills],
        "salary_range":  salary_range,
    })


@app.route("/api/typical/<profession>")
def api_typical(profession):
    """
    Эндпоинт для блока Типовая вакансия.
    Возвращает одну реальную вакансию из базы для выбранной профессии.
    Аргументы:
        profession: ключ профессии из словаря PROFESSIONS
    Возвращает: JSON с данными вакансии или ошибку 404
    """
    if profession not in PROFESSIONS:
        return jsonify({"error": "unknown profession"}), 404
    db = get_db()
    row = db.execute("SELECT * FROM vacancies WHERE profession=? LIMIT 1", (profession,)).fetchone()
    if not row:
        return jsonify({"error": "no vacancies"}), 404
    skills = db.execute("SELECT skill FROM skills WHERE vacancy_id=?", (row["id"],)).fetchall()
    return jsonify({
        "id": row["id"], "name": row["name"], "employer": row["employer"],
        "url": row["url"], "description": row["text_clean"][:1500],
        "skills": [s["skill"] for s in skills],
        "salary_from": row["salary_from"], "salary_to": row["salary_to"],
        "salary_currency": row["salary_currency"],
    })


@app.route("/api/class/<profession>")
def api_class(profession):
    """
    Эндпоинт для блока Класс вакансий.
    Возвращает обобщённую статистику по профессии: топ навыков с процентами
    встречаемости и вилку зарплат на основе всех вакансий профессии.
    Аргументы:
        profession: ключ профессии из словаря PROFESSIONS
    Возвращает: JSON с полями profession, total_vacancies, required_skills, salary
    """
    if profession not in PROFESSIONS:
        return jsonify({"error": "unknown profession"}), 404
    db = get_db()
    total = db.execute("SELECT COUNT(*) FROM vacancies WHERE profession=?", (profession,)).fetchone()[0]
    skills = db.execute(
        """SELECT s.skill, COUNT(*) as cnt
           FROM skills s JOIN vacancies v ON s.vacancy_id=v.id
           WHERE v.profession=?
           GROUP BY s.skill ORDER BY cnt DESC LIMIT 15""",
        (profession,),
    ).fetchall()
    sal = db.execute(
        "SELECT salary_from, salary_to FROM vacancies WHERE profession=? AND salary_from >= 10000",
        (profession,),
    ).fetchall()
    sal_from_vals = [r["salary_from"] for r in sal if r["salary_from"]]
    sal_to_vals   = [r["salary_to"]   for r in sal if r["salary_to"]]
    salary = {
        "min":         int(min(sal_from_vals))      if sal_from_vals else None,
        "max":         int(max(sal_to_vals))         if sal_to_vals   else None,
        "median_from": int(np.median(sal_from_vals)) if sal_from_vals else None,
        "median_to":   int(np.median(sal_to_vals))   if sal_to_vals   else None,
        "count":       len(sal_from_vals),
    }
    return jsonify({
        "profession": PROFESSIONS[profession]["label"],
        "total_vacancies": total,
        "required_skills": [{"skill": r["skill"], "count": r["cnt"], "pct": round(r["cnt"] / total * 100)} for r in skills],
        "salary": salary,
    })


@app.route("/api/search", methods=["POST"])
def api_search():
    """
    Эндпоинт для поиска вакансий по навыкам с фильтром по зарплате.
    Принимает POST-запрос с JSON телом: skills, salary_from (опционально), salary_to (опционально).
    Сначала фильтрует вакансии по зарплате через SQL-запрос.
    Затем применяет TF-IDF векторизацию и косинусное сходство для ранжирования.
    Возвращает топ-5 наиболее релевантных вакансий с оценкой схожести.
    Возвращает: JSON с массивом results или ошибку 400 если навыки не введены
    """
    data = request.json or {}
    user_skills = data.get("skills", "")
    salary_from = data.get("salary_from")
    salary_to   = data.get("salary_to")

    if not user_skills.strip():
        return jsonify({"error": "Введите навыки"}), 400

    db = get_db()

    query = "SELECT id, name, employer, url, text_clean, salary_from, salary_to FROM vacancies WHERE 1=1"
    params = []
    if salary_from:
        query += " AND (salary_from >= ? OR salary_to >= ?)"
        params += [salary_from, salary_from]
    if salary_to:
        query += " AND (salary_from <= ? OR salary_from IS NULL)"
        params += [salary_to]

    rows = db.execute(query, params).fetchall()
    if not rows:
        return jsonify({"results": []})

    docs = [r["text_clean"] for r in rows]
    vectorizer = TfidfVectorizer(max_features=500)
    tfidf = vectorizer.fit_transform(docs + [user_skills])
    sims = cosine_similarity(tfidf[-1], tfidf[:-1]).flatten()

    top_idx = sims.argsort()[-5:][::-1]
    results = []
    for i in top_idx:
        r = rows[i]
        results.append({
            "name":        r["name"],
            "employer":    r["employer"],
            "url":         r["url"],
            "similarity":  round(float(sims[i]), 3),
            "snippet":     r["text_clean"][:300],
            "salary_from": r["salary_from"],
            "salary_to":   r["salary_to"],
        })
    return jsonify({"results": results})


@app.route("/api/salary_chart")
def api_salary_chart():
    """
    Эндпоинт для графика медианных зарплат по профессиям.
    Считает медиану нижней и верхней границы зарплат для каждой профессии.
    Учитываются только вакансии с зарплатой не менее 10 000 рублей.
    Возвращает: JSON со словарём профессий и их медианными зарплатами
    """
    db = get_db()
    result = {}
    for prof_key, prof_info in PROFESSIONS.items():
        rows = db.execute(
            "SELECT salary_from, salary_to FROM vacancies WHERE profession=? AND salary_from >= 10000",
            (prof_key,),
        ).fetchall()
        sf = [r["salary_from"] for r in rows if r["salary_from"]]
        st = [r["salary_to"]   for r in rows if r["salary_to"]]
        result[prof_key] = {
            "label":       prof_info["label"],
            "median_from": int(np.median(sf)) if sf else 0,
            "median_to":   int(np.median(st)) if st else 0,
        }
    return jsonify(result)


if __name__ == "__main__":
    init_db()
    print()
    print("=" * 45)
    print("  Дашборд запущен!")
    print("  Откройте в браузере: http://127.0.0.1:5000")
    print("=" * 45)
    print()
    app.run(debug=True, port=5000, use_reloader=False)
