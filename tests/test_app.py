import json
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import app as flask_app, extract_salary, extract_skills, html_to_text, _detect_profession


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr("app.DB_PATH", db_path)
    flask_app.config["TESTING"] = True

    import sqlite3
    db = sqlite3.connect(db_path)
    db.executescript("""
        CREATE TABLE vacancies (
            id TEXT PRIMARY KEY, name TEXT, employer TEXT, url TEXT,
            description TEXT, text_clean TEXT, profession TEXT,
            salary_from INTEGER, salary_to INTEGER, salary_currency TEXT
        );
        CREATE TABLE skills (vacancy_id TEXT, skill TEXT);
    """)
    db.executemany("INSERT INTO vacancies VALUES (?,?,?,?,?,?,?,?,?,?)", [
        ("1", "Python Backend Developer", "Яндекс", "https://hh.ru/1",
         "<p>Python, Django</p>", "Python Django postgresql", "backend_python", 150000, 250000, "RUR"),
        ("2", "Frontend React разработчик", "VK", "https://hh.ru/2",
         "<p>React, TS</p>", "React TypeScript CSS", "frontend", 120000, 200000, "RUR"),
        ("3", "Fullstack разработчик", "Сбер", "https://hh.ru/3",
         "<p>Python + React</p>", "Python React Docker", "fullstack", None, None, None),
    ])
    db.executemany("INSERT INTO skills VALUES (?,?)", [
        ("1", "python"), ("1", "django"), ("1", "postgresql"),
        ("2", "react"), ("2", "typescript"),
        ("3", "python"), ("3", "react"), ("3", "docker"),
    ])
    db.commit()
    db.close()

    with flask_app.test_client() as c:
        yield c


class TestExtractSalary:
    def test_range_with_dash(self):
        assert extract_salary("зарплата 150000–200000 руб")[0] == 150000
        assert extract_salary("зарплата 150000–200000 руб")[1] == 200000

    def test_from_only(self):
        sf, st, cur = extract_salary("от 120000 рублей в месяц")
        assert sf == 120000

    def test_no_salary(self):
        sf, st, cur = extract_salary("Отличная команда, интересные задачи")
        assert sf is None and st is None

    def test_implausible_value_filtered(self):
        sf, st, cur = extract_salary("в 2024 году компания была основана")
        assert sf is None

    def test_currency_default(self):
        _, _, cur = extract_salary("от 80000 руб")
        assert cur == "RUR"


class TestExtractSkills:
    def test_common_skills(self):
        skills = extract_skills("Требуется знание Python, Django, PostgreSQL, Docker")
        assert "python" in skills
        assert "django" in skills
        assert "postgresql" in skills
        assert "docker" in skills

    def test_no_skills(self):
        assert extract_skills("Дружный коллектив, печеньки") == []

    def test_partial_match_ignored(self):
        skills = extract_skills("Опыт работы с golem framework")
        assert "go" not in skills


class TestHtmlToText:
    def test_strips_tags(self):
        assert html_to_text("<p>Hello <b>world</b></p>") == "Hello world"

    def test_empty(self):
        assert html_to_text("") == ""


class TestDetectProfession:
    def test_python_backend(self):
        assert _detect_profession(" python разработчик ") == "backend_python"

    def test_frontend(self):
        assert _detect_profession(" frontend разработчик ") == "frontend"

    def test_fullstack_priority(self):
        assert _detect_profession(" fullstack python ") == "fullstack"

    def test_unknown(self):
        assert _detect_profession(" менеджер по продажам ") is None


class TestAPIOverview:
    def test_returns_total(self, client):
        r = client.get("/api/overview")
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["total"] == 3

    def test_salary_range_present(self, client):
        r = client.get("/api/overview")
        data = json.loads(r.data)
        assert "salary_range" in data
        assert data["salary_range"]["min"] == 120000
        assert data["salary_range"]["max"] == 250000

    def test_top_skills_present(self, client):
        r = client.get("/api/overview")
        data = json.loads(r.data)
        skills = [s["skill"] for s in data["top_skills"]]
        assert "python" in skills or "react" in skills


class TestAPITypical:
    def test_known_profession(self, client):
        r = client.get("/api/typical/backend_python")
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["name"] == "Python Backend Developer"
        assert data["salary_from"] == 150000

    def test_unknown_profession(self, client):
        r = client.get("/api/typical/unknown_prof")
        assert r.status_code == 404


class TestAPIClass:
    def test_returns_skills(self, client):
        r = client.get("/api/class/backend_python")
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["total_vacancies"] == 1
        skill_names = [s["skill"] for s in data["required_skills"]]
        assert "python" in skill_names

    def test_salary_info(self, client):
        r = client.get("/api/class/backend_python")
        data = json.loads(r.data)
        assert data["salary"]["median_from"] == 150000

    def test_unknown_profession(self, client):
        r = client.get("/api/class/xyz")
        assert r.status_code == 404


class TestAPISearch:
    def test_finds_relevant(self, client):
        r = client.post("/api/search", json={"skills": "python django postgresql"})
        assert r.status_code == 200
        data = json.loads(r.data)
        assert len(data["results"]) > 0
        assert data["results"][0]["similarity"] > 0

    def test_empty_skills_error(self, client):
        r = client.post("/api/search", json={"skills": "   "})
        assert r.status_code == 400

    def test_results_sorted_by_similarity(self, client):
        r = client.post("/api/search", json={"skills": "react typescript"})
        data = json.loads(r.data)
        sims = [x["similarity"] for x in data["results"]]
        assert sims == sorted(sims, reverse=True)

    def test_max_five_results(self, client):
        r = client.post("/api/search", json={"skills": "python"})
        data = json.loads(r.data)
        assert len(data["results"]) <= 5

    def test_salary_filter_from(self, client):
        r = client.post("/api/search", json={"skills": "python", "salary_from": 140000})
        data = json.loads(r.data)
        for item in data["results"]:
            assert (item["salary_from"] is None
                    or item["salary_from"] >= 140000
                    or (item["salary_to"] and item["salary_to"] >= 140000))

    def test_salary_filter_to(self, client):
        r = client.post("/api/search", json={"skills": "react", "salary_to": 130000})
        data = json.loads(r.data)
        for item in data["results"]:
            assert item["salary_from"] is None or item["salary_from"] <= 130000

    def test_search_result_has_salary_fields(self, client):
        r = client.post("/api/search", json={"skills": "python"})
        data = json.loads(r.data)
        assert "salary_from" in data["results"][0]
        assert "salary_to" in data["results"][0]


class TestAPISalaryChart:
    def test_all_professions_present(self, client):
        r = client.get("/api/salary_chart")
        assert r.status_code == 200
        data = json.loads(r.data)
        assert "backend_python" in data
        assert "frontend" in data
        assert "fullstack" in data

    def test_has_label_and_medians(self, client):
        r = client.get("/api/salary_chart")
        data = json.loads(r.data)
        bp = data["backend_python"]
        assert "label" in bp
        assert "median_from" in bp
        assert "median_to" in bp


class TestIndexPage:
    def test_renders(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert b"Backend" in r.data
