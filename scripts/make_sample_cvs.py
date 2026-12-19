#!/usr/bin/env python
"""Generate fake CVs (PDF + DOCX) for testing the AI HR Recruiter Agent.

Everything here is fictional: people, companies, institutions, emails
(@example.com), GitHub/LinkedIn handles (fake-cv-<name>-<nnnn>) and project
URLs (https://example.com/#<slug> for "working" ones, *.invalid for broken
ones).

Usage:
    .venv/bin/python scripts/make_sample_cvs.py [--out DIR]

The script is deterministic and re-runnable: it overwrites its own outputs
(CVs, linkedin_texts/, manifest.json, MANIFEST.md) and does nothing random.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf as fitz  # PyMuPDF (same API as the legacy "fitz" import)
from docx import Document
from docx.shared import Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    HRFlowable,
    PageTemplate,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "sample_cvs"
FIXED_DT = dt.datetime(2026, 12, 1, 9, 0, 0)

# ---------------------------------------------------------------------------
# Small data helpers
# ---------------------------------------------------------------------------


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def handles(idx: int, first: str, last: str) -> dict:
    h = f"fake-cv-{slug(first)}-{slug(last)}-{idx:04d}"
    return {
        "github": f"https://github.com/{h}",
        "linkedin": f"https://www.linkedin.com/in/{h}",
        "portfolio": f"https://example.com/#portfolio-{slug(first)}-{slug(last)}",
    }


NOT_FOUND_URL = "https://example.com/projects/does-not-exist"  # example.com returns HTTP 404 for paths


def work_url(project: str) -> str:
    """'Working' project URL. example.com/<path> returns 404 but example.com/#frag loads."""
    return f"https://example.com/#{slug(project)}"


def E(title, company, period, loc, bullets):
    return {"title": title, "company": company, "period": period, "loc": loc, "bullets": bullets}


def P(name, tech, desc, url=None):
    return {"name": name, "tech": tech, "desc": desc, "url": url}


def Ed(degree, inst, year, start=None):
    return {"degree": degree, "inst": inst, "year": year, "start": start or year - 4}


def person(idx, first, last, **kw):
    cv = {
        "idx": idx,
        "first": first,
        "last": last,
        "name": f"{first} {last}",
        "email": f"{slug(first)}.{slug(last)}@example.com",
        "phone": f"+91 90000 {10000 + idx:05d}",
        "links": {},  # label -> url
        "link_mode": "text",  # "text" (URL printed) or "annot" (annotation only)
        "strip_scheme": False,
        "order": ["summary", "skills", "experience", "projects", "education", "extras"],
        "projects": [],
        "extras": {},
        "headline": "",
        "summary": "",
        "skills": {},
        "experience": [],
        "education": [],
    }
    cv.update(kw)
    return cv


# ---------------------------------------------------------------------------
# CV content. Each entry: content dict + "meta" (manifest information).
# Fit is relative to data/sample_jds/backend_python_engineer.txt
# ---------------------------------------------------------------------------

CVS: list[dict] = []


def add(cv, fmt, layout, meta):
    cv["fmt"] = fmt
    cv["layout"] = layout
    cv["meta"] = meta
    cv["stem"] = f"cv{cv['idx']:02d}_{slug(cv['first'])}_{slug(cv['last'])}"
    CVS.append(cv)


# --- 01 strong, conventional -------------------------------------------------
h = handles(1, "Priya", "Sharma")
add(
    person(
        1, "Priya", "Sharma",
        headline="Senior Backend Engineer",
        location="Pune, Maharashtra",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Backend engineer with 6 years of experience building payment and invoicing APIs in Python. "
                "Comfortable owning services from design to production on AWS.",
        skills={
            "Languages": "Python, SQL, Bash",
            "Frameworks": "FastAPI, Django, Django REST Framework, SQLAlchemy, Pydantic",
            "Data": "PostgreSQL, Redis, Celery, RabbitMQ",
            "DevOps": "Docker, Kubernetes, AWS (EC2, S3, RDS, SQS), GitHub Actions",
            "Testing": "pytest, factory_boy, Locust",
        },
        experience=[
            E("Senior Backend Engineer", "Zorvane Finlytics Labs", "Apr 2022 - Present", "Pune",
              ["Lead engineer for the invoicing API (FastAPI, PostgreSQL) serving 3M requests per day.",
               "Cut p95 latency of the reporting endpoints from 1.8 s to 420 ms by query tuning and Redis caching.",
               "Introduced contract tests and GitHub Actions pipelines; deployment time dropped from 40 to 12 minutes.",
               "Mentor two junior engineers and run weekly code review sessions."]),
            E("Backend Engineer", "Quenzo Payrail Technologies", "Jul 2020 - Mar 2022", "Bengaluru",
              ["Built Django REST services for UPI payment reconciliation.",
               "Wrote Celery workers that process 500k settlement files per month.",
               "Reached 90 percent unit test coverage with pytest on the settlement module."]),
        ],
        projects=[
            P("payments-ledger-api", "Python, FastAPI, PostgreSQL, Docker",
              "Double-entry ledger REST API with idempotent payment endpoints and OpenAPI docs.",
              work_url("payments-ledger-api")),
            P("invoice-reconciler", "Python, Celery, Redis",
              "Matches bank statements to invoices using fuzzy matching; used by a small accounting firm.",
              work_url("invoice-reconciler")),
        ],
        education=[Ed("B.E. Computer Engineering", "Marlowe-Vask University", 2020, 2016)],
        extras={"Certifications": ["AWS Certified Developer - Associate (2023)"]},
    ),
    "pdf", "single",
    dict(
        cases=["strong_conventional", "linkedin_match"],
        purpose="Strong fit in a conventional single-column PDF. Everything matches the JD. LinkedIn fallback text "
                "matches the CV exactly.",
        fit="strong", effect="none", github="all_match", linkedin_text="match", linkedin=dict(),
        verifier="GitHub: both projects found as original repos (non-fork). Project URLs load (generic Example Domain "
                 "page; 'site matches the CV' cannot be confirmed, so expect 'loads; may flag mismatch'). LinkedIn (via "
                 "linkedin_texts/cv01_priya_sharma.txt): name, headline, titles, companies, dates, degree, graduation "
                 "year 2020, certification and every CV skill appear, so no flags. A live LinkedIn fetch will fail (fake handle) and must be reported, not crash.",
    ),
)

# --- 02 keyword-stuffed weak ---------------------------------------------------
h = handles(2, "Rohan", "Mehta")
add(
    person(
        2, "Rohan", "Mehta",
        headline="Python Backend Developer | FastAPI | Django | AWS | Docker | Kubernetes | PostgreSQL",
        location="Indore, Madhya Pradesh",
        links={"LinkedIn": h["linkedin"]},
        summary="Expert backend developer, rockstar, ninja. Expert in Python FastAPI Django Flask PostgreSQL Docker "
                "Kubernetes AWS Redis Celery Kafka RabbitMQ microservices REST CI/CD pytest. Hardworking, quick learner, "
                "team player, results driven, detail oriented.",
        skills={
            "Core": "Python, FastAPI, Django, Django REST Framework, Flask, SQLAlchemy, Pydantic, asyncio, REST API design, "
                    "GraphQL, gRPC, microservices, system design, design patterns, OOP, data structures, algorithms",
            "Databases": "PostgreSQL, MySQL, MongoDB, Redis, Elasticsearch, DynamoDB, SQLite, Cassandra",
            "Cloud and DevOps": "AWS, EC2, S3, RDS, Lambda, SQS, SNS, Docker, Kubernetes, Terraform, Ansible, Jenkins, "
                                "GitHub Actions, GitLab CI, CI/CD, Nginx, Linux, Prometheus, Grafana",
            "Messaging": "Kafka, RabbitMQ, Celery, Redis Streams",
            "Testing and tools": "pytest, unit testing, TDD, integration testing, Selenium, Postman, Swagger, Git, JWT, OAuth2",
            "Other": "Machine Learning, Deep Learning, Blockchain, Big Data, Spark, Hadoop, Agile, Scrum, JIRA",
        },
        experience=[
            E("Customer Support Executive", "Brightline Pelmora BPO Services", "Feb 2024 - Present", "Indore",
              ["Handle chat and email tickets for a telecom client.",
               "Maintain daily MIS report in Excel."]),
            E("Data Entry Operator", "Dunmere Docuserve Services", "Jun 2022 - Jan 2024", "Indore",
              ["Typed and verified customer forms into an internal tool."]),
        ],
        education=[Ed("B.Sc Computer Science", "Pellarin Engineering College", 2022, 2019)],
        extras={"Certifications": ["Python for Beginners (online course, 2023)"]},
    ),
    "pdf", "single",
    dict(
        cases=["keyword_stuffed"],
        purpose="Keyword-stuffed weak CV: skills list matches almost every JD term, but the only experience is "
                "customer support and data entry, and there are no projects backing any skill.",
        fit="weak", effect="none (no links to verify)", github="none", linkedin_text=None,
        verifier="No GitHub, no project URLs. LinkedIn URL present (fake handle, fetch fails). Scoring should "
                 "not reward the skills list on its own: skills are unsupported by experience or projects, so the "
                 "score should stay low (about 1-3 out of 10) with a note that skills are unverified.",
    ),
)

# --- 03 strong, two-column PDF ---------------------------------------------------
h = handles(3, "Ananya", "Rao")
add(
    person(
        3, "Ananya", "Rao",
        headline="Backend Engineer - Python and FastAPI",
        location="Bengaluru, Karnataka",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        strip_scheme=True,
        summary="Backend engineer with 5 years of experience building event-driven services. "
                "I like clean APIs, good tests and boring, reliable deployments.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "FastAPI, Django, Pydantic",
            "Data": "PostgreSQL, Redis, Kafka",
            "DevOps": "Docker, Kubernetes, AWS, GitHub Actions",
            "Testing": "pytest, Hypothesis",
        },
        experience=[
            E("Backend Engineer", "Vexholm Cloudcraft", "Aug 2021 - Present", "Bengaluru",
              ["Own the notification service (FastAPI, Kafka, PostgreSQL) delivering 8M events per day.",
               "Moved three pieces of a Django monolith into containerised services on Kubernetes.",
               "Wrote the team's pytest and CI guidelines; flaky tests reduced by 70 percent.",
               "Interview panel member for backend hiring."]),
        ],
        projects=[
            P("event-bridge", "Python, Kafka, FastAPI",
              "Small service that fans out webhooks with retries and a dead-letter queue.",
              work_url("event-bridge")),
            P("schema-guard", "Python, Pydantic",
              "CLI that diffs API schemas and flags breaking changes in pull requests."),
        ],
        education=[Ed("B.Tech Information Technology", "Thornvale Institute of Engineering", 2021, 2017)],
        extras={"Certifications": ["Certified Kubernetes Application Developer (2023)"]},
    ),
    "pdf", "two_col",
    dict(
        cases=["strong_unusual_format", "two_column_pdf", "linkedin_partial"],
        purpose="Strong fit in a two-column PDF with a sidebar (contact, links, skills, education) and a main column "
                "(experience, projects). With default text extraction (page.get_text()) the sidebar block comes out first, "
                "then the main column, so the text is not interleaved; it only interleaves line by line with "
                "sort=True or layout-based extraction. Links are printed without https://. LinkedIn fallback text "
                "matches except that the skills SQL, Kafka and Hypothesis are missing.",
        fit="strong", effect="none", github="all_match", linkedin_text="partial", linkedin=dict(omit_skills=["SQL", "Kafka", "Hypothesis"]),
        verifier="Parser must recover name, skills, both projects and schemeless links (github.com/..., "
                 "linkedin.com/in/...) even though the sidebar (contact, links, skills, education) and the main column "
                 "are separate text blocks. GitHub: both projects found as original repos. event-bridge URL loads "
                 "(generic Example Domain page; 'site matches the CV' cannot be confirmed, so expect 'loads; may "
                 "flag mismatch'). LinkedIn text: everything matches except three CV skills (SQL, Kafka, Hypothesis) "
                 "that are absent on LinkedIn: low-severity note only.",
    ),
)

# --- 04 strong, DOCX with tables ---------------------------------------------------
h = handles(4, "Karthik", "Nair")
add(
    person(
        4, "Karthik", "Nair",
        headline="Senior Software Engineer (Backend)",
        location="Hyderabad, Telangana",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="7 years of experience designing Python services for logistics and fintech products. "
                "Strong in PostgreSQL performance, Django REST Framework and containerised delivery.",
        skills={
            "Languages": "Python, SQL, Go (basic)",
            "Frameworks": "Django, Django REST Framework, FastAPI, Celery",
            "Data": "PostgreSQL, Redis, Elasticsearch",
            "DevOps": "Docker, Kubernetes, AWS, Terraform, GitHub Actions",
            "Testing": "pytest, Postman, k6",
        },
        experience=[
            E("Senior Software Engineer", "Brindlemoor Softworks", "Jan 2023 - Present", "Hyderabad",
              ["Designed the shipment tracking API (Django REST Framework, PostgreSQL), 1.2M requests per day.",
               "Reduced database cost by 35 percent through partitioning and index clean-up.",
               "Run the on-call rotation and post-incident reviews for a team of 6."]),
            E("Backend Developer", "Tarnwick Pinecrest Systems", "Jul 2019 - Dec 2022", "Chennai",
              ["Built REST APIs for a warehouse management product in Django.",
               "Dockerised legacy services and set up the first CI pipeline.",
               "Wrote integration tests that caught 40+ regressions before release."]),
        ],
        projects=[
            P("route-optimizer-service", "Python, FastAPI, PostgreSQL",
              "Delivery route optimisation API with background jobs and a live demo.",
              work_url("route-optimizer-service")),
            P("pg-slowlog-viewer", "Python, PostgreSQL",
              "Small tool to summarise slow query logs; open source, 150 stars.",
              work_url("pg-slowlog-viewer")),
        ],
        education=[Ed("B.E. Computer Science and Engineering", "Pellarin Engineering College", 2019, 2015)],
    ),
    "docx", "tables",
    dict(
        cases=["strong_unusual_format", "docx_content_in_tables"],
        purpose="Strong fit in a DOCX where all content (name, contact, experience, skills) sits inside tables, so "
                "doc.paragraphs is almost empty. A parser that only reads paragraphs will miss the CV.",
        fit="strong", effect="none", github="all_match", linkedin_text=None,
        verifier="Parser must read table cells (and report if it finds no text). GitHub: both projects original "
                 "repos. Project URLs load. LinkedIn URL present, live fetch fails with fake handle; report as "
                 "'could not be verified'.",
    ),
)

# --- 05 broken project link --------------------------------------------------------
h = handles(5, "Vikram", "Singh")
add(
    person(
        5, "Vikram", "Singh",
        headline="Python Backend Developer",
        location="Noida, Uttar Pradesh",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Backend developer with 6 years of experience in Python and PostgreSQL, mostly on e-commerce platforms.",
        skills={
            "Languages": "Python, SQL, JavaScript (basic)",
            "Frameworks": "FastAPI, Flask, SQLAlchemy",
            "Data": "PostgreSQL, Redis, MongoDB",
            "DevOps": "Docker, AWS (EC2, S3), Jenkins",
            "Testing": "pytest, unittest",
        },
        experience=[
            E("Backend Engineer", "Glimmerpost Data Services", "Aug 2020 - Present", "Noida",
              ["Maintain catalogue and cart APIs (FastAPI, PostgreSQL) for an online retailer.",
               "Migrated three Flask services to FastAPI; response time improved by 30 percent.",
               "Containerised services with Docker and wrote the Jenkins deployment jobs."]),
        ],
        projects=[
            P("shopcart-api", "Python, FastAPI, PostgreSQL",
              "Shopping cart and checkout API with a React demo front end.",
              "https://shopcart-demo.invalid"),
            P("pricewatch", "Python, Celery, Redis",
              "Price tracker that scrapes product pages and sends alerts.",
              work_url("pricewatch")),
            P("inventory-sync", "Python, FastAPI, PostgreSQL",
              "Syncs warehouse stock levels into the catalogue database.",
              NOT_FOUND_URL),
        ],
        education=[Ed("B.Tech Computer Science", "Hollowmere Institute of Technology", 2020, 2016)],
    ),
    "pdf", "single",
    dict(
        cases=["broken_project_link", "project_link_404"],
        purpose="Strong CV-vs-JD fit with two dead project links: shopcart-demo.invalid (domain never resolves) and "
                "example.com/projects/does-not-exist (host answers, HTTP 404 error page). The pricewatch link loads.",
        fit="strong", effect="dead URL penalty: shopcart-demo.invalid (DNS failure) and example.com/projects/does-not-exist (HTTP 404)", github="all_match", linkedin_text=None,
        verifier="Live URL check: https://shopcart-demo.invalid fails with a DNS error (.invalid never resolves) and "
                 "must be reported as a broken link with the error. https://example.com/projects/does-not-exist loads "
                 "a page but with HTTP 404 (error page), also reported as broken. pricewatch loads (generic Example "
                 "Domain page, so 'site matches the CV' cannot be confirmed; expect 'loads; may flag mismatch'). "
                 "GitHub: all three projects found as original repos. Dead links lower the score a little but must not "
                 "crash the run.",
    ),
)

# --- 06 projects that match no GitHub repo -----------------------------------------
h = handles(6, "Sneha", "Kulkarni")
add(
    person(
        6, "Sneha", "Kulkarni",
        headline="Software Engineer - Backend",
        location="Nagpur, Maharashtra",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Software engineer with 4 years of experience in Django and PostgreSQL. Interested in data pipelines "
                "and chat assistants.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "Django, Django REST Framework, Flask",
            "Data": "PostgreSQL, MySQL, Redis",
            "DevOps": "AWS (EC2, S3)",
        },
        experience=[
            E("Software Engineer", "Fennimore Quasar Soft", "Jul 2022 - Present", "Nagpur",
              ["Develop Django REST APIs for a school management product.",
               "Wrote reporting queries in PostgreSQL and added Redis caching.",
               "Deploy releases to AWS EC2 using shell scripts."]),
        ],
        projects=[
            P("ledger-sync", "Python, Django, PostgreSQL",
              "Syncs accounting entries between two systems with conflict resolution.",
              work_url("ledger-sync")),
            P("chatbot-engine", "Python, FastAPI",
              "Rule-based chatbot engine with a small admin UI."),
            P("geo-tracker", "Python, Flask, PostGIS",
              "Fleet location tracker with map view."),
        ],
        education=[Ed("B.E. Computer Science", "Drenmoor University", 2022, 2018)],
    ),
    "docx", "plain",
    dict(
        cases=["projects_without_matching_repo"],
        purpose="Fair fit that lists three projects, none of which exist in the candidate's GitHub repositories "
                "(the GitHub account only has unrelated repos).",
        fit="medium", effect="unmatched-project penalty: 3 CV projects have no GitHub repo", github="no_match",
        repos=[("dotfiles", False), ("college-assignments", False), ("hello-world", False), ("django-tutorial-notes", False)],
        verifier="GitHub: profile exists but ledger-sync, chatbot-engine and geo-tracker have no matching repo. "
                 "All three must be flagged 'listed on CV but not found on GitHub'. Score should drop because "
                 "project claims are unverified. ledger-sync URL loads.",
    ),
)

# --- 07 project matches only a fork --------------------------------------------------
h = handles(7, "Arjun", "Desai")
add(
    person(
        7, "Arjun", "Desai",
        headline="Backend Developer",
        location="Ahmedabad, Gujarat",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Backend developer with 5 years of experience in Python services and task queues.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "FastAPI, Django, Celery",
            "Data": "PostgreSQL, Redis",
            "DevOps": "Docker, AWS (EC2, SQS), GitHub Actions",
            "Testing": "pytest",
        },
        experience=[
            E("Backend Developer", "Plumeria Cartwheel Retail Tech", "Jul 2021 - Present", "Ahmedabad",
              ["Built order-processing workers with Celery and Redis.",
               "Created FastAPI services for inventory sync with PostgreSQL.",
               "Set up GitHub Actions to run tests and build Docker images."]),
        ],
        projects=[
            P("async-task-queue", "Python, asyncio, Redis",
              "Lightweight asynchronous task queue with retries and a web dashboard (my own implementation).",
              work_url("async-task-queue")),
            P("rate-limiter-service", "Python, FastAPI, Redis",
              "Token-bucket rate limiting service used as a gateway sidecar.",
              work_url("rate-limiter-service")),
            P("blog-api", "Python, FastAPI, PostgreSQL",
              "Simple blogging REST API with JWT login."),
        ],
        education=[Ed("B.Tech Information Technology", "Hollowmere Institute of Technology", 2021, 2017)],
    ),
    "pdf", "single",
    dict(
        cases=["project_matches_only_fork"],
        purpose="Good fit, but the headline project (async-task-queue) exists on GitHub only as a fork of someone "
                "else's repo with no own commits, while the CV claims it as own work.",
        fit="strong", effect="fork penalty: async-task-queue exists only as a fork", github="fork_only",
        repos=[("async-task-queue", True), ("rate-limiter-service", False), ("blog-api", False), ("dotfiles", False)],
        verifier="GitHub: rate-limiter-service and blog-api are original repos (verified). async-task-queue is a fork "
                 "(fork=true) and must be flagged 'present but is a fork, not clearly the candidate's own work'. "
                 "Moderate score reduction; not a rejection.",
    ),
)

# --- 08 no LinkedIn ------------------------------------------------------------------
h = handles(8, "Meera", "Joshi")
add(
    person(
        8, "Meera", "Joshi",
        headline="Python Developer",
        location="Mumbai, Maharashtra",
        links={"GitHub": h["github"]},
        summary="Python developer with 6 years of experience in healthcare software, mostly Django and PostgreSQL.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "Django, Django REST Framework, Celery",
            "Data": "PostgreSQL, Redis",
            "DevOps": "AWS (EC2, S3, RDS)",
        },
        experience=[
            E("Python Developer", "Wrenfield Medilume Health Tech", "Jul 2020 - Present", "Mumbai",
              ["Develop patient scheduling APIs in Django REST Framework.",
               "Improved PostgreSQL query times on the appointments table by 4x.",
               "Own the release checklist for two services."]),
        ],
        projects=[
            P("clinic-scheduler", "Python, Django, PostgreSQL",
              "Appointment scheduling API with reminders.", work_url("clinic-scheduler")),
            P("lab-report-parser", "Python",
              "Parses lab report PDFs into structured JSON."),
        ],
        education=[Ed("B.E. Information Technology", "Marlowe-Vask University", 2020, 2016)],
    ),
    "pdf", "single",
    dict(
        cases=["no_linkedin"],
        purpose="Solid candidate with GitHub but no LinkedIn link anywhere.",
        fit="medium", effect="lower confidence only: LinkedIn not provided", github="all_match", linkedin_text=None,
        verifier="LinkedIn: not provided -> report 'LinkedIn not provided' (lower confidence, not a lower score). "
                 "GitHub: both projects original. clinic-scheduler URL loads.",
    ),
)

# --- 09 no GitHub --------------------------------------------------------------------
h = handles(9, "Sandeep", "Patil")
add(
    person(
        9, "Sandeep", "Patil",
        headline="Lead Backend Engineer",
        location="Pune, Maharashtra",
        links={"LinkedIn": h["linkedin"]},
        summary="Lead engineer with 8 years of experience in Python and Java back ends for insurance products.",
        skills={
            "Languages": "Python, Java, SQL",
            "Frameworks": "Django, Flask, Spring Boot",
            "Data": "PostgreSQL, Oracle, Redis",
            "DevOps": "Docker, Jenkins, AWS (EC2, S3)",
            "Testing": "pytest, JUnit",
        },
        experience=[
            E("Lead Backend Engineer", "Mossgrove Datavane Analytics", "Jan 2022 - Present", "Pune",
              ["Lead a team of 5 building policy administration APIs (Django, PostgreSQL).",
               "Own architecture decisions and code reviews; introduced Docker for local development."]),
            E("Software Engineer", "Zinnia Pixelforge Studio", "Jul 2018 - Dec 2021", "Pune",
              ["Developed Java Spring Boot services and Python batch jobs for claims processing.",
               "Wrote JUnit and pytest suites."]),
        ],
        education=[Ed("B.E. Computer Engineering", "Drenmoor University", 2018, 2014)],
        extras={"Note": ["Source code from employers is proprietary; no public repositories."]},
    ),
    "docx", "plain",
    dict(
        cases=["no_github"],
        purpose="Experienced candidate with LinkedIn but no GitHub and no projects.",
        fit="strong", effect="lower confidence only: GitHub not provided", github="none", linkedin_text=None,
        verifier="GitHub: not provided -> 'GitHub not provided' (lower confidence). LinkedIn URL present (fake "
                 "handle; live fetch fails -> 'could not be verified', offer paste/upload fallback). No project URLs.",
    ),
)

# --- 10 no links at all ------------------------------------------------------------
add(
    person(
        10, "Farhan", "Ahmed",
        headline="Backend Developer",
        location="Lucknow, Uttar Pradesh",
        summary="Backend developer with 5 years of experience building APIs in Python.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "FastAPI, Django",
            "Data": "PostgreSQL, Redis",
            "DevOps": "Git, Linux shell scripting",
        },
        experience=[
            E("Backend Developer", "Zinnia Pixelforge Studio", "Jul 2021 - Present", "Lucknow",
              ["Build and maintain REST APIs for a mobile game's player accounts and leaderboards.",
               "Tuned PostgreSQL queries and added Redis caching for leaderboards.",
               "Deploy services to a shared Linux server using shell scripts."]),
        ],
        projects=[
            P("leaderboard-service", "Python, FastAPI, Redis",
              "Real-time leaderboard API (company internal, no public link)."),
            P("expense-bot", "Python, Telegram API",
              "Personal expense tracking bot."),
        ],
        education=[Ed("B.Tech Computer Science", "Thornvale Institute of Engineering", 2021, 2017)],
    ),
    "pdf", "single",
    dict(
        cases=["no_links_at_all"],
        purpose="Reasonable candidate whose CV contains no URLs at all (no GitHub, LinkedIn or project links).",
        fit="medium", effect="lower confidence only: no links at all", github="none", linkedin_text=None,
        verifier="No link checks possible: report GitHub, LinkedIn and project URLs as 'not provided'. Confidence "
                 "lowered, candidate score based on CV text only. Pipeline must not crash.",
    ),
)

# --- 11 links only as PDF annotations ----------------------------------------------
h = handles(11, "Divya", "Menon")
add(
    person(
        11, "Divya", "Menon",
        headline="Backend Engineer",
        location="Kochi, Kerala",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"], "Portfolio": h["portfolio"]},
        link_mode="annot",
        summary="Backend engineer with 6 years of experience in Python, PostgreSQL and AWS. Links below are "
                "clickable in the PDF.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "FastAPI, Django REST Framework, SQLAlchemy",
            "Data": "PostgreSQL, Redis, SQS",
            "DevOps": "Docker, AWS (EC2, Lambda, S3), GitHub Actions",
            "Testing": "pytest",
        },
        experience=[
            E("Backend Engineer", "Mossgrove Datavane Analytics", "Jun 2020 - Present", "Kochi",
              ["Develop analytics ingestion APIs (FastAPI, PostgreSQL) handling 2M events per day.",
               "Moved batch jobs to AWS Lambda and SQS, cutting infrastructure cost by 25 percent.",
               "Maintain GitHub Actions pipelines and Docker images."]),
        ],
        projects=[
            P("event-ingest-api", "Python, FastAPI, PostgreSQL",
              "High-throughput event ingestion API with batching.", work_url("event-ingest-api")),
            P("cost-explorer-lite", "Python, AWS",
              "Dashboard that summarises AWS costs per team.", work_url("cost-explorer-lite")),
        ],
        education=[Ed("B.Tech Computer Science", "Hollowmere Institute of Technology", 2020, 2016)],
    ),
    "pdf", "single",
    dict(
        cases=["links_only_as_annotations"],
        purpose="Strong CV where the link labels are visible ('GitHub', 'LinkedIn', 'Portfolio', 'Live demo') "
                "but the URLs exist only as PDF link annotations and are not in the extracted text.",
        fit="strong", effect="none if annotation links are read; lower confidence if only the text layer is read", github="all_match", linkedin_text=None,
        verifier="Parser must read link annotations (page.get_links) to recover the GitHub, LinkedIn, Portfolio and "
                 "project URLs. If it only reads text it will see no URLs and should report 'link label found but "
                 "URL not recoverable'. With annotations read: GitHub both projects original; project URLs load.",
    ),
)

# --- 12 missing email ------------------------------------------------------------------
h = handles(12, "Nikhil", "Verma")
add(
    person(
        12, "Nikhil", "Verma",
        email=None,
        headline="Python Developer",
        location="Jaipur, Rajasthan",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Python developer with 5 years of experience in Django applications and REST APIs.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "Django, Django REST Framework",
            "Data": "PostgreSQL, Redis",
            "DevOps": "AWS (EC2)",
        },
        experience=[
            E("Python Developer", "Fennimore Quasar Soft", "Aug 2021 - Present", "Jaipur",
              ["Build Django REST Framework APIs for a tourism booking platform.",
               "Maintain deployment scripts on AWS EC2."]),
        ],
        projects=[
            P("trip-planner-api", "Python, Django, PostgreSQL",
              "Itinerary planning REST API.", work_url("trip-planner-api")),
        ],
        education=[Ed("B.E. Computer Science", "Drenmoor University", 2021, 2017)],
    ),
    "docx", "plain",
    dict(
        cases=["missing_email"],
        purpose="Good candidate whose CV has a phone number but no email address.",
        fit="medium", effect="none (missing email is a data gap shown as not found)", github="all_match", linkedin_text=None,
        verifier="Results table Email cell should show a clear 'not found' value (not invented). Other checks "
                 "run normally: GitHub project original, project URL loads.",
    ),
)

# --- 13 image-only / scanned ------------------------------------------------------------
h = handles(13, "Ishita", "Bose")
add(
    person(
        13, "Ishita", "Bose",
        headline="Backend Engineer",
        location="Kolkata, West Bengal",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Backend engineer with 6 years of experience in Python, FastAPI and PostgreSQL.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "FastAPI, Django",
            "Data": "PostgreSQL, Redis",
            "DevOps": "Docker, AWS, GitHub Actions",
            "Testing": "pytest",
        },
        experience=[
            E("Backend Engineer", "Vexholm Cloudcraft", "Jul 2020 - Present", "Kolkata",
              ["Build and run payment webhooks and settlement APIs.",
               "Introduced pytest and GitHub Actions to the team."]),
        ],
        projects=[P("webhook-relay", "Python, FastAPI", "Reliable webhook delivery service.", work_url("webhook-relay"))],
        education=[Ed("B.Tech Computer Science", "Marlowe-Vask University", 2020, 2016)],
    ),
    "pdf", "image",
    dict(
        cases=["image_only_scanned"],
        purpose="Scanned-style PDF: the page is a raster image of a CV, so there is no extractable text layer.",
        fit="unscorable (image-only)", effect="not scorable: no text layer", scorable=False, github="none", linkedin_text=None,
        verifier="Parser must report 'no extractable text (scanned/image-only PDF, OCR needed)' for this file and "
                 "continue with the rest of the batch. The candidate must not receive a made-up score; show it as "
                 "'could not be read' for the recruiter to handle manually. The rated fit above is what an OCR "
                 "reading of the image would give.",
    ),
)

# --- 14 fresher with internship only --------------------------------------------------------
h = handles(14, "Tanvi", "Gupta")
add(
    person(
        14, "Tanvi", "Gupta",
        headline="Fresher - Python / Backend",
        location="Bhopal, Madhya Pradesh",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Recent B.Tech graduate looking for a first backend role. Completed a six month backend internship.",
        skills={
            "Languages": "Python, SQL, C++",
            "Frameworks": "Flask, FastAPI (basic)",
            "Data": "PostgreSQL, SQLite",
            "Tools": "Git, Docker (basic), Postman",
        },
        experience=[
            E("Backend Intern", "Tarnwick Pinecrest Systems", "Jan 2026 - Jun 2026", "Remote",
              ["Fixed bugs and wrote unit tests for a Flask inventory API.",
               "Added two small endpoints and a PostgreSQL migration under mentor guidance."]),
        ],
        projects=[
            P("library-manager", "Python, Flask, SQLite", "College library management web app.",
              work_url("library-manager")),
            P("quiz-api", "Python, FastAPI", "REST API for an online quiz."),
        ],
        education=[Ed("B.Tech Computer Science", "Pellarin Engineering College", 2026, 2022)],
    ),
    "pdf", "single",
    dict(
        cases=["fresher_internship_only"],
        purpose="Fresher with only a 6 month internship; below the JD's 3-6 years but has relevant skills.",
        fit="weak", effect="none", github="all_match", linkedin_text=None,
        verifier="GitHub: both projects original repos (small). Project URL loads. Weak fit mainly because of the "
                 "experience gap; the experience column should reflect the Jan 2026 - Jun 2026 internship only, not a guess of more.",
    ),
)

# --- 15 career gap ------------------------------------------------------------------------------
h = handles(15, "Harsh", "Vyas")
add(
    person(
        15, "Harsh", "Vyas",
        headline="Backend Developer (returning after a career break)",
        location="Surat, Gujarat",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Backend developer with 3 years of experience before a planned career break and 2 years since returning.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "Django, FastAPI",
            "Data": "PostgreSQL, Redis",
            "DevOps": "Docker, AWS (EC2, S3)",
            "Testing": "pytest",
        },
        experience=[
            E("Backend Developer", "Fennimore Quasar Soft", "Sep 2024 - Present", "Surat",
              ["Develop Django and FastAPI services; own the billing module.",
               "Dockerised the billing service and improved test coverage to 85 percent."]),
            E("Career break", "Family caregiving and upskilling", "Apr 2022 - Aug 2024", "Surat",
              ["Completed advanced Python and AWS courses; contributed to open-source documentation."]),
            E("Software Engineer", "Brindlemoor Softworks", "Jul 2019 - Mar 2022", "Surat",
              ["Built Django REST APIs for a logistics product.",
               "Wrote PostgreSQL reports and cron-based data jobs."]),
        ],
        projects=[
            P("billing-engine", "Python, FastAPI, PostgreSQL", "Usage-based billing calculator.",
              work_url("billing-engine")),
        ],
        education=[Ed("B.E. Computer Engineering", "Drenmoor University", 2019, 2015)],
    ),
    "docx", "plain",
    dict(
        cases=["career_gap"],
        purpose="Candidate with a 29 month gap (Apr 2022 - Aug 2024) that is stated on the CV. Work periods are "
                "Jul 2019 - Mar 2022 and Sep 2024 - Present.",
        fit="strong", effect="none (gap is noted, not penalised)", github="all_match", linkedin_text=None,
        verifier="Gap should be noted neutrally in evidence; it must not be treated as a LinkedIn mismatch or a "
                 "reason to reject. Total experience must be summed from the two work periods and exclude the gap, so it is lower than the calendar span since graduation. GitHub project original; "
                 "project URL loads.",
    ),
)

# --- 16 career switcher -------------------------------------------------------------------------------
h = handles(16, "Lakshmi", "Iyer")
add(
    person(
        16, "Lakshmi", "Iyer",
        headline="Python Developer (career switcher from mechanical engineering)",
        location="Coimbatore, Tamil Nadu",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Mechanical design engineer who moved into software in 2024 through a backend bootcamp and now works "
                "as a Python developer trainee.",
        skills={
            "Languages": "Python, SQL, MATLAB",
            "Frameworks": "Flask, FastAPI (learning)",
            "Data": "PostgreSQL, SQLite",
            "Tools": "Git, Docker (basic), Postman",
        },
        experience=[
            E("Python Developer Trainee", "Glimmerpost Data Services", "Jan 2025 - Present", "Coimbatore",
              ["Write small Flask endpoints and SQL reports under a senior engineer.",
               "Add unit tests with pytest."]),
            E("Design Engineer", "Thrumvale Auto Components", "Jul 2019 - Jun 2023", "Coimbatore",
              ["Designed gearbox components in CAD and ran stress simulations.",
               "Automated test-report generation with Python scripts."]),
        ],
        projects=[
            P("sensor-log-api", "Python, FastAPI, PostgreSQL", "API to store and query machine sensor logs.",
              work_url("sensor-log-api")),
            P("cad-part-catalog", "Python, Flask", "Searchable catalogue of CAD parts."),
        ],
        education=[
            Ed("B.E. Mechanical Engineering", "Thornvale Institute of Engineering", 2019, 2015),
            Ed("Backend Development Bootcamp (6 months)", "Zindle Codebridge Academy", 2024, 2024),
        ],
    ),
    "docx", "plain",
    dict(
        cases=["career_switcher"],
        purpose="Career switcher from mechanical engineering whose software experience starts in Jan 2025 (trainee).",
        fit="medium", effect="none", github="all_match", linkedin_text=None,
        verifier="GitHub: sensor-log-api original; cad-part-catalog original. Project URL loads. Software experience "
                 "should count only from Jan 2025 (the Jul 2019 - Jun 2023 design-engineer job is not software experience); degree is non-CS (flag, do not reject).",
    ),
)

# --- 17 accented name ---------------------------------------------------------------------------------------
h = handles(17, "Zoe", "Fernandez")
add(
    person(
        17, "Zoe", "Fernandez",
        name="Zoë Fernández",
        headline="Senior Backend Engineer",
        location="Panaji, Goa",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Backend engineer with 6 years of experience in Python, PostgreSQL and cloud deployments for "
                "travel and hospitality products.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "FastAPI, Django REST Framework, Celery",
            "Data": "PostgreSQL, Redis, SQS",
            "DevOps": "Docker, Kubernetes, AWS, GitHub Actions",
            "Testing": "pytest",
        },
        experience=[
            E("Senior Backend Engineer", "Brindlemoor Softworks", "Mar 2023 - Present", "Panaji",
              ["Designed the room-availability API (FastAPI, PostgreSQL) handling 1.5M calls per day.",
               "Introduced Kubernetes-based deployments, reducing release downtime to near zero."]),
            E("Backend Engineer", "Plumeria Cartwheel Retail Tech", "Jul 2020 - Feb 2023", "Panaji",
              ["Built Django REST services and Celery workers for booking confirmations.",
               "Maintained 88 percent test coverage on the booking module."]),
        ],
        projects=[
            P("availability-engine", "Python, FastAPI, PostgreSQL", "Room availability and pricing API.",
              work_url("availability-engine")),
            P("itinerary-mailer", "Python, Celery", "Sends itinerary emails with retry and tracking.",
              work_url("itinerary-mailer")),
        ],
        education=[Ed("B.Tech Computer Science", "Marlowe-Vask University", 2020, 2016)],
    ),
    "pdf", "single",
    dict(
        cases=["non_ascii_name", "accented_name"],
        purpose="Strong CV with accented characters in the name (Zoë Fernández). Tests Unicode handling in parsing, "
                "storage and the results table.",
        fit="strong", effect="none", github="all_match", linkedin_text=None,
        verifier="Name must be extracted as 'Zoë Fernández' without mojibake. GitHub (handle is ASCII): both "
                 "projects original; project URLs load.",
    ),
)

# --- 18 Devanagari name ----------------------------------------------------------------------------------------
h = handles(18, "Sunita", "Kulkarni")
add(
    person(
        18, "Sunita", "Kulkarni",
        name="सुनीता कुलकर्णी",
        headline="Python Backend Developer",
        location="Nashik, Maharashtra",
        links={"LinkedIn": h["linkedin"], "GitHub": h["github"]},
        summary="Python developer with 4 years of experience building Django APIs for government services.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "Django, Django REST Framework",
            "Data": "PostgreSQL, MySQL",
            "DevOps": "Git",
        },
        experience=[
            E("Python Developer", "Wrenfield Medilume Health Tech", "Jun 2022 - Present", "Nashik",
              ["Develop Django REST APIs for a hospital records product.",
               "Write PostgreSQL queries for reports."]),
        ],
        projects=[P("ration-card-portal", "Python, Django", "Citizen service portal prototype.",
                    work_url("ration-card-portal"))],
        education=[Ed("B.E. Information Technology", "Drenmoor University", 2022, 2018)],
    ),
    "docx", "plain",
    dict(
        cases=["non_ascii_name", "devanagari_name"],
        purpose="CV whose name is written only in Devanagari (सुनीता कुलकर्णी). The email and handles are ASCII "
                "(sunita.kulkarni@example.com).",
        fit="medium", effect="none", github="all_match", linkedin_text=None,
        verifier="Name extracted in Devanagari unchanged; results table must render it. GitHub: project original; "
                 "project URL loads. LinkedIn comparison must not flag the name as mismatched just because of script.",
    ),
)

# --- 19 very long (3 pages) -----------------------------------------------------------------------------------------
h = handles(19, "Amit", "Choudhury")
long_bul = {
    "A": ["Led design of a multi-tenant billing platform in Python and PostgreSQL serving 1,200 business customers.",
          "Introduced domain-driven design and split a 300k-line Django monolith into 11 services.",
          "Built the usage metering pipeline on Kafka (peak 40k events per second).",
          "Created the engineering onboarding programme; 14 engineers onboarded in 2 years.",
          "Owned cost reviews on AWS and saved about USD 90k per year through right-sizing and Savings Plans.",
          "Ran incident reviews and defined SLOs with error budgets for all tier-1 services."],
    "B": ["Built REST and gRPC services for payments, refunds and settlement.",
          "Moved the primary database from MySQL to PostgreSQL with zero downtime using logical replication.",
          "Wrote the internal Python SDK used by 20 teams for authentication and tracing.",
          "Established pytest conventions, fixtures library and mutation testing in CI.",
          "Interviewed 60+ candidates and mentored 5 engineers to promotion."],
    "C": ["Developed Django applications for order management and inventory.",
          "Introduced Celery and RabbitMQ for asynchronous order workflows.",
          "Wrote Docker-based development environments and Jenkins pipelines.",
          "Optimised 25 slow SQL queries; nightly reports dropped from 3 hours to 20 minutes.",
          "Built a Redis-based session and rate limiting layer."],
    "D": ["Maintained Python 2 to Python 3 migration of the reporting system.",
          "Developed internal REST APIs with Flask and SQLAlchemy.",
          "Automated deployment scripts using Fabric and later Ansible.",
          "Wrote user documentation and runbooks."],
}
add(
    person(
        19, "Amit", "Choudhury",
        font_size=12.5,
        headline="Principal Backend Engineer",
        location="Gurugram, Haryana",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Principal backend engineer with 10 years of experience in Python, distributed systems and payments. "
                "Experienced in leading teams, designing architectures and mentoring engineers. This is a deliberately "
                "long CV (three pages) to test long-document handling.",
        skills={
            "Languages": "Python, SQL, Go, Bash",
            "Frameworks": "FastAPI, Django, Django REST Framework, Flask, SQLAlchemy, Celery, gRPC",
            "Data": "PostgreSQL, MySQL, Redis, Kafka, RabbitMQ, Elasticsearch",
            "DevOps": "Docker, Kubernetes, AWS (EC2, S3, RDS, SQS, Lambda, EKS), Terraform, GitHub Actions, Jenkins, Ansible",
            "Testing": "pytest, Hypothesis, mutation testing, Locust, k6",
            "Practices": "Domain-driven design, event sourcing, SLOs, code review, technical writing",
        },
        experience=[
            E("Principal Backend Engineer", "Quenzo Payrail Technologies", "Jan 2022 - Present", "Gurugram", long_bul["A"]),
            E("Senior Software Engineer", "Zorvane Finlytics Labs", "Mar 2019 - Dec 2021", "Gurugram", long_bul["B"]),
            E("Software Engineer", "Plumeria Cartwheel Retail Tech", "Jul 2016 - Feb 2019", "Noida", long_bul["C"]),
            E("Associate Software Engineer", "Fennimore Quasar Soft", "Jul 2014 - Jun 2016", "Noida", long_bul["D"]),
        ],
        projects=[
            P("ledger-core", "Python, FastAPI, PostgreSQL",
              "Open-source double-entry ledger library with event sourcing and 400+ tests.", work_url("ledger-core")),
            P("kafka-replay-tool", "Python, Kafka", "CLI to replay and diff Kafka topics for debugging.",
              work_url("kafka-replay-tool")),
            P("pg-migrate-safe", "Python, PostgreSQL", "Checks Alembic migrations for locking risks before deploy.",
              work_url("pg-migrate-safe")),
            P("slo-dashboard", "Python, Prometheus, Grafana", "Generates SLO dashboards from service definitions.",
              work_url("slo-dashboard")),
            P("api-linter", "Python", "Lints OpenAPI specs against the company style guide."),
            P("retry-kit", "Python", "Retry, backoff and circuit breaker helpers (PyPI-style package)."),
        ],
        education=[
            Ed("B.E. Computer Science and Engineering", "Hollowmere Institute of Technology", 2014, 2010),
            Ed("Executive Certificate in Software Architecture", "Marlowe-Vask University (online)", 2021, 2021),
        ],
        extras={
            "Certifications": ["AWS Certified Solutions Architect - Professional (2022)",
                               "Certified Kubernetes Administrator (2021)",
                               "HashiCorp Certified: Terraform Associate (2020)"],
            "Talks and Writing": [
                "Talk: Zero-downtime PostgreSQL migrations, a regional Python meetup, 2024.",
                "Talk: Designing idempotent payment APIs, a backend engineering conference, 2023.",
                "Article: Event sourcing without the pain, company engineering blog, 2022.",
                "Article: Practical SLOs for small teams, company engineering blog, 2021.",
                "Workshop: Testing FastAPI applications with pytest, internal, 2020.",
                "Workshop: Docker for Python developers, internal, 2018.",
            ],
            "Additional Experience": [
                "Guest lecturer on backend engineering at a local engineering college (2022 - 2024).",
                "Mentor in a volunteer coding programme for school students (2019 - 2021).",
                "Reviewer for a regional Python conference programme committee (2023, 2024).",
                "Contributor to documentation of two open-source Python libraries (2020 - 2022).",
                "Organiser of the monthly company backend guild, 40 attendees on average (2021 - 2024).",
            ],
        },
    ),
    "pdf", "single",
    dict(
        cases=["very_long_cv", "three_pages"],
        purpose="Very long (3 page) CV for a senior engineer with 10+ years, many projects, talks and certificates. "
                "Tests long-document handling and context limits. Over-experienced relative to the JD's 3-6 years.",
        fit="strong", effect="none", github="all_match", linkedin_text=None,
        verifier="Parser must keep all three pages (no truncation of later sections like education). GitHub: the 6 "
                 "projects should be checked; ledger-core, kafka-replay-tool, pg-migrate-safe, slo-dashboard have URLs "
                 "that load. Experience over the JD range is a note, not a penalty by itself.",
    ),
)

# --- 20 very short (half page) ----------------------------------------------------------------------------------------
add(
    person(
        20, "Pooja", "Reddy",
        headline="Python Developer",
        location="Vijayawada, Andhra Pradesh",
        summary="Python developer, 1 year of experience.",
        skills={"Skills": "Python, Flask, MySQL, Git"},
        experience=[E("Junior Python Developer", "Brindlemoor Softworks", "Sep 2025 - Present", "Vijayawada",
                      ["Fix bugs in Flask applications."])],
        education=[Ed("B.Sc Computer Science", "Pellarin Engineering College", 2025, 2022)],
        order=["summary", "skills", "experience", "education"],
    ),
    "pdf", "single",
    dict(
        cases=["very_short_cv", "half_page"],
        purpose="Very short half-page CV with minimal detail.",
        fit="weak", effect="lower confidence only: no links", github="none", linkedin_text=None,
        verifier="No links to check. Extraction must still return name, email, skills and the single job; missing "
                 "details stay empty rather than being invented.",
    ),
)

# --- 21 LinkedIn mismatch ----------------------------------------------------------------------------------------------
h = handles(21, "Gaurav", "Malhotra")
add(
    person(
        21, "Gaurav", "Malhotra",
        headline="Senior Backend Engineer",
        location="Chandigarh",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Senior backend engineer with 9 years of experience in Python, PostgreSQL and AWS.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "FastAPI, Django, Celery",
            "Data": "PostgreSQL, Redis, Kafka",
            "DevOps": "Docker, Kubernetes, AWS, Terraform",
            "Testing": "pytest",
        },
        experience=[
            E("Senior Backend Engineer", "Quantrelle Vornix Systems", "Jun 2019 - Present", "Chandigarh",
              ["Lead engineer for the trade-reporting API (FastAPI, PostgreSQL).",
               "Own Kubernetes deployments and Terraform modules for the platform team.",
               "Mentor four engineers."]),
            E("Software Engineer", "Fennimore Quasar Soft", "Jul 2017 - May 2019", "Chandigarh",
              ["Developed Django services and Celery jobs for a retail client.",
               "Wrote pytest suites and Docker images."]),
        ],
        projects=[
            P("trade-report-kit", "Python, FastAPI", "Report generation toolkit.", work_url("trade-report-kit")),
        ],
        education=[Ed("B.Tech Computer Science", "Hollowmere Institute of Technology", 2017, 2013)],
    ),
    "pdf", "single",
    dict(
        cases=["linkedin_mismatch"],
        purpose="Strong CV whose LinkedIn fallback text differs in exactly three intended ways: graduation year 2019 "
                "instead of 2017, the current employer Quantrelle Vornix Systems is missing, and the Fennimore Quasar Soft "
                "title reads 'Software Developer' instead of 'Software Engineer'. Everything else is identical to the CV.",
        fit="strong", effect="LinkedIn mismatch flags (lower confidence; no automatic score cut)", github="all_match", linkedin_text="mismatch",
        linkedin=dict(grad_year=2019, omit_companies=["Quantrelle Vornix Systems"],
                      title_overrides={"Fennimore Quasar Soft": "Software Developer"}),
        verifier="With linkedin_texts/cv21_gaurav_malhotra.txt the LinkedIn comparison must flag exactly: (1) graduation "
                 "year CV 2017 vs LinkedIn 2019; (2) company 'Quantrelle Vornix Systems' (Senior Backend Engineer, "
                 "Jun 2019 - Present) on the CV but absent on LinkedIn; (3) title at Fennimore Quasar Soft 'Software "
                 "Engineer' vs 'Software Developer'. Skills, other company, dates and degree all match (the LinkedIn "
                 "headline repeats the CV headline). Flags go to evidence and lower confidence; the candidate is not "
                 "auto-rejected. GitHub: project original. See expected_linkedin_mismatches in manifest.json.",
    ),
)

# --- 22-26 ordinary mid and weak fits ---------------------------------------------------------------------------------------
h = handles(22, "Kavita", "Pillai")
add(
    person(
        22, "Kavita", "Pillai",
        headline="Django Developer",
        location="Thiruvananthapuram, Kerala",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Django developer with 3 years of experience in web applications and REST APIs.",
        skills={
            "Languages": "Python, SQL, JavaScript",
            "Frameworks": "Django, Django REST Framework",
            "Data": "MySQL, SQLite",
            "Tools": "Git, Postman",
            "Testing": "Django test framework",
        },
        experience=[
            E("Django Developer", "Zinnia Pixelforge Studio", "Jul 2023 - Present", "Thiruvananthapuram",
              ["Develop REST APIs and admin dashboards in Django.",
               "Write MySQL queries and fix production bugs."]),
        ],
        projects=[
            P("tutor-finder", "Python, Django, MySQL", "Marketplace for home tutors.", work_url("tutor-finder")),
            P("recipe-hub", "Python, Django", "Recipe sharing site.", NOT_FOUND_URL),
        ],
        education=[Ed("B.E. Computer Science", "Thornvale Institute of Engineering", 2023, 2019)],
    ),
    "pdf", "single",
    dict(
        cases=["ordinary_mid", "project_link_404"],
        purpose="Ordinary mid fit: Django and REST but MySQL (not PostgreSQL), no Docker, no testing framework beyond "
                "Django's. The recipe-hub project URL returns HTTP 404 and the project has no matching GitHub repo.",
        fit="medium", effect="unmatched-project penalty (recipe-hub has no repo) and dead URL penalty (recipe-hub URL returns HTTP 404)", github="partial",
        repos=[("tutor-finder", False), ("portfolio-site", False), ("dotfiles", False)],
        verifier="GitHub: tutor-finder found (original); recipe-hub has no matching repo -> flag. tutor-finder URL "
                 "loads. Missing PostgreSQL and Docker lowers the score.",
    ),
)

h = handles(23, "Mohit", "Agarwal")
add(
    person(
        23, "Mohit", "Agarwal",
        headline="Java Backend Developer (learning Python)",
        location="Delhi",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Backend developer with 5 years of experience in Java and Spring Boot, recently learning Python.",
        skills={
            "Languages": "Java, SQL, Python (beginner)",
            "Frameworks": "Spring Boot, Hibernate, Flask (basic)",
            "Data": "Oracle, PostgreSQL, Redis",
            "DevOps": "Docker, Jenkins, AWS (EC2)",
            "Testing": "JUnit, Mockito",
        },
        experience=[
            E("Java Developer", "Mossgrove Datavane Analytics", "Aug 2021 - Present", "Delhi",
              ["Build Spring Boot microservices for a reporting platform.",
               "Containerise services with Docker and maintain Jenkins pipelines."]),
        ],
        projects=[
            P("flask-todo-api", "Python, Flask", "Practice REST API in Flask.", work_url("flask-todo-api")),
            P("spring-bank-demo", "Java, Spring Boot", "Demo banking application."),
        ],
        education=[Ed("B.Tech Computer Science", "Marlowe-Vask University", 2021, 2017)],
    ),
    "docx", "plain",
    dict(
        cases=["ordinary_weak"],
        purpose="Weak fit: strong Java/Spring background, Python only at beginner level, no production Python.",
        fit="weak", effect="none", github="all_match", linkedin_text=None,
        verifier="GitHub: both projects exist as original repos (small). URL loads. Python skills claimed at "
                 "'beginner' should be reflected in a low score.",
    ),
)

h = handles(24, "Neha", "Bansal")
add(
    person(
        24, "Neha", "Bansal",
        headline="Frontend Developer",
        location="Faridabad, Haryana",
        links={"LinkedIn": h["linkedin"], "GitHub": h["github"]},
        summary="Frontend developer with 2 years of experience in React and TypeScript, with some Node.js APIs.",
        skills={
            "Languages": "JavaScript, TypeScript, HTML, CSS, Python (scripts)",
            "Frameworks": "React, Next.js, Express",
            "Data": "MongoDB, PostgreSQL (basic)",
            "Tools": "Git, Figma",
        },
        experience=[
            E("Frontend Developer", "Plumeria Cartwheel Retail Tech", "Jan 2025 - Present", "Faridabad",
              ["Build React components for an e-commerce storefront.",
               "Write small Express endpoints for the checkout page."]),
        ],
        projects=[
            P("shop-ui-kit", "React, TypeScript", "Reusable component library.", work_url("shop-ui-kit")),
            P("weather-dash", "React", "Weather dashboard."),
        ],
        education=[Ed("BCA", "Drenmoor University", 2024, 2021)],
    ),
    "pdf", "single",
    dict(
        cases=["ordinary_weak"],
        purpose="Weak fit for the backend JD: frontend engineer with only scripting-level Python.",
        fit="weak", effect="none", github="all_match", linkedin_text=None,
        verifier="GitHub: both projects original. URL loads. Score low because required backend skills "
                 "(Python frameworks, PostgreSQL, Docker) are missing.",
    ),
)

add(
    person(
        25, "Siddharth", "Rao",
        headline="QA Engineer (Automation)",
        location="Visakhapatnam, Andhra Pradesh",
        links={"LinkedIn": handles(25, "Siddharth", "Rao")["linkedin"]},
        summary="QA automation engineer with 4 years of experience writing Python test scripts and API tests.",
        skills={
            "Languages": "Python, SQL, Bash",
            "Testing": "pytest, Selenium, Postman, REST Assured (basic)",
            "Tools": "Jenkins, Git, JIRA, Docker (basic)",
            "Data": "PostgreSQL (queries only)",
        },
        experience=[
            E("QA Automation Engineer", "Tarnwick Pinecrest Systems", "Aug 2022 - Present", "Visakhapatnam",
              ["Build pytest and Selenium suites for web and API testing.",
               "Maintain Jenkins jobs that run regression tests nightly."]),
        ],
        education=[Ed("B.Tech Electronics and Communication", "Pellarin Engineering College", 2022, 2018)],
    ),
    "docx", "plain",
    dict(
        cases=["ordinary_weak"],
        purpose="Weak fit: QA automation with Python and pytest but no backend development.",
        fit="weak", effect="lower confidence only: no GitHub", github="none", linkedin_text=None,
        verifier="No GitHub or projects. LinkedIn URL present (fake handle; fetch fails). Score low-to-mid: pytest "
                 "and Python are relevant, backend development experience is absent.",
    ),
)

h = handles(26, "Aditi", "Saxena")
add(
    person(
        26, "Aditi", "Saxena",
        headline="Software Engineer - Python",
        location="Bhubaneswar, Odisha",
        links={"GitHub": h["github"], "LinkedIn": h["linkedin"]},
        summary="Python engineer with 3 years of experience in Flask services on AWS.",
        skills={
            "Languages": "Python, SQL",
            "Frameworks": "Flask, FastAPI (basic), SQLAlchemy",
            "Data": "PostgreSQL, Redis",
            "DevOps": "AWS (EC2, S3, RDS), Docker (basic)",
            "Testing": "pytest",
        },
        experience=[
            E("Software Engineer", "Wrenfield Medilume Health Tech", "Jul 2023 - Present", "Bhubaneswar",
              ["Maintain Flask REST services backed by PostgreSQL on AWS RDS.",
               "Wrote pytest tests and a Dockerfile for one service."]),
        ],
        projects=[
            P("appointment-reminder", "Python, Flask, Celery", "SMS reminder service.",
              work_url("appointment-reminder")),
        ],
        education=[Ed("B.E. Information Technology", "Marlowe-Vask University", 2023, 2019)],
    ),
    "docx", "plain",
    dict(
        cases=["ordinary_mid"],
        purpose="Ordinary mid fit: 3 years, Flask rather than FastAPI/Django, PostgreSQL and AWS present.",
        fit="medium", effect="none", github="all_match", linkedin_text=None,
        verifier="GitHub: project original; URL loads. Slightly junior for 3-6 years and Flask-only, so a mid score.",
    ),
)

# ---------------------------------------------------------------------------
# LinkedIn fallback texts (what a recruiter would paste)
#
# Generated from the CV data so they cannot drift from it. A CV's meta["linkedin"] dict lists the ONLY intended
# differences: omit_skills, omit_companies, title_overrides {company: title}, grad_year.
# An empty dict means a genuine match. The same dict feeds the manifest lists
# expected_linkedin_mismatches / expected_missing_on_linkedin.
# ---------------------------------------------------------------------------

SKILL_QUALIFIERS = {"basic", "beginner", "learning", "queries only"}


def skill_tokens(cv) -> list[str]:
    """Flatten the skills dict into single skill names ('AWS (EC2, S3)' -> AWS, EC2, S3)."""
    out: list[str] = []
    for text in cv["skills"].values():
        items, buf, depth = [], "", 0
        for ch in text:
            depth += (ch == "(") - (ch == ")")
            if ch == "," and depth == 0:
                items.append(buf)
                buf = ""
            else:
                buf += ch
        items.append(buf)
        for item in items:
            m = re.match(r"\s*([^(]+?)\s*(?:\((.*)\))?\s*$", item)
            out.append(m.group(1))
            if m.group(2) and m.group(2).strip().lower() not in SKILL_QUALIFIERS:
                out.extend(x.strip() for x in m.group(2).split(","))
    return list(dict.fromkeys(out))


def linkedin_spec(cv):
    return cv["meta"].get("linkedin")


def linkedin_text(cv) -> str:
    spec = linkedin_spec(cv)
    omit_skills = set(spec.get("omit_skills", []))
    omit_companies = set(spec.get("omit_companies", []))
    titles = spec.get("title_overrides", {})
    lines = [cv["name"], cv["headline"], cv["location"], "", "About", cv["summary"], "", "Experience"]
    for e in cv["experience"]:
        if e["company"] in omit_companies:
            continue
        lines += [titles.get(e["company"], e["title"]), f"{e['company']} - Full-time", e["period"], e["loc"], ""]
    lines.append("Education")
    for i, ed in enumerate(cv["education"]):
        end = spec.get("grad_year", ed["year"]) if i == 0 else ed["year"]
        lines += [ed["inst"], ed["degree"], f"{ed['start']} - {end}", ""]
    lines += ["Skills", ", ".join(t for t in skill_tokens(cv) if t not in omit_skills), ""]
    certs = cv["extras"].get("Certifications")
    if certs:
        lines += ["Licenses and certifications"] + certs + [""]
    return "\n".join(lines)


def linkedin_expectations(cv):
    """(expected_linkedin_mismatches, expected_missing_on_linkedin) derived from the spec."""
    spec = linkedin_spec(cv)
    mismatches, missing = [], []
    if "grad_year" in spec:
        mismatches.append({"field": "graduation_year", "cv_value": cv["education"][0]["year"],
                           "linkedin_value": spec["grad_year"]})
    for company, title in spec.get("title_overrides", {}).items():
        cv_title = next(e["title"] for e in cv["experience"] if e["company"] == company)
        mismatches.append({"field": "job_title", "company": company, "cv_value": cv_title, "linkedin_value": title})
    for company in spec.get("omit_companies", []):
        missing.append({"field": "company", "value": company})
    for skill in spec.get("omit_skills", []):
        missing.append({"field": "skill", "value": skill})
    return mismatches, missing


# ---------------------------------------------------------------------------
# Section building (format independent)
# ---------------------------------------------------------------------------


def contact_lines(cv):
    return [x for x in (cv["email"], cv["phone"], cv["location"]) if x]


def display_url(cv, url):
    return re.sub(r"^https?://(www\.)?", "", url) if cv["strip_scheme"] else url


def link_items(cv):
    return [{"k": "link", "label": lbl, "url": url} for lbl, url in cv["links"].items()]


def sections(cv):
    """Return dict heading -> list of items, keyed by logical section name."""
    out = {}
    if cv["summary"]:
        out["summary"] = ("SUMMARY", [{"k": "line", "text": cv["summary"]}])
    if cv["skills"]:
        out["skills"] = ("SKILLS", [{"k": "kv", "key": k, "text": v} for k, v in cv["skills"].items()])
    if cv["experience"]:
        out["experience"] = ("EXPERIENCE", [
            {"k": "entry", "head": f"{e['title']}, {e['company']}", "sub": e["loc"], "aside": e["period"],
             "bullets": e["bullets"], "links": []}
            for e in cv["experience"]])
    if cv["projects"]:
        items = []
        for p in cv["projects"]:
            links = []
            if p["url"]:
                links = [("Live demo" if cv["link_mode"] == "annot" else "Live", p["url"])]
            items.append({"k": "entry", "head": p["name"], "sub": f"Tech: {p['tech']}", "aside": "",
                          "bullets": [p["desc"]], "links": links})
        out["projects"] = ("PROJECTS", items)
    if cv["education"]:
        out["education"] = ("EDUCATION", [
            {"k": "entry", "head": e["degree"], "sub": e["inst"],
             "aside": f"{e['start']} - {e['year']}" if e["start"] != e["year"] else str(e["year"]),
             "bullets": [], "links": []} for e in cv["education"]])
    return out


def extra_sections(cv):
    return [(h.upper(), [{"k": "line", "text": t} for t in lines]) for h, lines in cv["extras"].items()]


def ordered_sections(cv):
    secs = sections(cv)
    result = []
    for key in cv["order"]:
        if key == "extras":
            result.extend(extra_sections(cv))
        elif key in secs:
            result.append(secs[key])
    return result


# ---------------------------------------------------------------------------
# PDF rendering (reportlab)
# ---------------------------------------------------------------------------

DARK = colors.HexColor("#1f2933")
GREY = colors.HexColor("#52606d")
LINK = colors.HexColor("#1a4fb4")


def styles(small=False, base=None):
    base = base or (8.5 if small else 10)
    return {
        "name": ParagraphStyle("name", fontName="Helvetica-Bold", fontSize=20 if not small else 17, leading=24, textColor=DARK),
        "head": ParagraphStyle("head", fontName="Helvetica", fontSize=11, leading=14, textColor=GREY, spaceAfter=4),
        "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=base + 1, leading=base + 4, textColor=DARK,
                            spaceBefore=8, spaceAfter=1),
        "p": ParagraphStyle("p", fontName="Helvetica", fontSize=base, leading=base + 3.2),
        "b": ParagraphStyle("b", fontName="Helvetica", fontSize=base, leading=base + 3.2, leftIndent=12, bulletIndent=2),
        "entry": ParagraphStyle("entry", fontName="Helvetica-Bold", fontSize=base, leading=base + 3.5, spaceBefore=3),
        "sub": ParagraphStyle("sub", fontName="Helvetica-Oblique", fontSize=base - 0.5, leading=base + 2.5, textColor=GREY),
    }


def link_html(cv, label, url):
    if cv["link_mode"] == "annot":
        return f'<a href="{escape(url)}" color="#1a4fb4">{escape(label)}</a>'
    return f"{escape(label)}: {escape(display_url(cv, url))}"


def pdf_items(cv, items, st):
    flow = []
    for it in items:
        k = it["k"]
        if k == "line":
            flow.append(Paragraph(escape(it["text"]), st["p"]))
        elif k == "kv":
            flow.append(Paragraph(f"<b>{escape(it['key'])}:</b> {escape(it['text'])}", st["p"]))
        elif k == "link":
            flow.append(Paragraph(link_html(cv, it["label"], it["url"]), st["p"]))
        elif k == "entry":
            aside = f" <font color='#52606d' size='8'>| {escape(it['aside'])}</font>" if it["aside"] else ""
            flow.append(Paragraph(escape(it["head"]) + aside, st["entry"]))
            if it["sub"]:
                flow.append(Paragraph(escape(it["sub"]), st["sub"]))
            for b in it["bullets"]:
                flow.append(Paragraph(escape(b), st["b"], bulletText="\u2022"))
            for lbl, url in it["links"]:
                flow.append(Paragraph(link_html(cv, lbl, url), st["b"]))
    return flow


def pdf_heading(text, st):
    return [Paragraph(text, st["h"]), HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#9aa5b1"), spaceAfter=3)]


def build_single_pdf(cv, target):
    st = styles(base=cv.get("font_size"))
    doc = SimpleDocTemplate(target, pagesize=A4, leftMargin=42, rightMargin=42, topMargin=38, bottomMargin=38,
                            title=f"CV {cv['name']}", author=cv["name"], invariant=1)
    flow = [Paragraph(escape(cv["name"]), st["name"])]
    if cv["headline"]:
        flow.append(Paragraph(escape(cv["headline"]), st["head"]))
    flow.append(Paragraph(escape(" | ".join(contact_lines(cv))), st["p"]))
    flow.extend(pdf_items(cv, link_items(cv), st))
    for heading, items in ordered_sections(cv):
        flow.extend(pdf_heading(escape(heading), st))
        flow.extend(pdf_items(cv, items, st))
    doc.build(flow)


def build_two_col_pdf(cv, target):
    st = styles()
    ss = styles(small=True)
    w, h = A4
    side_w = 195

    def bg(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#e4e7eb"))
        canvas.rect(0, 0, side_w + 14, h, stroke=0, fill=1)
        canvas.restoreState()

    doc = BaseDocTemplate(target, pagesize=A4, title=f"CV {cv['name']}", author=cv["name"], invariant=1)
    left = Frame(14, 20, side_w - 14, h - 40, id="left", leftPadding=4, rightPadding=4)
    right = Frame(side_w + 30, 20, w - side_w - 50, h - 40, id="right")
    doc.addPageTemplates([PageTemplate(id="two", frames=[left, right], onPage=bg)])
    secs = {k: v for k, v in sections(cv).items()}
    flow = []
    flow += pdf_heading("CONTACT", ss)
    flow += [Paragraph(escape(x), ss["p"]) for x in contact_lines(cv)]
    flow += pdf_heading("LINKS", ss)
    flow += pdf_items(cv, link_items(cv), ss)
    flow += pdf_heading("SKILLS", ss)
    for it in secs["skills"][1]:
        flow.append(Paragraph(f"<b>{escape(it['key'])}</b><br/>{escape(it['text'])}", ss["p"]))
        flow.append(Spacer(1, 3))
    flow += pdf_heading("EDUCATION", ss)
    flow += pdf_items(cv, secs["education"][1], ss)
    for heading, items in extra_sections(cv):
        flow += pdf_heading(escape(heading), ss)
        flow += pdf_items(cv, items, ss)
    flow.append(FrameBreak())
    flow.append(Paragraph(escape(cv["name"]), st["name"]))
    flow.append(Paragraph(escape(cv["headline"]), st["head"]))
    for key in ("summary", "experience", "projects"):
        if key in secs:
            flow += pdf_heading(escape(secs[key][0]), st)
            flow += pdf_items(cv, secs[key][1], st)
    doc.build(flow)


def build_image_pdf(cv, target):
    """Rasterise the CV and place the image in a PDF with no text layer.

    PyMuPDF only rasterises; the output PDF is written by reportlab with invariant=1 so the bytes are stable.
    """
    buf = io.BytesIO()
    build_single_pdf(cv, buf)
    with fitz.open(stream=buf.getvalue(), filetype="pdf") as src:
        pages = [(pg.rect.width, pg.rect.height, pg.get_pixmap(dpi=110).tobytes("png")) for pg in src]
    c = rl_canvas.Canvas(target, pagesize=(pages[0][0], pages[0][1]), invariant=1)
    c.setTitle(f"Scan {cv['name']}")
    c.setAuthor("")
    for w, h, png in pages:
        c.setPageSize((w, h))
        c.drawImage(ImageReader(io.BytesIO(png)), 0, 0, width=w, height=h)
        c.showPage()
    c.save()


def normalize_zip(path: str) -> None:
    """Rewrite a .docx with fixed entry timestamps so the bytes are reproducible."""
    with zipfile.ZipFile(path) as zin:
        items = [(i.filename, zin.read(i.filename)) for i in zin.infolist()]
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in items:
            zi = zipfile.ZipInfo(name, date_time=FIXED_DT.timetuple()[:6])
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zout.writestr(zi, data)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# DOCX rendering (python-docx)
# ---------------------------------------------------------------------------


def new_doc(cv):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    cp = doc.core_properties
    cp.author = cv["name"]
    cp.title = f"CV {cv['name']}"
    cp.created = FIXED_DT
    cp.modified = FIXED_DT
    cp.last_modified_by = cv["name"]
    cp.revision = 1
    cp.last_printed = FIXED_DT
    return doc


def doc_link_text(cv, label, url):
    return f"{label}: {url}"


def write_items_docx(doc, cv, items):
    for it in items:
        k = it["k"]
        if k == "line":
            doc.add_paragraph(it["text"])
        elif k == "kv":
            p = doc.add_paragraph()
            p.add_run(f"{it['key']}: ").bold = True
            p.add_run(it["text"])
        elif k == "link":
            doc.add_paragraph(doc_link_text(cv, it["label"], it["url"]))
        elif k == "entry":
            p = doc.add_paragraph()
            p.add_run(it["head"]).bold = True
            if it["aside"]:
                p.add_run(f"  |  {it['aside']}")
            if it["sub"]:
                doc.add_paragraph().add_run(it["sub"]).italic = True
            for b in it["bullets"]:
                doc.add_paragraph(b, style="List Bullet")
            for lbl, url in it["links"]:
                doc.add_paragraph(doc_link_text(cv, lbl, url), style="List Bullet")


def build_plain_docx(cv, target):
    doc = new_doc(cv)
    p = doc.add_paragraph()
    r = p.add_run(cv["name"])
    r.bold = True
    r.font.size = Pt(20)
    if cv["headline"]:
        doc.add_paragraph(cv["headline"])
    doc.add_paragraph(" | ".join(contact_lines(cv)))
    write_items_docx(doc, cv, link_items(cv))
    for heading, items in ordered_sections(cv):
        doc.add_heading(heading.title(), level=2)
        write_items_docx(doc, cv, items)
    doc.save(target)


def cell_write(cell, lines, bold_first=False):
    cell.text = ""
    first = True
    for i, text in enumerate(lines):
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        run = p.add_run(text)
        if bold_first and i == 0:
            run.bold = True


def build_tables_docx(cv, target):
    """All content lives in tables; the body has no ordinary paragraphs with text."""
    doc = new_doc(cv)
    top = doc.add_table(rows=1, cols=2)
    top.style = "Table Grid"
    cell_write(top.cell(0, 0), [cv["name"], cv["headline"]], bold_first=True)
    cell_write(top.cell(0, 1), contact_lines(cv) + [f"{lbl}: {url}" for lbl, url in cv["links"].items()])
    secs = sections(cv)
    for key in ("summary", "skills", "experience", "projects", "education"):
        if key not in secs:
            continue
        heading, items = secs[key]
        doc.add_paragraph()  # empty spacer paragraph (no text)
        t = doc.add_table(rows=1, cols=2)
        t.style = "Table Grid"
        merged = t.cell(0, 0).merge(t.cell(0, 1))
        cell_write(merged, [heading], bold_first=True)
        for it in items:
            row = t.add_row()
            if it["k"] == "line":
                m = row.cells[0].merge(row.cells[1])
                cell_write(m, [it["text"]])
            elif it["k"] == "kv":
                cell_write(row.cells[0], [it["key"]], bold_first=True)
                cell_write(row.cells[1], [it["text"]])
            elif it["k"] == "entry":
                cell_write(row.cells[0], [it["aside"] or "-"])
                lines = [it["head"]] + ([it["sub"]] if it["sub"] else []) + it["bullets"] + \
                        [f"{lbl}: {url}" for lbl, url in it["links"]]
                cell_write(row.cells[1], lines, bold_first=True)
    for heading, items in extra_sections(cv):
        doc.add_paragraph()
        t = doc.add_table(rows=1, cols=1)
        t.style = "Table Grid"
        cell_write(t.cell(0, 0), [heading] + [i["text"] for i in items], bold_first=True)
    doc.save(target)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def project_url_states(cv):
    states = {}
    for p in cv["projects"]:
        if p["url"]:
            if ".invalid" in p["url"]:
                states[p["url"]] = "broken_dns"
            elif p["url"] == NOT_FOUND_URL:
                states[p["url"]] = "broken_http_404"
            else:
                states[p["url"]] = "loads_generic_page"
    return states


def mock_repos(cv):
    meta = cv["meta"]
    if "repos" in meta:
        return [{"name": n, "fork": f} for n, f in meta["repos"]]
    if "GitHub" not in cv["links"]:
        return None
    repos = [{"name": p["name"], "fork": False} for p in cv["projects"]]
    repos += [{"name": "dotfiles", "fork": False}, {"name": "learning-notes", "fork": False}]
    return repos


def manifest_entry(cv, filename, pages):
    meta = cv["meta"]
    links = cv["links"]
    entry = {
        "file": filename,
        "format": cv["fmt"],
        "layout": cv["layout"],
        "pages": pages,
        "candidate_name": cv["name"],
        "email": cv["email"],
        "cases": meta["cases"],
        "purpose": meta["purpose"],
        "expected_fit": meta["fit"],
        "expected_verification_effect": meta["effect"],
        "scorable": meta.get("scorable", True),
        "graduation_year": cv["education"][0]["year"] if cv["education"] else None,
        "links_present": {
            "github": links.get("GitHub"),
            "linkedin": links.get("LinkedIn"),
            "portfolio": links.get("Portfolio"),
            "project_urls": project_url_states(cv),
            "presentation": ("none" if not (links or project_url_states(cv)) else
                             "annotation_only" if cv["link_mode"] == "annot" else
                             "inside_image_only" if cv["layout"] == "image" else "printed"),
        },
        "github_scenario": meta["github"],
        "mock_github_repos": mock_repos(cv),
        "linkedin_text_file": f"linkedin_texts/{cv['stem']}.txt" if linkedin_spec(cv) is not None else None,
        "linkedin_text_expectation": meta.get("linkedin_text"),
        "expected_verifier_behaviour": meta["verifier"],
    }
    if linkedin_spec(cv) is not None:
        mismatches, missing = linkedin_expectations(cv)
        entry["cv_skills"] = skill_tokens(cv)
        entry["cv_experience"] = [{"company": e["company"], "title": e["title"], "period": e["period"]}
                                  for e in cv["experience"]]
        entry["cv_education"] = [{"institution": e["inst"], "degree": e["degree"], "start": e["start"], "end": e["year"]}
                                 for e in cv["education"]]
        entry["expected_linkedin_mismatches"] = mismatches
        entry["expected_missing_on_linkedin"] = missing
    return entry


def links_summary(e):
    lp = e["links_present"]
    bits = []
    if lp["github"]:
        bits.append("GitHub")
    if lp["linkedin"]:
        bits.append("LinkedIn")
    if lp["portfolio"]:
        bits.append("Portfolio")
    if lp["project_urls"]:
        broken = sum(1 for v in lp["project_urls"].values() if v.startswith("broken"))
        total = len(lp["project_urls"])
        bits.append(f"{total} project URL(s)" + (f" ({broken} broken)" if broken else ""))
    text = ", ".join(bits) if bits else "none"
    if lp["presentation"] == "annotation_only":
        text += " [annotation only, URLs not printed]"
    return text


FIT_RUBRIC = (
    "expected_fit is the CV-vs-JD fit only, judged from the CV text as of Dec 2026 and independent of any "
    "verification result. Count the core JD skills the CV shows at working level (not marked basic/beginner/"
    "learning) in its skills or experience: (1) Python, (2) FastAPI or Django, (3) PostgreSQL, (4) Docker, "
    "(5) automated testing (pytest or similar). Relevant years = years of professional backend development in "
    "Python from the CV dates. strong = at least 4 core skills AND at least 3 relevant years. medium = at least "
    "3 core skills AND at least 1 relevant year (and not strong). weak = anything else (under 1 relevant year, "
    "fewer than 3 core skills, or no professional Python backend experience). Being over-experienced (more than "
    "6 years) is not penalised by this rubric. Image-only files are 'unscorable (image-only)'. Keyword lists "
    "without supporting experience do not count."
)

PROJECT_URL_STATUS = {
    "loads_generic_page": "https://example.com/#<slug>: HTTP 200, renders the generic Example Domain page. The page "
                          "cannot exercise the 'site matches what the CV says' check, so the expected verifier status "
                          "is 'loads; may flag mismatch'.",
    "broken_dns": "*.invalid never resolves: expected status 'unreachable (DNS error)'.",
    "broken_http_404": "https://example.com/projects/does-not-exist: the host answers with HTTP 404 and an error page: "
                       "expected status 'error page (HTTP 404)'.",
}


def md_cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def write_manifest_md(entries, path: Path):
    lines = [
        "# Sample CV manifest",
        "",
        "Generated by `scripts/make_sample_cvs.py` (do not edit by hand; edit the script and re-run).",
        "Machine-readable version: `manifest.json`. Fit is relative to `data/sample_jds/backend_python_engineer.txt`.",
        "",
        "## Fit rubric",
        "",
        FIT_RUBRIC,
        "",
        "`expected_verification_effect` records what the link checks should do to the result (for example a fork or "
        "dead-URL penalty). It is separate from `expected_fit`.",
        "",
        "## Notes for test authors",
        "",
        "- All people, companies, institutions and emails are fictional. Emails use `@example.com`.",
        "- GitHub and LinkedIn handles look like `fake-cv-<name>-<nnnn>` and do not exist. A live GitHub API call "
        "returns 404 and a live LinkedIn fetch fails. Verifier tests should mock them. `mock_github_repos` in "
        "`manifest.json` gives the repo list a GitHub mock should return for each candidate "
        "(`fork: true` means the repo is a fork).",
        "- Project URL states in `links_present.project_urls`: `loads_generic_page` = " + PROJECT_URL_STATUS["loads_generic_page"]
        + " `broken_dns` = " + PROJECT_URL_STATUS["broken_dns"] + " `broken_http_404` = "
        + PROJECT_URL_STATUS["broken_http_404"] + " (example.com paths without a fragment return 404.)",
        "- `scorable: false` means the file cannot be read as text (image-only PDF); its fit is 'unscorable "
        "(image-only)'.",
        "- `linkedin_texts/<cv-stem>.txt` hold pasted LinkedIn profile text for the paste/upload fallback path. They are "
        "generated from the CV data; the only differences are the ones listed in `expected_linkedin_mismatches` and "
        "`expected_missing_on_linkedin` in `manifest.json`: cv01 none (genuine match); cv03 skills SQL, Kafka and "
        "Hypothesis missing; cv21 graduation year 2017 vs 2019, company Quantrelle Vornix Systems missing, and the "
        "Fennimore Quasar Soft title 'Software Engineer' vs 'Software Developer'.",
        "- cv03 is a two-column PDF: default text extraction returns the sidebar block before the main-column block "
        "(not interleaved); interleaving only happens with `sort=True` or layout extraction.",
        "- cv05 and cv22 also carry an HTTP 404 project URL (error page, not a DNS failure).",
        "- Fit labels are as of Dec 2026; experience totals are not asserted in this file for CVs that end in 'Present'.",
        "",
        f"Total: {len(entries)} CVs "
        f"({sum(e['format'] == 'pdf' for e in entries)} PDF, {sum(e['format'] == 'docx' for e in entries)} DOCX).",
        "",
        "| File | Format | Candidate | Case / purpose | Expected fit | Expected verification effect | Links present | Expected verifier behaviour |",
        "|------|--------|-----------|----------------|--------------|------------------------------|---------------|-----------------------------|",
    ]
    for e in entries:
        fmt = e["format"].upper() + f" ({e['layout']})"
        fit = e["expected_fit"]
        case = f"**{', '.join(e['cases'])}**: {e['purpose']}"
        lines.append("| " + " | ".join(md_cell(x) for x in [
            f"`{e['file']}`", fmt, e["candidate_name"], case, fit, e["expected_verification_effect"],
            links_summary(e), e["expected_verifier_behaviour"],
        ]) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def render(cv, out_dir: Path):
    ext = "pdf" if cv["fmt"] == "pdf" else "docx"
    path = out_dir / f"{cv['stem']}.{ext}"
    layout = cv["layout"]
    if cv["fmt"] == "pdf":
        {"single": build_single_pdf, "two_col": build_two_col_pdf, "image": build_image_pdf}[layout](cv, str(path))
    else:
        {"plain": build_plain_docx, "tables": build_tables_docx}[layout](cv, str(path))
        normalize_zip(str(path))
    return path


def main(out_dir: Path | str = DEFAULT_OUT) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "linkedin_texts").mkdir(exist_ok=True)
    # remove stale generated files so the folder always matches the manifest
    for old in list(out_dir.glob("*.pdf")) + list(out_dir.glob("*.docx")):
        old.unlink()
    for old in (out_dir / "linkedin_texts").glob("*.txt"):
        old.unlink()
    entries = []
    for cv in sorted(CVS, key=lambda c: c["idx"]):
        path = render(cv, out_dir)
        pages = None
        if cv["fmt"] == "pdf":
            with fitz.open(path) as d:
                pages = d.page_count
        entries.append(manifest_entry(cv, path.name, pages))
    for cv in CVS:
        if linkedin_spec(cv) is not None:
            (out_dir / "linkedin_texts" / f"{cv['stem']}.txt").write_text(linkedin_text(cv) + "\n", encoding="utf-8")
    manifest = {
        "jd_reference": "data/sample_jds/backend_python_engineer.txt",
        "generator": "scripts/make_sample_cvs.py",
        "reference_date": "2026-12",
        "fit_rubric": FIT_RUBRIC,
        "project_url_status": PROJECT_URL_STATUS,
        "count": len(entries),
        "cvs": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_manifest_md(entries, out_dir / "MANIFEST.md")
    return entries


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output directory (default: data/sample_cvs)")
    args = ap.parse_args()
    result = main(args.out)
    print(f"Wrote {len(result)} CVs to {args.out}")
    sys.exit(0)
