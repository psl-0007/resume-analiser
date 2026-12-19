# AI HR Recruiter Agent: Build Plan

## Goal

Build an AI-powered HR agent that helps a recruiter in two ways:

1. **Analyse a batch of CVs** against a Job Description (JD) and surface the most promising candidates in a simple table with a score.
2. **Create a job posting** from a JD and recommend the best platform to post it on.

The recruiter's real pain is volume (too many resumes) and trust (they need to know *why* someone was picked). Design around that.

---

## Entry Point

The app starts by asking the user what they want to do:

- **Upload CVs for analysis**
- **Create Job Posting**

---

## Feature 1: Upload CVs for Analysis (core feature)

### Inputs
- A job description (JD) from the recruiter
- A batch of CVs (PDF / DOCX)

### Tasks the agent must perform

1. **Analyse each CV by comparing it against the JD.**
2. **Extract the key details from each CV:**
   - Skills
   - Experience
   - GitHub link (if provided)
   - Project URL links (if provided)
   - LinkedIn link (if provided)
3. **Actually open every link that is provided and check the projects:**
   - **Live project URLs:** the agent opens each URL in a real browser (headless), not just a status check, and verifies:
     - Does it load, or is it a dead link / error page / blank page?
     - Is it actually working (main page renders, no obvious errors, key features respond)?
     - Does the site match what the CV says the project is?
   - **GitHub:** the agent opens the candidate's GitHub profile and checks:
     - Is each project listed on the CV actually present in their repositories, or is it only written on the CV?
     - If it is present: is it the candidate's own work (not just a fork)?
     - Flag every CV project that has no matching repo.
   - Record the evidence for each check (what was opened, what was found) so the recruiter can see it.
4. **Open LinkedIn (if provided) and match it against the CV:**
   - The agent opens the LinkedIn profile URL and reads the information on it.
   - Match it with the CV: name, job titles, companies, dates, skills, education, graduation year.
   - Flag mismatches and anything on the CV that does not appear on LinkedIn.
   - This is a required feature. If opening LinkedIn fails (login wall, blocked, not found, timeout), report the failure to the recruiter with the reason and mark LinkedIn as "could not be verified". Never guess or invent profile details.
5. **Create a results table** with one row per candidate and separate columns:

   | Name | Email | LinkedIn | GitHub | Skills | Qualification | Graduation Year | Experience | Score /10 |
   |------|-------|----------|--------|--------|---------------|-----------------|------------|-----------|

6. **Give a final score out of 10** for each candidate.

### Output
The final output is **one simple, structured table** listing the candidates:

- One row per candidate.
- Columns show only the information asked for (Name, Email, LinkedIn, GitHub, Skills, Qualification, Graduation Year, Experience).
- The **last column is the score out of 10** given by the agent.
- Nothing else is shown in the main output: no extra sections, long explanations or decoration.

The recruiter should be able to see at a glance: these are the candidates, this is the information found for each, and this is the score the agent gave.

---

## Feature 2: Create Job Posting

### Input
- A job description (JD)

### Tasks the agent must perform

1. **Extract from the JD:**
   - Job title
   - Company name
   - Employment type
   - Experience required
   - Salary range (and any other relevant details)
2. **Write the "About the Company" section** by finding details about the company online.
3. **Write the remaining sections, based on the JD:**
   - Required skills
   - Qualification
   - Application process
4. **Recommend the best platform** to post the job on.

### Output
- A ready-to-publish job posting
- A recommended platform, with a short reason

---

## Suggested Architecture

> These are suggestions. Change them if you prefer something else.

- **Language / backend:** Python (FastAPI)
- **Frontend:** Streamlit (fastest to demo) or a simple web UI
- **CV parsing:** PyMuPDF / pdfplumber for PDF, python-docx for DOCX
- **LLM:** a free LLM API such as OpenRouter (which offers several free models), or any other free API. Ask the model for structured JSON output with a fixed schema per candidate. Free models differ in quality and rate limits, so validate the JSON that comes back, retry when it is malformed, and keep the model name in a config file so it is easy to swap.
- **GitHub checks:** GitHub REST API (list repos, match them to CV projects, fork or original)
- **Live URL checks:** a headless browser (Playwright) to actually open each URL, confirm it renders and works, and take a screenshot as evidence
- **LinkedIn checks:** open the profile with the headless browser and extract the visible details; if it fails, report the failure to the recruiter and offer pasted text or a LinkedIn PDF export as a fallback
- **Web lookup for company info:** web search tool
- **Database:** a free, prebuilt hosted database such as Supabase (free tier, Postgres-based, with a ready-made Python client). Any other free option is fine too. Use it to store candidates, scores, job postings and the logs of link checks (URL, result, error).
- **Output:** a single simple on-screen table (candidate information columns, with the score out of 10 as the last column)

### Suggested structure

```
hr-recruiter-agent/
├── plan.md
├── app.py                  # entry point (choose: analyse CVs / create posting)
├── agents/
│   ├── cv_analyzer.py      # parse, compare with JD, score
│   ├── verifier.py         # GitHub, project URL, LinkedIn checks
│   └── job_poster.py       # posting generator and platform recommendation
├── utils/
│   ├── parser.py           # PDF / DOCX text extraction
│   └── schemas.py          # candidate and JD data models
├── data/sample_cvs/        # fake CVs for testing
└── requirements.txt
```

---

## Important Notes and Caveats

- **Opening LinkedIn URLs and checking the details is a required feature of the agent.** The agent must open every LinkedIn URL provided, read the details on the profile, and compare them with the CV. LinkedIn often shows a login wall to automated browsers, so this step can fail. The agent must handle failure like this:
  - **Report it to the recruiter.** Show a clear message for that candidate, such as "LinkedIn check failed: login wall / page blocked / profile not found / timed out", along with the URL that was tried.
  - **Never guess or invent** profile details when the check fails. Mark LinkedIn as "could not be verified" in the results table and lower the confidence of the score, not the candidate's score itself.
  - **Offer a fallback** after reporting: the recruiter can paste the profile text or upload the LinkedIn PDF export, and the agent then runs the same comparison against the CV.
  - **Log every attempt** (URL, result, error) so failures can be debugged and the approach improved (for example, an authenticated session or a different fetch method).
- **GitHub and live project URLs are easy to open and verify** (GitHub API plus a headless browser), so build these first.
- **Respect rate limits and be safe when opening links.** Use a timeout for every page, and run the browser in a sandbox, since candidate-provided URLs are untrusted.
- **Handle missing data gracefully.** GitHub, project URLs and LinkedIn are all "if provided." A missing link should lower confidence, not crash the pipeline.
- **Keep the main output simple, but keep the evidence.** The results table shows only the requested columns and the score. Store the reasons and the evidence behind each score (what was checked, what was found) in the logs, so they can be looked up if the recruiter questions a score.
- **A human makes the final decision.** The agent lists and scores candidates. It does not reject candidates on its own.

---

## Build Order

1. Project setup and the entry screen (choose a feature).
2. CV parsing: extract text and structured fields from PDF/DOCX.
3. JD vs CV comparison with an LLM, returning structured JSON and a score out of 10.
4. Results table: simple, structured, all columns above with the score out of 10 as the last column.
5. GitHub verification (CV projects vs actual repos) and live URL checks (open, working), added into the score.
6. LinkedIn: open the URL and match the details against the CV, report any failure to the recruiter, and add the paste/upload fallback.
7. Job posting generator (extract JD fields, company research, full posting).
8. Platform recommendation.
9. Testing with 20-30 fake CVs, including tricky cases (keyword-stuffed weak CV, strong CV with unusual format, broken project link).

---

## Phase 2 Ideas (after the basics work)

- **Editable rubric:** turn the JD into must-have / nice-to-have skills with weights that the recruiter can edit before screening.
- **Tiers:** Top picks / Maybe / Rejected, with a one-line reason for each.
- **Fairness mode:** hide name, gender, photo and college name before scoring.
- **Side-by-side comparison** of the top 3-5 candidates.
- **Tailored interview questions** for each candidate based on their gaps.
- **Platform-specific versions** of the job posting (short LinkedIn post, full Naukri listing, and so on).
