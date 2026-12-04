# 01 — Project Structure, `uv`, and Configuration

## 1. Flat Layout vs. `src/` Layout

Python projects generally follow one of two folder layouts:

- **Flat layout**: Your package lives directly at the repo root (`app/`).
- **`src/` layout**: Your package lives inside a `src/` directory (`src/app/`).

### Why does `src/` exist?
Python automatically adds your current working directory (`.`) to `sys.path`.
- In a **flat layout**, running `python` or `pytest` from the repo root imports the raw `app/` folder from disk instead of the installed package inside `.venv`. That can hide packaging bugs and causes `ModuleNotFoundError` headaches when running scripts in `scripts/` or `tests/`.
- In a **`src/` layout**, `src/` itself is *not* an importable package. Python is forced to import your code through the editable install inside `.venv`, so `from app.config import Settings` works identically from **any** directory (`scripts/`, `tests/`, `uvicorn`, IDE).

---

## 2. How `uv` Handles Projects & `pyproject.toml`

`uv` supports two project modes:

1. **Packaged project** (`uv init --package`, includes `[build-system]`):
   - `uv` builds and editable-installs your code into `.venv`.
   - `uv_build` defaults to expecting `src/<project_name>/` (with hyphens converted to underscores, e.g. `src/exp_chatbot/`).
   - If you name your folder `src/app/` instead, tell `uv_build` explicitly in `pyproject.toml`:
     ```toml
     [build-system]
     requires = ["uv_build>=0.13.7,<0.14.0"]
     build-backend = "uv_build"

     [tool.uv.build-backend]
     module-name = "app"
     ```
   - After editing `pyproject.toml`, run `uv sync` to register the editable install in `.venv`.
2. **Non-packaged app** (`uv init --app`, no `[build-system]`):
   - `uv` only manages third-party dependencies in `.venv` and ignores your folder structure.

---

## 3. Where Does Data Live? (Never Inside `src/`)

`src/` is strictly for **source code** that gets packaged and committed to Git. Runtime databases, uploaded files, and sample test PDFs belong at the **project root** in a gitignored folder (like `data/`):

```text
exp-chatbot/
├── src/app/          # ONLY Python source code
├── ui/               # Standalone frontend runner (Gradio)
├── scripts/          # Manual live smoke tests (hit real APIs & sample PDFs)
├── tests/            # Automated pytest suite (fast, deterministic, mocked)
├── data/             # Runtime data & sample PDFs (gitignored!)
│   ├── chroma/       # Local ChromaDB storage
│   └── sample.pdf    # Sample PDF for local testing
├── .env              # Local secrets (gitignored!)
└── pyproject.toml
```

### `scripts/` vs. `tests/`
- **`scripts/`** holds manual dev scripts (`test_pipeline.py`, `test_decisions.py`, `test_graph.py`) that hit real APIs, read `data/sample.pdf`, and print results for you to inspect.
- **`tests/`** is for automated `pytest` suites—fast, deterministic, usually mocked (using fake adapters instead of real API calls), and safe to run in CI.

---

## 4. `.env` vs. `pydantic-settings` (`Settings`)

A common point of confusion: *If secrets live in `.env`, why declare them in `Settings`?*

- **`.env`** stores the actual secret values on your machine (and is gitignored). Python does **not** read `.env` automatically.
- **`Settings` (`pydantic-settings`)** declares the *contract* of what your app requires and loads `.env` (plus OS environment variables) into a typed object:
  - **Fail-fast**: If `OPENAI_API_KEY` is missing or misspelled, the app fails immediately at startup with a clear validation error instead of crashing mid-request.
  - **No hidden globals**: Unlike `load_dotenv()`, `pydantic-settings` does not mutate `os.environ`. You pass `api_key=settings.openai_api_key` explicitly into clients.
  - **One source of truth**: Holds both secrets and tunable knobs (`chunk_size`, `rag_threshold`, model names).

### Rule of Thumb for `config.py`
Ask: *"Is this a **secret**, or a **knob** I might tune later without editing code?"*
Start `config.py` with just API keys, and promote magic numbers into `Settings` incrementally as you encounter them.

*(Production tip: use `pydantic.SecretStr` for API keys so printing `Settings()` masks them as `**********`, and extract them with `.get_secret_value()`.)*
