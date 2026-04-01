# Backend Setup

Phase 1 targets Python 3.11. Python 3.13 caused dependency resolution and wheel
compatibility issues during environment setup.

## Create the virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run the API

```powershell
.\.venv\Scripts\python -m uvicorn app.main:app --reload
```

## Phase 3 storage configuration

The Supabase/Postgres adapter now targets `public.chunks` directly through
`SUPABASE_DB_URL` and `SUPABASE_TABLE`.

Expected mapped columns:

- `doc_type`
- `content`
- `metadata` with at least `section_header`
- `embedding` as a 384-dimensional vector

You can point `SUPABASE_TABLE` to either `chunks` or `public.chunks`.

## Run the Phase 1 smoke tests

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
```
