"""Start the local ScholarTree web application."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("scholartree.web.server:app", host="127.0.0.1", port=8501)
