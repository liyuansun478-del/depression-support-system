# Depression Support Multi-Agent System  ## Kaggle Online Demo

[Open and Run the Project on Kaggle](https://www.kaggle.com/code/s4805670/notebook944134b37d)

This notebook demonstrates:
- Synthetic Mood Data
- Mood Assessment Agent
- Safety Monitoring Agent
- Emotional Support Agent
- Mood Analysis and Visualisation

A small Python research and learning prototype that coordinates three agents to support mood check-ins and supportive conversation. It is **not** a clinical diagnosis, treatment, or crisis assessment system.

All language model inference is local through Ollama and Qwen3 4B. If Ollama or the model is unavailable, the app uses a deterministic mock response. No OpenAI API, paid API, or external cloud LLM is used.

## Project overview

- **Mood Assessment Agent:** validates a self-reported 1–10 mood score, accepts sleep/activity notes, saves a local CSV, and calculates simple historical summaries.
- **Emotional Support Agent:** maintains short conversation context and uses local Qwen3 4B through Ollama. It falls back to mock mode when Ollama cannot be reached.
- **Safety Monitoring Agent:** checks a direct safety check-in and conservative deterministic language rules. It can route a turn to human support guidance before support generation.
- **Supervisor:** runs safety first, then invokes ordinary support only when no rule raised a concern. It writes routing metadata without conversation content to a local JSONL file.
- **Streamlit interface:** mood check-in, chat, mode indicator, privacy/safety information, history summary, and chart.
- **Analysis:** Pandas, NumPy, and Matplotlib provide missing-value handling, descriptive statistics, and a mood trend chart.

## Architecture

```mermaid
flowchart TD
    U[User in Streamlit] --> M[Mood Assessment Agent]
    U --> O[Supervisor]
    M --> C[(Local mood CSV)]
    O --> S[Safety Monitoring Agent]
    S -->|Concern| H[Human support guidance]
    S -->|No rule matched| E[Emotional Support Agent]
    E --> L[Ollama + Qwen3 4B]
    E -->|Unavailable| F[Mock response]
    O --> J[(Routing metadata JSONL)]
    C --> A[Pandas + Matplotlib analysis]
    A --> V[Mood history chart]
```

The agents are separate Python modules coordinated by a small supervisor class; there is no external agent framework. A rule-based safety concern prevents the ordinary support agent from replying on that turn.

## Requirements

- macOS, Windows, or Linux
- Python 3.10 or newer (Python 3.13 is supported by the selected packages)
- Ollama is optional for MOCK mode, required for local Qwen responses
- Git is optional for running the application

## Install and run on macOS with VS Code

Open the `depression-support-system` folder in VS Code. Open **Terminal → New Terminal**, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the Streamlit app:

```bash
python -m streamlit run app.py
```

The terminal prints a local address to open in your browser. To stop it, focus the terminal and press `Ctrl+C`.

## Run the demonstration on Kaggle

The notebook is at `kaggle/depression_support_demo.ipynb`. It contains a source snapshot of this project's agent and analysis modules, so Kaggle does not need your Mac files or a GitHub clone to import them. If you change the Python agent modules later, regenerate the notebook snapshot before uploading the updated notebook:

```bash
source .venv/bin/activate
python kaggle/update_notebook_sources.py
```

1. Sign in at [Kaggle](https://www.kaggle.com/).
2. Open **Code** and choose **New Notebook**.
3. In the notebook editor, choose **File → Import Notebook**, then select `kaggle/depression_support_demo.ipynb` from your Mac.
4. Choose a Python notebook environment and select **Run All**.

The notebook forces MOCK mode, makes no network/API calls, uses synthetic records only, and writes its CSV, chart, and routing log under `/kaggle/working/depression_support_demo/`. It does not download Qwen or assume Ollama is installed on Kaggle. To use the notebook snapshot without local installation, Kaggle's standard Python image must provide pandas, NumPy, and Matplotlib.

**Kaggle Notebook URL:** _Add the published Kaggle notebook URL here after creating it._

## Enable local Qwen3 4B

Install Ollama from [ollama.com](https://ollama.com), start the Ollama app/service, and download the model once:

```bash
ollama pull qwen3:4b
```

Then restart Streamlit. The app checks Ollama at `http://localhost:11434` and shows `LOCAL` when `qwen3:4b` is available. To use a different local Ollama address or model, set `OLLAMA_BASE_URL` or `OLLAMA_MODEL` in the terminal before starting the app. The `.env.example` file documents these values; the app does not automatically load `.env` files.

The Kaggle demo intentionally remains in MOCK mode. Optional local Qwen setup is separate and does not run or download a model automatically.

## MOCK mode

If Ollama is not running, the model is not downloaded, or a local generation request fails, the app uses a brief built-in mock response. The app displays `MOCK` so that users can distinguish it from a Qwen response. No internet connection is needed for MOCK mode after Python dependencies are installed.

## Data and analysis

- User-entered check-ins are appended to `data/mood_history.csv` on this computer.
- The file is ignored by Git because it may contain personal information. Do not commit real or identifying data.
- `data/agent_events.jsonl` contains only time, route, reason, mode, and invoked agent names; message contents are not logged. It is also ignored by Git.
- `data/sample_mood_history.csv` contains a few clearly labeled **fictional simulated** records. It is separate from user history and is not used to claim efficacy.
- The app shows an average, range, simple first-to-last direction, and graph for available user records. These are descriptive only, not measures of illness or treatment success.

## Testing

Activate the project environment and run:

```bash
python -m pytest -v
```

Tests cover CSV operations and missing values, deterministic safety examples and non-escalation examples, supervisor routing and safety priority, routing logs, Ollama connection/generation failures, mock context, evaluation cases, and Streamlit startup. The tests do not need Ollama or call a cloud service.

Run the deterministic routing example set separately with:

```bash
python -m evaluation.evaluate_agents
```

These examples measure only the expected behaviour of the coded routes. They do not evaluate clinical safety, model quality, or therapeutic effect.

## Screenshots for a portfolio

Run the app with fictional/sample records or an empty local history, then capture screenshots yourself from the browser. Review the screenshots for private information before adding them to a repository. No screenshots or evaluation outcomes are fabricated in this project.

## Ethical considerations and limitations

- This is a student research prototype, not a medical device, therapist, clinician, or crisis service. It does not diagnose, provide treatment, or recommend medication.
- Mood scores are personal self-reports; the app does not interpret them as depression severity.
- Deterministic safety rules and direct questions can miss indirect or context-dependent risk, and rules can still misclassify language. No automated result establishes that a person is safe. Human support takes priority when a concern is flagged.
- A local language model can generate inaccurate or unsuitable text. Use MOCK mode to explore application flow when local inference is unavailable.
- All mood records are stored locally as CSV without encryption. Use fictional data for demonstrations and protect the computer and files.
- The 988 Lifeline information applies to the United States; people elsewhere should contact their local emergency number or crisis service. In immediate danger, seek local emergency help.
- No clinical efficacy or treatment outcomes are claimed.

## Future research directions

- Conduct ethics review and supervised qualitative evaluation before any user study.
- Add transparent, region-aware crisis-resource configuration with reviewed sources.
- Assess accessibility, language coverage, privacy safeguards, and failure modes with appropriate experts.
- Compare fixed safety cases across model versions without treating benchmark performance as clinical validation.

## License

MIT. See [LICENSE](LICENSE).
