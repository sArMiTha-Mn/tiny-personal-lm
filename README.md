# Personal SLM – Tiny Personal Language Model

A lightweight personal Small Language Model (SLM) built using Python and PyTorch. The project demonstrates how a small language model can be trained on custom question-and-answer data to respond to questions about specific personal information.

## Project Overview

Personal SLM is an experimental language model developed from scratch using PyTorch.

Unlike applications that simply retrieve predefined answers, this project uses a trained neural language model to generate responses based on learned patterns from its training data.

The project also includes a Flask-based web interface for interacting with the model locally.

## Features

- Custom-trained small language model.
- PyTorch-based neural network architecture.
- Personal question-and-answer generation.
- Local model inference.
- Flask-based web interface.
- Interactive question-answering.
- Basic confidence-based response checking.
- Unknown-question handling.
- Runs locally without requiring an external AI API.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Model development and inference |
| Flask | Backend web application |
| HTML | Frontend interface |
| JSON | Configuration and personal data storage |

## Model Architecture

The project uses a lightweight Transformer-based language model.

Key configuration details:

- Embedding dimension: 64
- Transformer layers: 2
- Attention heads: 4
- Context length: 64
- Vocabulary size: 211

The model is trained from scratch using custom training data.

## Project Structure

```text
tiny-personal-lm/
│
├── app.py
├── tinylm.py
├── run_local.py
├── index.html
├── config.json
├── model.pt
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/sArMiTha-Mn/tiny-personal-lm.git
```

### 2. Navigate to the project directory

```bash
cd tiny-personal-lm
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

### Option 1: Web Application

Run:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

### Option 2: Terminal-Based Testing

Run:

```bash
python run_local.py
```

Enter your questions in the terminal to interact with the trained model.

Press Enter on an empty line to exit.

## Personal Data

The personal training dataset is stored separately in `personal_data.json`.

This file is intentionally excluded from the public repository to protect personal information.

The web application requires this file locally. Users must provide their own compatible dataset to run the application.

## Important Limitations

- This is an experimental, small-scale language model.
- Its knowledge is limited to its training data.
- It is not a general-purpose conversational AI.
- Responses to unfamiliar questions may be inaccurate or unavailable.
- Model performance depends on training data quality and model configuration.

## Future Improvements

- Improve model training and response quality.
- Expand the training dataset.
- Improve handling of unfamiliar questions.
- Experiment with different model architectures.
- Optimize inference performance.
- Improve the web interface.

## Author

**M. N. Sarmitha**

Computer and Communication Engineering Student

GitHub: https://github.com/sArMiTha-Mn

## License

This project is available for educational and experimental purposes.


## Project Screenshot

![Personal SLM Screenshot](slm.png)