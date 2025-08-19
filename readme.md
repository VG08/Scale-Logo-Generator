# Logo Generator for Scale

This script uses LangChain and Gemini models to generate and judge logo images for the Scale Club.

## Features

- Generates 4 logo prompts using Gemini 2.5 Flash
- Creates 4 logo images using Gemini 2.0 Flash Preview Image Generation
- Displays each generated image for review
- Judges each image based on clarity, relevance, creativity, and simplicity, and selects a winner

## Requirements

- Python 3.8+
- `matplotlib`, `Pillow`, `langchain`, `langchain-google-genai`

Install dependencies:
```sh
pip install matplotlib pillow langchain langchain-google-genai
```

## Usage

Run the script:
```sh
python logo_GEN.py
```

**Important:**  
When the images are displayed, you must close each image window for the program to continue. The script will pause until all image windows are closed.

## API Key

The script uses the Google Generative AI API. Make sure your API key as an environment variable or put in the .env file.

## Output

After all images are shown and closed, the script will print the judging results and announce the winning logo.