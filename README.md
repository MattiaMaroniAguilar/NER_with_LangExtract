# NER_with_LangExtract: Academic Paper Analysis with LangExtract

This project demonstrates how to use the Python library **LangExtract** in combination with Google's **Gemini Large Language Models (LLMs)** to perform advanced Natural Language Processing (NLP) tasks. The primary use case shown is extracting structured information—such as author names, affiliations, publication dates, and titles—from academic papers and generating concise summaries.

## Project Overview

The main objective is to simplify complex Machine Learning (ML) tasks like **Named Entity Recognition (NER)** and **text summarization** by leveraging the power of LLMs through the `LangExtract` library. This notebook provides a step-by-step guide, from setting up the environment to processing single and multiple documents, and finally structuring the extracted data for analysis.

## Key Features of LangExtract

The `LangExtract` library simplifies information extraction with several powerful features:

  * **Precise Source Grounding:** Maps every extracted piece of information to its exact location in the source text, allowing for easy verification and visual highlighting.
  * **Structured Outputs:** Enforces a consistent output schema based on user-provided examples, ensuring reliable and predictable results.
  * **Long Document Optimization:** Efficiently handles large texts by using optimized chunking, parallel processing, and multiple passes to ensure high recall.
  * **Interactive Visualization:** Generates interactive HTML files to review extracted entities directly within their original context.
  * **Open Source:** Free to use under the Apache 2.0 License and driven by community development.

## Technologies Used

  * **Python**
  * **LangExtract:** For structured information extraction.
  * **Google Generative AI (Gemini):** The underlying LLM for extraction and summarization. The notebook uses `gemini-2.5-flash`.
  * **Pandas:** For data manipulation and storage.
  * **Google Colab:** As the development environment.

## Setup and Installation

### 1\. Install Libraries

First, install the necessary Python libraries.

```python
pip install -q langextract google-generativeai pandas
```

### 2\. Get a Google Gemini API Key

You'll need an API key to use the Gemini model.

  * You can get a key from the [Google AI Studio](https://ai.google.dev/gemini-api/docs).
  * It's recommended to store your API key as an environment variable or use a secure secret manager. In the provided notebook (run in Google Colab), the key is accessed using `userdata`.

<!-- end list -->

```python
from google.colab import userdata
GOOGLE_API_KEY = userdata.get('GOOGLE_API_KEY')
```

## How to Use

The process of extracting and summarizing information from a paper involves a few key steps:

### Step 1: Define the Extraction Task

First, create a detailed prompt that tells the model what entities to extract. Then, provide a high-quality, "few-shot" example to guide the model's output format.

```python
# 1. Define the prompt
prompt = """
    Extract the full name, work title and institution of all authors; the title of the paper, the date of publication, and generate a summary as abstract of the paper.
    Use exact text for extractions. Do not paraphrase or overlap entities.
    If there are no dates, infer from the internet most probable date.
"""

# 2. Provide a text to use as an example
paper_example = """
The Simple Macroeconomics of AI∗
Daron Acemoglu
Professor of Economics at the Massachusetts Institute of Technology.
Massachusetts Institute of Technology
April 5, 2024
Abstract
This paper evaluates claims about the large macroeconomic implications of new advances in AI...
"""

# 3. Create the few-shot example
examples = [
    lx.data.ExampleData(
        text=paper_example,
        extractions=[
            lx.data.Extraction(
                extraction_class="author",
                extraction_text="Daron Acemoglu",
                attributes={"Institution": "Massachusetts Institute of Technology", "Role": "Professor of Economics"}
            ),
            lx.data.Extraction(
                extraction_class="Paper",
                extraction_text="The Simple Macroeconomics of AI",
                attributes={"Date": "April 5, 2024"}
            )
        ]
    )
]
```

### Step 2: Run the Extraction

Use the `lx.extract()` function to process the text. This function sends the text, prompt, and examples to the Gemini model and returns the structured data.

```python
# Run the extraction
result = lx.extract(
    text_or_documents=paper_example,
    prompt_description=prompt,
    examples=examples,
    model_id="gemini-2.5-flash",
    api_key=GOOGLE_API_KEY
)
```

### Step 3: Store and Visualize Results

The extracted entities can be easily converted into a Pandas DataFrame, saved to a file (like JSONL), or visualized in an interactive HTML format.

  * **Store as a DataFrame:**

    ```python
    df_extractions = pd.DataFrame([vars(ext) for ext in result.extractions])
    display(df_extractions)
    ```

  * **Save to a File:**

    ```python
    lx.io.save_annotated_documents([result], output_name="extraction_results.jsonl")
    ```

  * **Generate Interactive HTML:**

    ```python
    html_content = lx.visualize("extraction_results.jsonl")
    IPython.display.display(html_content)
    ```

### Step 4: Generate an Abstract Summary

In addition to NER, you can use the Gemini model directly to generate a summary of the paper.

```python
# Configure the Gemini model
genai.configure(api_key=GOOGLE_API_KEY)
gemini_model = genai.GenerativeModel('gemini-2.5-flash')

# Create a summarization prompt and generate content
summarization_prompt = f"Please provide a concise abstract summary of the following text:\n\n{paper_example}"
summary_response = gemini_model.generate_content(summarization_prompt)
paper_abstract = summary_response.text

print(paper_abstract)
```

### Step 5: Combine and Finalize Data

Finally, combine the extracted entities and the generated summary into a clean, final DataFrame.

```python
# Prepare extracted data
paper_title = df_extractions[df_extractions['extraction_class'] == 'Paper']['extraction_text'].iloc[0]
authors_list = df_extractions[df_extractions['extraction_class'] == 'author'].apply(
    lambda row: f"{row['extraction_text']} ({row['attributes'].get('Institution', 'N/A')})", axis=1
).tolist()
authors_string = "; ".join(authors_list)

# Create the final DataFrame
paper_data = {
    "Paper": [paper_title],
    "Author(s)": [authors_string],
    "Paper_Abstract": [paper_abstract]
}
df_paper_summary = pd.DataFrame(paper_data)
display(df_paper_summary)
```

## Scalability: Processing Multiple Papers

The notebook includes a function `process_papers` that automates the entire pipeline (extraction and summarization) for a list of paper texts, demonstrating how this solution can be scaled to handle multiple documents at once. The function returns two DataFrames: one with all individual extractions and another with the final, summarized information for each paper.
