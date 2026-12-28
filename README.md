# AI Analytics Copilot

## 📊 Project Overview

AI Analytics Copilot is a Streamlit web app that takes any CSV or Excel file through one guided flow: profiling, automated cleaning, charts, exploratory analysis, AI-written insights, questions about the data, and a downloadable report.

It is built to work on any tabular dataset. The steps do not depend on the subject of the data.

The app is descriptive. It helps you understand a dataset and explain it in plain language. It does not make predictions.

## 🌐 Live Demo

Try the app here: **[AI Analytics Copilot (live demo)](https://ai-analytics-copilot-qb69ydqrzyv5arqxzvtqm8.streamlit.app/)**

Upload a CSV or Excel file and follow the steps in order. If the app has been idle, it may take a moment to start.

Please do not upload sensitive or personal data to the public demo.

## 🎯 Project Objectives

- Show what a file contains before and after cleaning.
- Clean the data with clear, visible rules, and ask the user to decide on unusual values.
- Draw charts that match the structure of the data.
- Explore relationships, spread and category counts.
- Write plain-English summaries of the charts and results.
- Answer questions about the data, from the summary or as read-only SQL queries.
- Produce a detailed report of the whole run.

## ✨ Features

**1. Profile before cleaning**
Rows, columns, empty cells, duplicate rows, and a per-column table showing type, missing %, and unique values.

**2. Cleaning**
- Standardises column headers and text casing.
- Merges similar spellings, such as typos in plain words.
- Handles missing values: median for numbers, most common value for text, and "Unknown" for sensitive fields such as gender.
- Removes duplicate rows and rows with a missing ID.
- Removes columns that are mostly empty or hold the same value in every row.
- Clears impossible values, such as negative ages, and fills them.

**3. Score check**
If a score or marks column has a few values above 100, the app asks whether they are correct. You choose one answer, Y (keep) or N (remove), and the results update. If most values are above 100, the column is treated as using a wider scale and is left unchanged.

**4. Charts**
Up to eight charts chosen automatically from the data's structure, each with a short description. Charts are shown in two columns and can be viewed offline once saved.

**5. Exploratory analysis (EDA)**
- The strongest relationships between number columns.
- A full correlation grid.
- The spread of each number column.
- How often each category appears.

**6. AI insights**
- A plain-English overall summary.
- A short explanation for each chart.
- A number check: any figure in the AI's text that does not appear in the data is marked `[unchecked]`.

**7. Questions about the data**
- **From the summary:** answers based on the charts and totals.
- **Query the data (SQL):** the AI writes a read-only SQL query, the app runs it on the cleaned data, and shows the query, the result table and a plain-English explanation.

**8. Detailed report**
A Markdown report covering the profile, every cleaning step, the removed columns and reasons, every chart, the EDA tables, the AI insights, the questions and answers, and the limits of the analysis.

**9. Cleaned data**
View the cleaned table and download it as CSV.

## 🛠️ Tools and Technologies

- **Python** – core language
- **Pandas, NumPy** – data loading, cleaning and analysis
- **Streamlit** – web app and page flow
- **Plotly** – interactive charts
- **SQLite (in memory)** – runs the SQL queries on the cleaned data
- **LLM (Groq API)** – AI insights, explanations and SQL writing
- **python-dotenv** – reads the API key from a local `.env` file
- **Git and GitHub** – version control
- **Streamlit Community Cloud** – hosts the live demo

## 🔄 How It Works

1. **Upload:** the file is checked for type and size, then loaded.
2. **Profile:** the app shows the file as it was uploaded.
3. **Clean:** the user runs cleaning. If needed, the user answers the score question.
4. **Explore:** Overview, Cleaning details, Charts, EDA, AI insights, Questions, Report and Cleaned data are shown one page at a time.

Each page has Back and Next buttons at the bottom.

## 📁 Project Structure

```
app.py                  The Streamlit app: pages, navigation and report
app_config.py           Settings: app title, allowed file types, AI model
modules/
  upload.py             Checks and loads the uploaded file
  cleaning.py           Automated cleaning and the score check
  charts.py             Chooses and draws the charts
  eda.py                Correlations, spread and category breakdowns
  ai_insights.py        Writes the AI summary and checks its figures
  profiling.py          Column profiling helpers
utils/
  llm_client.py         Sends requests to the AI service (Groq)
data/
  sample_data.csv       Small synthetic file for trying the app
requirements.txt        Packages the app needs
.env.example            Template for the API key file
.gitignore              Files Git must not upload (includes .env)
```

## ⚙️ Setup

### Requirements

- Python 3.10 or newer
- A Groq API key (free to create at console.groq.com)

### Steps

1. **Download the project** from GitHub, or clone it:
   ```bash
   git clone https://github.com/PrasadDhamale7/Ai-Analytics-Copilot.git
   cd Ai-Analytics-Copilot
   ```

2. **Install the packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your API key.** Create a file named `.env` in the project folder with this line, replacing the text with your own key:
   ```
   GROQ_API_KEY=your_key_here
   ```
   Never commit `.env` to GitHub. It is listed in `.gitignore`.

4. **Run the app:**
   ```bash
   streamlit run app.py
   ```
   The app opens in your browser. Upload `data/sample_data.csv`, or any CSV or Excel file of your own.

## 🧪 Using the App

1. Upload a file.
2. Read the profile on the first page, then click **Next**.
3. Click **Run cleaning**. If a score above 100 is found, choose Y or N.
4. Work through the results pages with **Next**.
5. On the report page, download the detailed report. On the last page, download the cleaned data.

## ⚠️ Limitations

- Correlation shows association, not cause.
- Cleaning uses fixed rules, such as the most common value or the median for blanks. Check the cleaning details before relying on the results.
- AI answers depend on the model. Figures marked `[unchecked]` should be verified against the data.
- SQL answers depend on the query written. The query is always shown so it can be checked.
- Large files may take longer to process, since the app keeps the data in memory.

## 🚀 Possible Next Steps

- Add a predictive model with accuracy reporting.
- Add more chart types and an option to choose charts.
- Save reports and cleaning decisions for later sessions.

## 👤 Author

**Prasad Dhamale**

**Project type:** Data Analytics | Streamlit Web App | AI-Assisted Analysis

**Tools:** Python, Pandas, Streamlit, Plotly, SQLite, Groq API, Git, GitHub, Streamlit Community Cloud
