# Customer Intelligence & Personalized Marketing — Streamlit

## Run locally
1. Use Python 3.10+.
2. Open a terminal in this folder.
3. Install dependencies: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`

The app starts with synthetic transaction data. Use the sidebar to generate a new dataset or upload a CSV.

## CSV schema
Required columns: `Customer ID`, `Transaction ID`, `Transaction Date`, `Product Category`, `Quantity`, `Unit Price`, `Discount`, `Channel`, `Customer Location`, `Customer Age`, `Customer Acquisition Channel`.

Discount must be a decimal from 0 to 1 (10% = 0.10). Revenue is quantity × unit price × (1 − discount).

## GenAI
The Marketing & Budget page accepts a Gemini API key for the current session. The application uses the Google Gemini API with the `gemini-2.5-flash` model via the `google-genai` SDK. Never commit a real API key to GitHub. For deployment, configure secrets securely.

## Streamlit Community Cloud
Push this folder to a GitHub repository, select `app.py` as the main file, add your Gemini API key in Streamlit app Secrets, and deploy.

## Methodology cautions
RFM is the primary source of the six required business segments; K-means is additional exploratory clustering. Inactivity modelling requires sufficient time history to create chronological snapshots and future outcome windows. Budget allocation is a transparent heuristic, not causal ROI optimization. Synthetic data illustrates methods and does not prove real-world campaign effectiveness.
