# Cybersecurity Intrusion Detection - Streamlit App

**Student Name:** Berru Tiryaki  
**Student Number:** 0515240047  
**Course:** Programming for Data Science - Term Project

## Project Title & Description
**Cybersecurity Intrusion Detection.** An interactive Streamlit web application that explores network-session data, applies data pre-processing, evaluates feature importance, trains a leakage-free Random Forest classification model inside a scikit-learn `Pipeline`, and allows users to make live intrusion predictions.

The application is organized into six tabs: Data Overview, Data Visualization, Data Pre-processing, Feature Importance, Classification Model, and Make a Prediction. The sidebar continuously displays the model name, test accuracy, and test error rate.

## Dataset
- **Name:** Cybersecurity Intrusion Detection Dataset
- **Creator:** `dnkumars`
- **Source:** [https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset](https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset)
- **Description:** Each row represents one network session. The target variable is `attack_detected` (`0` = Normal, `1` = Attack). `session_id` is a non-predictive identifier dropped prior to modeling.
- **File location:** `data/cybersecurity_intrusion_data.csv`

## Live App
[https://pds-app-0515240047-3n8mpkomuvnb7whbmxp9hb.streamlit.app](https://pds-app-0515240047-3n8mpkomuvnb7whbmxp9hb.streamlit.app)

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## References
- Kaggle Dataset (`dnkumars`): [https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset](https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset)
- Streamlit Documentation: [https://docs.streamlit.io](https://docs.streamlit.io)
- scikit-learn Documentation: [https://scikit-learn.org/stable/documentation.html](https://scikit-learn.org/stable/documentation.html)

## AI Use Statement
AI tools (Gemini and Claude via Antigravity) were used as assistants for structuring the Streamlit application, debugging encoding and environment issues, and reviewing documentation. All generated code, preprocessing steps, visualizations, and model results were reviewed, executed, and verified locally to ensure correctness and prevent data leakage.
