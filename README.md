# Employee attrition · Gradient boosting and threshold analysis

[Training notebook](GradientBoosting_Tree.ipynb) · [Streamlit app](app.py) · [Evaluation check](check_results.py) · [Random forest comparison](https://github.com/Abhinaskhadanga/hr_attrition_Dashoard_Random_Forest#holdout-results)

This Streamlit and Plotly project explores how a decision threshold changes the balance between missed departures and false alarms. It uses a scikit-learn gradient boosting classifier and 1,470 reference records.

## What the notebook shows

On 294 held-out records, the model identifies **9 of 39 departures** and raises six false alarms. Always predicting that employees stay would get 255 records right. The model gets 258 right.

| Actual outcome | Predicted stay | Predicted departure |
| --- | ---: | ---: |
| Stay | 249 | 6 |
| Departure | 30 | 9 |

| Accuracy | Precision for departures | Recall for departures | F1 for departures |
| ---: | ---: | ---: | ---: |
| 87.76% | 60.00% | 23.08% | 33.33% |

The notebook uses an 80/20 split with seed 42. The classifier has 100 estimators, a learning rate of 0.1 and maximum tree depth of three. The preprocessing script fits one-hot encoding and numeric scaling on the training rows.

## Explore the threshold

1. Open **Model insights** with the threshold at 0.50. Inspect the confusion matrix before looking at overall accuracy.
2. Lower the threshold to 0.30. Compare the number of missed departures and false alarms with the original counts.
3. Raise the threshold to 0.70. Watch how the classifications change while the underlying scores stay fixed.

This is an exploratory demonstration. Selecting a threshold on this test set would bias the performance estimate. Use separate validation data for threshold selection.

## Run locally

Use Python 3.12 and a fresh environment. In Windows PowerShell, open the folder containing `app.py` and run the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_results.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` in the remaining commands. Only launch the app with trusted model artifacts. Open [localhost:8501](http://localhost:8501).

The evaluation check needs only scikit-learn and its dependencies. It reads the CSV labels and the saved notebook confusion matrix, then verifies class counts and metrics without loading a model. It does not test the deployed app or retrain the classifier.

The app reads `preprocessor_tree.pkl` and `gradient_boosting_model.pkl`. Running [build_preprocessor.py](build_preprocessor.py) replaces the preprocessing file, so use a separate working copy for that experiment.

## Responsible use

Use fictional records for demonstrations. Do not upload personal employee data. Age, gender and marital status are among the predictors. These results do not establish causation, fairness or calibrated risk and should never guide employment decisions.
