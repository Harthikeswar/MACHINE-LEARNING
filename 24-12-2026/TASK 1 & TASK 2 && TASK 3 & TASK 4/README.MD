One-Page Report: Employee Attrition Prediction (IBM HR Analytics)

Problem

Voluntary employee turnover creates recruitment, onboarding, and productivity costs that disrupt teams. The goal of this project is to identify employees at elevated risk of leaving so HR can intervene early—targeting at least 75% recall on attrition cases while keeping false-positive outreach manageable.

Data

The project uses the IBM HR Attrition dataset (Attrition mapped to binary 0 for No and 1 for Yes), with non-informative/constant columns removed (EmployeeNumber, EmployeeCount, Over18, StandardHours when present). Data was split using stratified sampling into training, validation, and held-out test sets to preserve class imbalance across splits.

Method

• Built preprocessing pipelines (ColumnTransformer with median imputation + scaling for numeric columns and most-frequent imputation + one-hot encoding for categorical columns) paired with Logistic Regression, Random Forest, and XGBoost (scale_pos_weight for imbalance).

• Tuned the top two candidate models on validation ROC-AUC using RandomizedSearchCV (scoring='roc_auc').

• Compared all three models on ROC-AUC and F1 in a single table and ROC curve, chose a probability threshold aligned to the recall/business-cost target (75% churner recall), and inspected top-5 feature importances.

• Evaluated the selected model once on the held-out test set, exported the model artifact with joblib, added predict_new.py to score new CSVs into predictions.csv, and computed SHAP explanations for three individual predictions.

Results

• Held-out test metrics: Insert your final notebook outputs for Test ROC-AUC, Test F1, Confusion Matrix, and Chosen Threshold from Task 4.

• Model comparison & drivers: Reference your saved task3_roc_comparison.png, task3_feature_importance_top5.png, and task4_confusion_matrix.png charts, and summarize the top 5 business drivers (e.g., overtime, compensation, tenure, job role/level, satisfaction/commute).

• Deliverables: Task_3.ipynb, Task_4.ipynb, attrition_model.joblib, predict_new.py, predictions.csv, and SHAP summary/local drivers.

Limitations

• Static HR snapshot features cannot capture sudden manager changes, team friction, or external competing offers.

• Threshold selection relies on assumed retention-vs.-replacement costs and may underperform if class balance shifts.

• One-hot encoded features can split importance across categories, requiring care when interpreting rankings.

Recommendations

• Run predict_new.py on incoming/quarterly rosters to flag high-risk employees for targeted stay interviews, workload reviews, or compensation checks rather than blanket incentives.

• Track ROC-AUC, recall, and input feature drift each quarter, and retrain when performance degrades or HR costs change.

• Validate the bonus SHAP explanations with HR partners on borderline cases before taking action.