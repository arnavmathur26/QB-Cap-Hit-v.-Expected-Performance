
import pandas as pd
import matplotlib.pyplot as plt

from qb_value_model import QBValuePipeline

dfQB = pd.read_csv('Fantasy - QB3.csv')
dfOF = pd.read_csv('Fantasy - Offensive2.csv')


merged_df = dfQB.merge(dfOF, on=['TEAM', 'SEASON'], how='inner')



feature_cols = ["EPA/PLAY_x", "SUCCESS %", "SACK %"]  
target_cols = "TEAM_RATE %" # Team offensive sucessrate
cap_cols = "CAP%"           
id_cols = ["NAME", "TEAM", "SEASON"]


pipe = QBValuePipeline(
    feature_cols=feature_cols,
    target_cols=target_cols,
    cap_cols=cap_cols,
    id_cols=id_cols,
    perf_alpha=2.0,      
    pay_curve_degree=2      
)        



scored = pipe.fit_transform(merged_df)


print(pipe.diagnostics(merged_df))
print(pipe.top_value(scored, n=5))

#for name, coef in zip(feature_cols, pipe.perf_model.named_steps["model"].coef_):
 #   print(name, coef)
scored.to_csv("qb_value_scores.csv", index=False)


