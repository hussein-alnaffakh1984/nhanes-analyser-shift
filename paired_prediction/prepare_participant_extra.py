"""Body mass index, income, education and liver elastography for the study participants.

Input: a folder with the public NHANES files DEMO_G/H/I/L, P_DEMO, BMX_G/H/I/L, P_BMX, P_LUX and LUX_L (.xpt), from
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/<name>.xpt  (downloaded 26 December 2026)
Run:  python paired_prediction/prepare_participant_extra.py <folder>
"""
import sys, pandas as pd
F = sys.argv[1]; rd = lambda n: pd.read_sas(f"{F}/{n}.xpt", format="xport"); out = []
for demo, bmx, lux in (("DEMO_G", "BMX_G", None), ("DEMO_H", "BMX_H", None), ("DEMO_I", "BMX_I", None), ("P_DEMO", "P_BMX", "P_LUX"), ("DEMO_L", "BMX_L", "LUX_L")):
    d = rd(demo)[["SEQN", "INDFMPIR", "DMDEDUC2"]].merge(rd(bmx)[["SEQN", "BMXBMI"]], on="SEQN", how="left")
    d = d.merge(rd(lux)[["SEQN", "LUAXSTAT", "LUXSMED"]], on="SEQN", how="left") if lux else d.assign(LUAXSTAT=None, LUXSMED=None)
    out.append(d)
x = pd.concat(out); x["SEQN"] = x.SEQN.astype(int)
x = x[x.SEQN.isin(pd.read_csv("nhanes_ckd_dataset.csv", usecols=["SEQN"]).SEQN)]
x.columns = ["SEQN", "income_ratio", "education", "bmi", "elastography_status", "liver_stiffness_kpa"]
x.round(4).to_csv("paired_prediction/participant_extra.csv", index=False)
