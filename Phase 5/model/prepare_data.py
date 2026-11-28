"""Builds the data files the service trains from (run once; the files are part of the submission).

  data/train.csv              the 57,530 Phase III training rows with their raw values (country codes not grouped yet)
  data/test.csv               the 14,383 Phase III test rows; role = gate (fixed check set of the retraining gate)
                              or replay (real salaries replayed as user feedback in the demo, never used to judge a model)
  data/title_embeddings.npz   all-MiniLM-L6-v2 vectors of the known job titles (cache; new titles are embedded live)
  data/countries.json         country names for the form -> ISO codes used in the data
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P3 = ROOT.parent / "Phase 3" / "data"
KEEP = ["row_id", "fold", "work_year", "experience_level", "employment_type", "job_title", "employee_residence",
        "remote_ratio", "company_size", "salary_in_usd"]

raw = pd.read_csv(P3 / "processed" / "dedup_all.csv", keep_default_na=False, dtype={"remote_ratio": str}).set_index("row_id")
for name in ["train", "test"]:
    cat = pd.read_csv(P3 / "processed" / f"{name}_categorical.csv", keep_default_na=False, dtype={"remote_ratio": str})
    out = pd.DataFrame({"row_id": cat["row_id"], "fold": cat["fold"] if name == "train" else -1,
                        "work_year": cat["work_year"], "experience_level": cat["experience_level"],
                        "employment_type": raw.loc[cat["row_id"], "employment_type"].to_numpy(),
                        "job_title": cat["job_title_full"],
                        "employee_residence": raw.loc[cat["row_id"], "employee_residence"].to_numpy(),
                        "remote_ratio": cat["remote_ratio"], "company_size": cat["company_size"],
                        "salary_in_usd": cat["salary_in_usd"]})
    assert (raw.loc[cat["row_id"], "salary_in_usd"].to_numpy() == cat["salary_in_usd"].to_numpy()).all()
    if name == "test":
        rng = np.random.default_rng(42)
        role = np.array(["gate"] * len(out), dtype=object)
        role[rng.choice(len(out), size=int(round(0.2 * len(out))), replace=False)] = "replay"
        out["role"] = role
        print("test roles", out["role"].value_counts().to_dict())
    out.to_csv(ROOT / "data" / f"{name}.csv", index=False)
    print(name, out.shape)

emb = pd.read_csv(P3 / "raw" / "job_title_embeddings.csv", index_col="job_title", keep_default_na=False)
np.savez_compressed(ROOT / "data" / "title_embeddings.npz", titles=np.array(emb.index, dtype=object), vectors=emb.to_numpy(np.float32))
print("title vectors", emb.shape)

#country names shown in the form -> ISO codes used in the data
COUNTRIES = """Afghanistan:AF;Albania:AL;Algeria:DZ;Andorra:AD;Angola:AO;Argentina:AR;Armenia:AM;Australia:AU;Austria:AT;Azerbaijan:AZ;Bahamas:BS;Bahrain:BH;Bangladesh:BD;Barbados:BB;Belarus:BY;Belgium:BE;Belize:BZ;Benin:BJ;Bhutan:BT;Bolivia:BO;Bosnia and Herzegovina:BA;Botswana:BW;Brazil:BR;Brunei:BN;Bulgaria:BG;Burkina Faso:BF;Burundi:BI;Cambodia:KH;Cameroon:CM;Canada:CA;Cape Verde:CV;Central African Republic:CF;Chad:TD;Chile:CL;China:CN;Colombia:CO;Comoros:KM;Congo:CG;Costa Rica:CR;Croatia:HR;Cuba:CU;Cyprus:CY;Czech Republic:CZ;DR Congo:CD;Denmark:DK;Djibouti:DJ;Dominican Republic:DO;Ecuador:EC;Egypt:EG;El Salvador:SV;Equatorial Guinea:GQ;Eritrea:ER;Estonia:EE;Eswatini:SZ;Ethiopia:ET;Fiji:FJ;Finland:FI;France:FR;Gabon:GA;Gambia:GM;Georgia:GE;Germany:DE;Ghana:GH;Greece:GR;Guatemala:GT;Guinea:GN;Guyana:GY;Haiti:HT;Honduras:HN;Hong Kong:HK;Hungary:HU;Iceland:IS;India:IN;Indonesia:ID;Iran:IR;Iraq:IQ;Ireland:IE;Israel:IL;Italy:IT;Ivory Coast:CI;Jamaica:JM;Japan:JP;Jordan:JO;Kazakhstan:KZ;Kenya:KE;Kuwait:KW;Kyrgyzstan:KG;Laos:LA;Latvia:LV;Lebanon:LB;Lesotho:LS;Liberia:LR;Libya:LY;Liechtenstein:LI;Lithuania:LT;Luxembourg:LU;Macau:MO;Madagascar:MG;Malawi:MW;Malaysia:MY;Maldives:MV;Mali:ML;Malta:MT;Mauritania:MR;Mauritius:MU;Mexico:MX;Moldova:MD;Monaco:MC;Mongolia:MN;Montenegro:ME;Morocco:MA;Mozambique:MZ;Myanmar:MM;Namibia:NA;Nepal:NP;Netherlands:NL;New Zealand:NZ;Nicaragua:NI;Niger:NE;Nigeria:NG;North Macedonia:MK;Norway:NO;Oman:OM;Pakistan:PK;Palestine:PS;Panama:PA;Papua New Guinea:PG;Paraguay:PY;Peru:PE;Philippines:PH;Poland:PL;Portugal:PT;Puerto Rico:PR;Qatar:QA;Romania:RO;Russia:RU;Rwanda:RW;Saudi Arabia:SA;Senegal:SN;Serbia:RS;Seychelles:SC;Sierra Leone:SL;Singapore:SG;Slovakia:SK;Slovenia:SI;Somalia:SO;South Africa:ZA;South Korea:KR;South Sudan:SS;Spain:ES;Sri Lanka:LK;Sudan:SD;Suriname:SR;Sweden:SE;Switzerland:CH;Syria:SY;Taiwan:TW;Tajikistan:TJ;Tanzania:TZ;Thailand:TH;Togo:TG;Trinidad and Tobago:TT;Tunisia:TN;Turkey:TR;Turkmenistan:TM;Uganda:UG;Ukraine:UA;United Arab Emirates:AE;United Kingdom:GB;United States:US;Uruguay:UY;Uzbekistan:UZ;Venezuela:VE;Vietnam:VN;Yemen:YE;Zambia:ZM;Zimbabwe:ZW;American Samoa:AS;Bermuda:BM;Jersey:JE;Kosovo:XK"""
names = dict(item.split(":") for item in COUNTRIES.split(";"))
assert len(set(names.values())) == len(names)
seen = set(pd.read_csv(ROOT / "data" / "train.csv", keep_default_na=False)["employee_residence"])
missing = sorted(seen - set(names.values()))
print("codes in the data without a name:", missing)
json.dump(names, open(ROOT / "data" / "countries.json", "w"), indent=0, ensure_ascii=False)
print("countries", len(names))
