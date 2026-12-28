"""Clean the downloaded open datasets into notebooks/data/ (the files the notebooks and snippets read)."""
import pandas as pd, numpy as np, pathlib, shutil
RAW = pathlib.Path(__file__).resolve().parents[1] / "raw"
OUT = pathlib.Path(__file__).resolve().parents[1] / "notebooks" / "data"
OUT.mkdir(parents=True, exist_ok=True)

# Palmer penguins (Gorman, Williams & Fraser 2014; palmerpenguins, CC0)
shutil.copy(RAW / "penguins.csv", OUT / "penguins.csv")

# California housing, 1990 census block groups (Pace & Barry 1997), version with ocean_proximity and missing bedrooms
shutil.copy(RAW / "housing.csv", OUT / "housing.csv")

# IBM Telco customer churn sample data
shutil.copy(RAW / "telco.csv", OUT / "telco_churn.csv")

# ESOL aqueous solubility (Delaney 2004), as distributed with MoleculeNet / DeepChem
e = pd.read_csv(RAW / "esol.csv")
e = e.rename(columns={
    "Compound ID": "compound", "ESOL predicted log solubility in mols per litre": "delaney_pred",
    "Minimum Degree": "min_degree", "Molecular Weight": "mol_weight", "Number of H-Bond Donors": "h_donors",
    "Number of Rings": "rings", "Number of Rotatable Bonds": "rot_bonds", "Polar Surface Area": "polar_area",
    "measured log solubility in mols per litre": "log_sol"})
e = e[["compound", "smiles", "mol_weight", "h_donors", "rings", "rot_bonds", "polar_area", "min_degree", "delaney_pred", "log_sol"]]
e.round(4).to_csv(OUT / "esol.csv", index=False)

# Capital Bikeshare daily rentals 2011-2012 (Fanaee-T & Gama 2013, UCI). Undo UCI's normalisation to real units.
b = pd.read_csv(RAW / "bike_day.csv")
b = pd.DataFrame({
    "date": b["dteday"], "season": b["season"], "year": b["yr"] + 2011, "month": b["mnth"],
    "holiday": b["holiday"], "weekday": b["weekday"], "workingday": b["workingday"], "weather": b["weathersit"],
    "temp_c": (b["temp"] * 47 - 8).round(2), "humidity": (b["hum"] * 100).round(1),
    "wind_kmh": (b["windspeed"] * 67).round(1), "rentals": b["cnt"]})
b.to_csv(OUT / "bike_day.csv", index=False)

# Bank marketing (Moro, Cortez & Rita 2014, UCI): term-deposit subscription after a phone campaign
k = pd.read_csv(RAW / "bank.csv").rename(columns={"deposit": "subscribed"})
k.to_csv(OUT / "bank_marketing.csv", index=False)

# SMS Spam Collection (Almeida, Gomez Hidalgo & Yamakami 2011, UCI)
s = pd.read_csv(RAW / "sms.tsv", sep="\t", header=None, names=["label", "text"], quoting=3)
s.to_csv(OUT / "sms_spam.csv", index=False)

# Airline passengers 1949-1960 (Box & Jenkins)
a = pd.read_csv(RAW / "airline.csv"); a.columns = ["month", "passengers"]
a.to_csv(OUT / "airline_passengers.csv", index=False)

for f in sorted(OUT.glob("*.csv")):
    d = pd.read_csv(f)
    print(f"{f.name:24s} {d.shape[0]:6d} x {d.shape[1]:2d}  {f.stat().st_size/1e3:8.1f} kB")
p = pd.read_csv(OUT / "penguins.csv"); print("penguins complete rows", p.dropna().shape[0], dict(p.species.value_counts()))
t = pd.read_csv(OUT / "telco_churn.csv"); print("churn rate", round((t.Churn == "Yes").mean(), 4), "blank TotalCharges", (t.TotalCharges.str.strip() == "").sum())
print("bank positive rate", round((k.subscribed == "yes").mean(), 4)); print("sms spam rate", round((s.label == "spam").mean(), 4))
h = pd.read_csv(OUT / "housing.csv"); print("housing missing bedrooms", h.total_bedrooms.isna().sum(), dict(h.ocean_proximity.value_counts()))
print("bike temp range", b.temp_c.min(), b.temp_c.max(), "rentals", b.rentals.min(), b.rentals.max())
