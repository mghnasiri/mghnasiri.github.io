import sys, time, os
sys.path.insert(0, os.path.dirname(__file__))
from datetime import date
import nhl_history as h
t=time.time()
f=h._fetch_season(2026, date(2026,12,17))
print("SECS", round(time.time()-t,1))
for r,df in f.items():
    print("REP", r, len(df), "dupes", df.duplicated(["playerId","gameId"]).sum(),
          "nulls", df.isna().mean().round(3).to_dict(), "dates", df["gameId"].min(), df["gameId"].max())
