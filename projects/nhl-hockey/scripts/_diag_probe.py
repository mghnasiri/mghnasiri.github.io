import urllib.request, urllib.parse, urllib.error
B="https://api.nhle.com/stats/rest/en"
def q(s): return urllib.parse.quote(s)
exp_aug='gameDate>="2026-08-01" and gameDate<="2026-08-30" and (gameTypeId=2 or gameTypeId=3)'
exp_dec='gameDate>="2026-12-01" and gameDate<="2026-12-10" and (gameTypeId=2 or gameTypeId=3)'
exp_oct='gameDate>="2026-10-01" and gameDate<="2026-10-30" and (gameTypeId=2 or gameTypeId=3)'
exp_old='gameDate>="2025-12-01" and gameDate<="2025-12-10" and (gameTypeId=2 or gameTypeId=3)'
variants={
 "aug_lim-1": f"{B}/skater/summary?isAggregate=false&isGame=true&start=0&limit=-1&cayenneExp={q(exp_aug)}",
 "dec_lim-1": f"{B}/skater/summary?isAggregate=false&isGame=true&start=0&limit=-1&cayenneExp={q(exp_dec)}",
 "oct_lim-1": f"{B}/skater/summary?isAggregate=false&isGame=true&start=0&limit=-1&cayenneExp={q(exp_oct)}",
 "old_lim-1": f"{B}/skater/summary?isAggregate=false&isGame=true&start=0&limit=-1&cayenneExp={q(exp_old)}",
 "dec_lim100": f"{B}/skater/summary?isAggregate=false&isGame=true&start=0&limit=100&cayenneExp={q(exp_dec)}",
 "dec_lim1000": f"{B}/skater/summary?isAggregate=false&isGame=true&start=0&limit=1000&cayenneExp={q(exp_dec)}",
 "dec_lim10000": f"{B}/skater/summary?isAggregate=false&isGame=true&start=0&limit=10000&cayenneExp={q(exp_dec)}",
 "dec_lim-1_sort": f"{B}/skater/summary?isAggregate=false&isGame=true&sort={q('[{\"property\":\"gameId\",\"direction\":\"ASC\"}]')}&start=0&limit=-1&cayenneExp={q(exp_dec)}",
 "aug_lim100": f"{B}/skater/summary?isAggregate=false&isGame=true&start=0&limit=100&cayenneExp={q(exp_aug)}",
 "toi_dec_lim-1": f"{B}/skater/timeonice?isAggregate=false&isGame=true&start=0&limit=-1&cayenneExp={q(exp_dec)}",
 "goalie_dec_lim-1": f"{B}/goalie/summary?isAggregate=false&isGame=true&start=0&limit=-1&cayenneExp={q(exp_dec)}",
 "season_agg": f"{B}/skater/summary?isAggregate=false&isGame=false&cayenneExp=seasonId=20252026%20and%20gameTypeId=2&limit=-1",
}
for name,url in variants.items():
    for ua in ["Mozilla/5.0"]:
        try:
            r=urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":ua}),timeout=60)
            body=r.read().decode()
            import json; d=json.loads(body)
            print(name,r.status,"rows",len(d.get("data",[])),"total",d.get("total"))
        except urllib.error.HTTPError as e:
            print(name,e.code,e.read()[:400])
        except Exception as e:
            print(name,"EXC",e)
