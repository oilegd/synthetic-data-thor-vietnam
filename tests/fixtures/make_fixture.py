"""Generate the tiny fake THOR fixture used by the test-suite (deterministic, seed 42).

Run ``uv run python tests/fixtures/make_fixture.py`` to rebuild ``thor_fixture.csv``.
All rows are synthetic and random; only the 85-column header mirrors the data.mil export.
``write_public`` writes the same fake rows in the 47-column layout of the public release
(the copy that is still downloadable); the tests build that file when they need it.
The fixture deliberately contains the problems the pipeline must handle: UTF-8 BOM and
mixed-case header, CRLF endings, a quoted field with an embedded comma, a stray quote,
unparseable dates, NULL/zero/out-of-box coordinates, -1 sentinels, lower-case and padded
categories, an empty month (1970-03) and an under-recorded month (1971-08).
"""

from __future__ import annotations

import random
from pathlib import Path

HEADER = (
    "SourceRecord,SourceID,MSNDate,Conflict,Theater,CountryFlyingMission,MilService,NumberedAirForce,"
    "AirForceGroup,AirForceSQDN,Unit,Callsign,Aircraft_Original,Aircraft_Root,MissionID,MFUNC,MFUNC_DESC,"
    "ServiceSupported,OperationSupported,TakeoffLocation,TakeoffLatDeg,TakeoffLatDecimal,TakeoffLatDD_DDD,"
    "TakeoffLonDeg,TakeoffLonDecimal,TakeoffLonDDD_DDD,FltHours,NumOfAcft,TgtPriority,TgtLocationName,"
    "TgtLatDeg_IND60,TgtLatDecimal_IND60,TgtLatDD_DDD_IND60,TgtLonDeg_IND60,TgtLonDecimal_IND60,"
    "TgtLonDDD_DDD_IND60,TgtOrigCoords,TgtOrigCoordsFormat,TgtOrigCoordsPrecision,TgtCountry,TgtType,TgtID,"
    "TgtIndustry,TgtControl,TgtWeather,TgtCloudCover,TgtCloudBase,WeaponType,NumWeaponsLoaded,"
    "NumWeaponsJettisoned,NumWeaponsReturned,NumWeaponsDelivered,WeaponsLoadedWeight,"
    "WeaponsJettisonedWeight,WeaponsReturnedWeight,WeaponsDeliveredWeight,DeliveryTactic,"
    "SightingNavMethod,ReleaseFltSpeed,ReleaseAltitude,PeriodOfDay,TimeOnTarget,TimeOffTarget,"
    "WeaponImpact,ResultsBDA,Comments,SortieDuplicate,Visibility,KMLLatDegDecimal,KMLLonDegDecimal,"
    "KMLDateTime,AdditionalInfo,ID,TgtLatRoundPt25,TgtLonRoundPt25,GunMissileBombType,TgtLatRoundPt125,"
    "TgtLonRoundPt125,WeaponTypeWeight,TgtLatDeg_WGS84,TgtLatDecimal_WGS84,TgtLatDD_DDD_WGS84,"
    "TgtLonDeg_WGS84,TgtLonDecimal_WGS84,TgtLonDDD_DDD_WGS84"
)
COLS = HEADER.split(",")

# (aircraft, service, flying country, mission, weapon type, code, unit weight)
PROFILES = [
    ("B52", "USAF", "United States of America", "STRIKE", "500LB GP MK-82", 1, 500),
    ("B52", "USAF", "United States of America", "STRIKE", "750LB GP M-117", 1, 799),
    ("F4", "USAF", "United States of America", "AIR INTERDICTION", "CBU-24/29", 1, 1388),
    ("F4", "USN", "United States of America", "STRIKE", "MK82(LGB) LASER G/BMB", 1, 531),
    ("F105", "USAF", "United States of America", "STRIKE", "750LB GP M-117", 1, 799),
    ("A1", "USAF", "United States of America", "CLOSE AIR SUPPORT", "750LB BLU-1/27", 1, 694),
    ("A37", "VNAF", "Vietnam (South)", "CLOSE AIR SUPPORT", "250LB MK-81", 1, 260),
    ("A4", "USMC", "United States of America", "DIRECT AIR SUPPORT", "2.75IN HE RKT", 2, 18),
    ("F100", "USAF", "United States of America", "CLOSE AIR SUPPORT", "M-39", 1, 50),
    ("AC130", "USAF", "United States of America", "ARMED RECCE", "20 MM AMMO (HNDRDS)", 4, 50),
    ("F4", "USN", "United States of America", "ESCORT/COVER", "AIM-7D_E_F SPARROW", 3, 500),
    ("RF4", "USAF", "United States of America", "PHOTO RECCE", "PHOTO EQUIP", 0, 0),
    ("C130", "USAF", "United States of America", "COMBT CARGO AIR  DROP", "CARGO (TONS)", 0, 0),
    ("A6", "USN", "United States of America", "STRIKE", "MK-36 DESTRUCT", 1, 536),
    ("F4", "USAF", "United States of America", "ARMED RECCE", None, 0, 0),
    ("UH1", "VNAF", "Vietnam (South)", "?", "UNKNOWN", 0, 0),
]
# (country as written, lat range, lon range)
COUNTRIES = [
    ("SOUTH VIETNAM", (10.0, 16.5), (105.5, 109.0)),
    ("south vietnam ", (10.0, 16.5), (105.5, 109.0)),
    ("LAOS", (14.5, 19.5), (101.0, 107.5)),
    (" Laos", (14.5, 19.5), (101.0, 107.5)),
    ("NORTH VIETNAM", (17.0, 22.5), (103.0, 107.5)),
    ("CAMBODIA", (10.5, 14.5), (102.5, 107.5)),
    ("", (10.0, 16.5), (105.5, 109.0)),
]
TARGETS = [
    "TRUCKS",
    "BRIDGE",
    "AREA\\DEPOT",
    "FACTORY,ANY",
    "TROOPS",
    "ROAD",
    "BASE CAMP AREA",
    "UNKNOWN",
]


def _months() -> list[tuple[int, int]]:
    out, y, m = [], 1965, 6
    while (y, m) <= (1975, 6):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _csv_field(v: str) -> str:
    return f'"{v}"' if ("," in v or '"' in v) else v


def make_records(seed: int = 42) -> list[dict[str, str]]:
    """The fake rows as dicts keyed by the 85 data.mil column names."""
    rng = random.Random(seed)
    months = [ym for ym in _months() if ym != (1970, 3)]  # 1970-03: empty month
    weights = [0.1 if ym == (1971, 8) else 1.0 for ym in months]  # 1971-08: under-recorded
    rows = []
    for i in range(2000):
        y, m = rng.choices(months, weights=weights)[0]
        d = rng.randint(1, 28)
        date = f"{y}{m:02d}{d:02d}"
        if i in (17, 444, 1999):
            date = ["19691341", "NOTADATE", ""][(17, 444, 1999).index(i)]
        ac, svc, flying, mfunc, wt, code, wgt = rng.choice(PROFILES)
        country, (la0, la1), (lo0, lo1) = rng.choice(COUNTRIES)
        r = rng.random()
        if r < 0.80:
            lat, lon = f"{rng.uniform(la0, la1):.6f}", f"{rng.uniform(lo0, lo1):.6f}"
        elif r < 0.90:
            lat, lon = "NULL", "NULL"
        elif r < 0.95:
            lat, lon = "0", "0"
        else:
            lat, lon = f"{rng.uniform(35, 45):.6f}", f"{rng.uniform(120, 130):.6f}"
        n_del = rng.choice(["-1", "0", str(rng.randint(1, 60)), str(rng.randint(1, 12))])
        if wt is None:
            n_del = rng.choice(["0", "4"])
        period = rng.choice(["D", "D", "N", "d ", "M", "E", " ", "0"])
        tot = f"{rng.randint(0, 23):02d}{rng.choice(['00', '15', '30', '45'])}"
        row = dict.fromkeys(COLS, "")
        row.update(
            SourceRecord=rng.choice(["SEADAB", "CACTA6669", "CACTA6570"]),
            SourceID=str(100000 + i),
            MSNDate=date,
            Conflict="Vietnam War",
            Theater="SEA",
            CountryFlyingMission=flying,
            MilService=svc if rng.random() > 0.05 else svc.lower(),
            Unit=f"{rng.randint(1, 500)}TFW",
            Callsign=f"FAKE{rng.randint(1, 99):>4}",
            Aircraft_Original=f"{ac}   ",
            Aircraft_Root=ac,
            MissionID=f"F{rng.randint(100, 999)}",
            MFUNC=f"{rng.randint(1, 30):02d}",
            MFUNC_DESC=mfunc,
            TakeoffLocation=rng.choice(["UDORN AB", "DANANG", "UBON AB", "GUAM", "TONKIN GULF"]),
            TakeoffLatDD_DDD="-1.1",
            TakeoffLonDDD_DDD="-1.1",
            FltHours=str(rng.randint(0, 12)),
            NumOfAcft=str(rng.randint(1, 4)),
            TgtPriority="Primary",
            TgtLatDD_DDD_IND60=lat,
            TgtLonDDD_DDD_IND60=lon,
            TgtOrigCoordsPrecision="NULL",
            TgtCountry=country,
            TgtType=rng.choice(TARGETS),
            WeaponType=wt or "",
            NumWeaponsLoaded="-1",
            NumWeaponsJettisoned="-1",
            NumWeaponsReturned="-1",
            NumWeaponsDelivered=n_del,
            WeaponsLoadedWeight=str(rng.randint(0, 20000)),
            WeaponsJettisonedWeight="-1",
            WeaponsReturnedWeight="-1",
            WeaponsDeliveredWeight="-1",
            PeriodOfDay=period,
            TimeOnTarget=tot,
            TimeOffTarget=tot,
            KMLLatDegDecimal=lat,
            KMLLonDegDecimal=lon,
            KMLDateTime=f"{y}-{m:02d}-{d:02d}T12:00Z",
            ID=str(27000000 + i),
            GunMissileBombType=str(code),
            WeaponTypeWeight=str(wgt),
            TgtLatDD_DDD_WGS84=lat,
            TgtLonDDD_DDD_WGS84=lon,
            TgtLatDeg_WGS84=lat.split(".")[0] if "." in lat else "NULL",
            TgtLatDecimal_WGS84=("0" + lat.split(".")[1]) if "." in lat else "NULL",
        )
        rows.append(row)
    return rows


def _lines(records: list[dict[str, str]], cols: list[str], callsign: str) -> list[str]:
    lines = []
    for i, row in enumerate(records):
        fields = [_csv_field(row[c]) for c in cols]
        if i == 1234:  # stray, unterminated quote as found in the real export
            fields[cols.index(callsign)] = '"OB   33'
        lines.append(",".join(fields))
    return lines


def _write(path: Path, header: str, lines: list[str]) -> Path:
    body = "\r\n".join(lines) + "\r\n"
    path.write_bytes(("\ufeff" + header + "\r\n" + body).encode("utf-8"))
    return path


def make_rows(seed: int = 42) -> list[str]:
    return _lines(make_records(seed), COLS, "Callsign")


# --------------------------------------------------------------------------- public layout
# The 47 columns of the public release, in its order. Names as listed (lower-cased) by a
# published notebook that reads the data.world copy; ingest upper-cases every header, so the
# case written here does not matter.
PUBLIC_HEADER = (
    "THOR_DATA_VIET_ID,COUNTRYFLYINGMISSION,MILSERVICE,MSNDATE,SOURCEID,SOURCERECORD,"
    "VALID_AIRCRAFT_ROOT,TAKEOFFLOCATION,TGTLATDD_DDD_WGS84,TGTLONDDD_DDD_WGS84,TGTTYPE,"
    "NUMWEAPONSDELIVERED,TIMEONTARGET,WEAPONTYPE,WEAPONTYPECLASS,WEAPONTYPEWEIGHT,"
    "AIRCRAFT_ORIGINAL,AIRCRAFT_ROOT,AIRFORCEGROUP,AIRFORCESQDN,CALLSIGN,FLTHOURS,MFUNC,"
    "MFUNC_DESC,MISSIONID,NUMOFACFT,OPERATIONSUPPORTED,PERIODOFDAY,UNIT,TGTCLOUDCOVER,"
    "TGTCONTROL,TGTCOUNTRY,TGTID,TGTORIGCOORDS,TGTORIGCOORDSFORMAT,TGTWEATHER,ADDITIONALINFO,"
    "GEOZONE,ID,MFUNC_DESC_CLASS,NUMWEAPONSJETTISONED,NUMWEAPONSRETURNED,RELEASEALTITUDE,"
    "RELEASEFLTSPEED,RESULTSBDA,TIMEOFFTARGET,WEAPONSLOADEDWEIGHT"
)
PUBLIC_COLS = PUBLIC_HEADER.split(",")
# stand-in labels for the class column this layout ships (ingest keeps a shipped class as is)
PUBLIC_CLASSES = {"0": "SUPPORT", "1": "BOMB", "2": "ROCKET", "3": "MISSILE", "4": "GUN"}
NON_KINETIC = {"PHOTO RECCE", "COMBT CARGO AIR  DROP", "ESCORT/COVER", "?"}


def _public_date(date: str, i: int) -> str:
    """The three date spellings ingest accepts, mixed in one column; bad dates stay bad."""
    if len(date) != 8 or not date.isdigit() or not 1 <= int(date[4:6]) <= 12:
        return date
    y, m, d = date[:4], date[4:6], date[6:]
    if i % 3 == 0:
        return f"{y}-{m}-{d}"
    return f"{m}/{d}/{y}" if i % 7 == 0 else date


def make_public_records(seed: int = 42) -> list[dict[str, str]]:
    shared = {c.upper(): c for c in COLS}
    out = []
    for i, row in enumerate(make_records(seed)):
        known = row["WeaponType"] not in ("", "UNKNOWN")
        rec = {c: row[shared[c]] for c in PUBLIC_COLS if c in shared}
        rec |= {
            "THOR_DATA_VIET_ID": str(i + 1),
            "MSNDATE": _public_date(row["MSNDate"], i),
            "VALID_AIRCRAFT_ROOT": row["Aircraft_Root"],
            "WEAPONTYPECLASS": PUBLIC_CLASSES[row["GunMissileBombType"]] if known else "",
            "GEOZONE": ("XD", "YD", "WE", "")[i % 4],
            "MFUNC_DESC_CLASS": "NONKINETIC" if row["MFUNC_DESC"] in NON_KINETIC else "KINETIC",
        }
        out.append(rec)
    return out


def write_public(path: Path, seed: int = 42) -> Path:
    """Write the fake rows in the public 47-column layout."""
    return _write(path, PUBLIC_HEADER, _lines(make_public_records(seed), PUBLIC_COLS, "CALLSIGN"))


def main() -> None:
    out = _write(Path(__file__).with_name("thor_fixture.csv"), HEADER, make_rows())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
